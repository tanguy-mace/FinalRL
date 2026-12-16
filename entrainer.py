"""FinalRL — Entraîneur PPO Self-Play C++ OpenMP RocketSim (Bullet3 Bit-Exact) + PyTorch CUDA BF16.

Conçu d'après les meilleures pratiques GigaLearnCPP / Nexto / Element pour maximiser le vrai niveau
de jeu en 1v1 (zéro sim-to-real gap) en un temps limité (~4 heures) :
  - Physique 100 % authentique RocketSim C++ (Bullet3 + collision_meshes officiels) sur 14 threads OpenMP
  - Réseau Actor-Critic SÉPARÉS [512, 512, 512] + LayerNorm + SiLU (~1,21 M params)
  - Observation 109D complète (balle + spin, voiture, adversaire, action précédente, 34 boost pads)
  - Récompenses Zero-Sum + Dense anti-hacking (But ±12, Démo ±1.5, VelBallToGoal zero-sum,
    StrongTouch pondérée hauteur/but, VelPlayerToBall en curriculum, Boost concave hors kickoff)
  - State setters riches : 45 % kickoffs, 35 % RandomState sol/air, 20 % Scénarios Attaque/Défense
  - Cosine LR (3e-4 -> 1e-4) + entropie cible adaptative (1.60 -> 0.95) + pool historique 40 snapshots
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import random
import signal
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rlgym.rocket_league import common_values
from rlgym.rocket_league.action_parsers import LookupTableAction

from env_jeu import OBS_DIM, creer_environnement
from modele import NUM_ACTIONS, FinalRLActorCritic, choisir_action

REPO_DIR = Path(__file__).resolve().parent
CPP_SRC = REPO_DIR / "finalrl_sim.cpp"
SO_PATH = REPO_DIR / "libfinalrl_sim.so"
RS_DIR = REPO_DIR / "third_party" / "RocketSim"
RS_LIB = RS_DIR / "build" / "libRocketSim.a"
MESHES_DIR = Path("/home/yuyugnat/Documents/RocketLeagueRL/collision_meshes")
EXPORTS_DIR = REPO_DIR / "exports"
MODEL_PATH = EXPORTS_DIR / "model.pt"
HIST_PATH = EXPORTS_DIR / "historique_entrainement.json"

STOP_REQUESTED = False


def _on_signal(signum: int, _frame: Any) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"\n[FinalRL] Signal {signum} reçu — sauvegarde propre à la fin de l'itération...", flush=True)


def ensure_cpp_library() -> ctypes.CDLL:
    need_build = (not SO_PATH.exists()) or (CPP_SRC.stat().st_mtime > SO_PATH.stat().st_mtime)
    if need_build:
        print("[FinalRL] Compilation C++ OpenMP + libRocketSim.a (-O3 -march=native -fopenmp)...", flush=True)
        t0 = time.perf_counter()
        subprocess.run(
            [
                "g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-std=c++20",
                f"-I{RS_DIR / 'src'}",
                f"-I{RS_DIR / 'libsrc' / 'bullet3-3.24'}",
                str(CPP_SRC),
                str(RS_LIB),
                "-o", str(SO_PATH),
            ],
            check=True,
        )
        print(f"[FinalRL] libfinalrl_sim.so compilé en {time.perf_counter() - t0:.2f}s", flush=True)

    lib = ctypes.CDLL(str(SO_PATH))
    lib.frl_init.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
    lib.frl_init.restype = ctypes.c_int
    lib.frl_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint32]
    lib.frl_create.restype = ctypes.c_void_p
    lib.frl_destroy.argtypes = [ctypes.c_void_p]
    lib.frl_reset_all.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.frl_step.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]

    tbl = np.ascontiguousarray(LookupTableAction.make_lookup_table(), dtype=np.float32).reshape(-1)
    rc = lib.frl_init(str(MESHES_DIR).encode("utf-8"), tbl.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"frl_init a échoué : {rc}")
    return lib


def eval_rocketsim_match(
    model_gpu: FinalRLActorCritic,
    baseline_cpu: FinalRLActorCritic,
    n_episodes: int = 8,
    max_steps: int = 300,
) -> Dict[str, float]:
    """Validation périodique dans RLGym + RocketSim (100 % fidèle RLBot)."""
    eval_net = FinalRLActorCritic(OBS_DIM, NUM_ACTIONS, model_gpu.hidden).cpu()
    eval_net.load_state_dict({k: v.detach().cpu() for k, v in model_gpu.state_dict().items()})
    eval_net.eval()

    env = creer_environnement(render=False)
    goals_new = 0
    goals_base = 0
    ep_touched = 0
    air_touches = 0
    air_frames = 0
    total_frames = 0
    shot_speeds: List[float] = []
    kickoff_times: List[float] = []
    try:
        for ep in range(n_episodes):
            obs = env.reset()
            agents = sorted(obs.keys())
            swap = (ep % 2 == 1)
            touched_ep = False
            kick_done = False
            for step_idx in range(max_steps):
                st = env.state
                acts = {}
                for ag in agents:
                    car = st.cars[ag]
                    is_new = (car.team_num == common_values.ORANGE_TEAM) if swap else (car.team_num == common_values.BLUE_TEAM)
                    pol = eval_net if is_new else baseline_cpu
                    acts[ag] = choisir_action(pol, obs[ag], deterministe=True)
                    if is_new:
                        total_frames += 1
                        if not car.on_ground and float(car.physics.position[2]) > 130.0:
                            air_frames += 1
                obs, _, term, trunc = env.step(acts)
                st = env.state
                for ag in agents:
                    car = st.cars[ag]
                    is_new = (car.team_num == common_values.ORANGE_TEAM) if swap else (car.team_num == common_values.BLUE_TEAM)
                    if is_new and car.ball_touches > 0:
                        touched_ep = True
                        if not kick_done:
                            kick_done = True
                            kickoff_times.append((step_idx + 1) * (8.0 / 120.0))
                        if (not car.on_ground) and float(car.physics.position[2]) > 130.0 and float(st.ball.position[2]) > 200.0:
                            air_touches += 1
                    elif (not is_new) and car.ball_touches > 0 and (not kick_done):
                        kick_done = True
                if any(term.values()) or any(trunc.values()):
                    if st.goal_scored:
                        new_team = common_values.ORANGE_TEAM if swap else common_values.BLUE_TEAM
                        if st.scoring_team == new_team:
                            goals_new += 1
                            shot_speeds.append(float(np.linalg.norm(st.ball.linear_velocity)) * 0.036)
                        else:
                            goals_base += 1
                    break
            if touched_ep:
                ep_touched += 1
    finally:
        env.close()

    total_g = goals_new + goals_base
    return {
        "goals_new": float(goals_new),
        "goals_base": float(goals_base),
        "goal_rate_pct": round(100.0 * goals_new / max(1, total_g), 1) if total_g > 0 else 0.0,
        "touch_rate_pct": round(100.0 * ep_touched / max(1, n_episodes), 1),
        "shot_speed_kmh": round(float(np.mean(shot_speeds)), 1) if shot_speeds else 0.0,
        "kickoff_time_s": round(float(np.mean(kickoff_times)), 2) if kickoff_times else 0.0,
        "air_touches": float(air_touches),
        "airborne_pct": round(100.0 * air_frames / max(1, total_frames), 1),
    }


def save_checkpoint(
    model: FinalRLActorCritic,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    agent_steps: int,
    metrics: Dict[str, Any],
    history: List[Dict[str, Any]],
) -> None:
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "finalrl-1.0",
        "obs_dim": model.obs_dim,
        "num_actions": model.num_actions,
        "hidden": model.hidden,
        "iteration": iteration,
        "agent_steps": agent_steps,
        "timesteps": agent_steps,
        "taux_buts_pct": metrics.get("taux_buts_pct", 0.0),
        "taux_touches_pct": metrics.get("taux_touches_pct", 0.0),
        "vitesse_tir_moy_kmh": metrics.get("vitesse_tir_moy_kmh", 0.0),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optim_state": optimizer.state_dict(),
    }
    tmp = MODEL_PATH.with_suffix(".pt.tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, MODEL_PATH)

    htmp = HIST_PATH.with_suffix(".json.tmp")
    htmp.write_text(json.dumps(history, indent=2), encoding="utf-8")
    os.replace(htmp, HIST_PATH)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=225.0)
    parser.add_argument("--run-name", type=str, default="finalrl_run")
    parser.add_argument("--vram-mb", type=int, default=3072)
    parser.add_argument("--arenas", type=int, default=512)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--max-ep-steps", type=int, default=525)
    parser.add_argument("--no-touch-steps", type=int, default=180)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--lr-end", type=float, default=1.0e-4)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.992)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch", type=int, default=16384)
    parser.add_argument("--eval-interval-sec", type=float, default=180.0)
    parser.add_argument("--reprendre", action="store_true")
    args = parser.parse_args()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU indisponible !")

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    total_vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
    if args.vram_mb > 0 and args.vram_mb < total_vram_mb - 256:
        frac = min(0.90, max(0.15, args.vram_mb / total_vram_mb))
        try:
            torch.cuda.set_per_process_memory_fraction(frac, 0)
        except Exception:
            pass

    lib = ensure_cpp_library()

    n_arenas = args.arenas
    n_agents = 2 * n_arenas
    T = args.rollout_steps
    n_hist_arenas = n_arenas // 4
    n_self_arenas = n_arenas - n_hist_arenas

    model = FinalRLActorCritic(OBS_DIM, NUM_ACTIONS, args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)

    baseline_cpu = FinalRLActorCritic(OBS_DIM, NUM_ACTIONS, args.hidden).cpu()
    baseline_cpu.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    baseline_cpu.eval()

    opp_pool: Deque[Dict[str, torch.Tensor]] = deque(maxlen=40)
    opp_model = FinalRLActorCritic(OBS_DIM, NUM_ACTIONS, args.hidden).to(device)
    opp_model.load_state_dict(model.state_dict())
    opp_model.eval()
    opp_pool.append({k: v.detach().clone() for k, v in model.state_dict().items()})

    iteration = 0
    total_agent_steps = 0
    history: List[Dict[str, Any]] = []

    if args.reprendre and MODEL_PATH.exists():
        ckpt = torch.load(str(MODEL_PATH), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optim_state" in ckpt:
            optimizer.load_state_dict(ckpt["optim_state"])
        iteration = int(ckpt.get("iteration", 0))
        total_agent_steps = int(ckpt.get("agent_steps", 0))
        opp_model.load_state_dict(model.state_dict())
        opp_pool.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        if HIST_PATH.exists():
            try:
                history = json.loads(HIST_PATH.read_text(encoding="utf-8"))
            except Exception:
                history = []
        print(f"[REPRISE FinalRL] Modèle restauré : iter={iteration}, steps={total_agent_steps:,}", flush=True)
    else:
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        HIST_PATH.write_text("[]", encoding="utf-8")

    seed = int(time.time()) & 0x7FFFFFFF
    handle = lib.frl_create(n_arenas, args.threads, seed)
    if not handle:
        raise RuntimeError("frl_create a échoué")

    # Buffers épinglés CPU <-> GPU pour transferts ultra-rapides
    obs_cpu = np.empty((n_agents, OBS_DIM), dtype=np.float32)
    rew_cpu = np.empty((n_agents,), dtype=np.float32)
    done_cpu = np.empty((n_agents,), dtype=np.uint8)
    act_cpu = np.empty((n_agents,), dtype=np.int32)
    stats_cpu = np.zeros((10,), dtype=np.int32)

    buf_obs = torch.empty((T, n_agents, OBS_DIM), dtype=torch.float32, device=device)
    buf_act = torch.empty((T, n_agents), dtype=torch.int64, device=device)
    buf_logp = torch.empty((T, n_agents), dtype=torch.float32, device=device)
    buf_val = torch.empty((T, n_agents), dtype=torch.float32, device=device)
    buf_rew = torch.empty((T, n_agents), dtype=torch.float32, device=device)
    buf_done = torch.empty((T, n_agents), dtype=torch.float32, device=device)

    train_mask = torch.ones((n_agents,), dtype=torch.bool, device=device)
    opp_indices = torch.arange(2 * n_self_arenas + 1, n_agents, 2, device=device)
    train_mask[opp_indices] = False

    lib.frl_reset_all(handle, obs_cpu.ctypes.data)
    obs_gpu = torch.from_numpy(obs_cpu).to(device, non_blocking=True)

    n_params = sum(p.numel() for p in model.parameters())
    vram_alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024)
    print("=== RL Forge | FinalRL (Vrai RocketSim C++ Bullet3 OpenMP + PPO 512x3 BF16) ===", flush=True)
    print(f"  Physique    : RocketSim C++ Bullet3 120 Hz (ZÉRO sim-to-real gap) | {n_arenas} arènes ({n_agents} agents) | {args.threads} threads OpenMP", flush=True)
    print(f"  GPU         : {torch.cuda.get_device_name(0)} | VRAM: {vram_alloc_mb:.0f} Mo (budget {args.vram_mb} Mo)", flush=True)
    print(f"  Réseau PPO  : Actor/Critic SÉPARÉS {OBS_DIM}->{args.hidden}x3->{NUM_ACTIONS} + LayerNorm+SiLU ({n_params:,} params)", flush=True)
    print(f"  Récompenses : Zero-Sum But (±12+2) | Démo (±1.5) | VelBallToGoal | StrongTouch+Air | Kickoff | Boost √b", flush=True)
    print(f"  Durée cible : {args.minutes:.1f} min | Export: {MODEL_PATH}", flush=True)

    t_start = time.perf_counter()
    target_sec = max(10.0, args.minutes * 60.0)
    last_log_t = t_start
    last_eval_t = t_start - args.eval_interval_sec + 35.0
    last_save_t = t_start
    last_eval_metrics = {"taux_buts_pct": 0.0, "taux_touches_pct": 0.0, "vitesse_tir_moy_kmh": 0.0}

    win_goals = 0
    win_shot_sum = 0.0
    win_touches = 0
    win_air_t = 0
    win_demos = 0
    win_kick_cnt = 0
    win_kick_ms = 0
    win_steps = 0
    win_t0 = t_start
    cur_ent_coef = float(args.ent_coef)

    try:
        while not STOP_REQUESTED:
            elapsed = time.perf_counter() - t_start
            if iteration > 0 and elapsed >= target_sec:
                break

            progress = min(1.0, elapsed / target_sec)
            # Cosine LR decay (3e-4 -> 1e-4)
            cur_lr = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1.0 + math.cos(math.pi * progress))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            # Curriculum doux de shaping : 100 % sur la 1re heure -> 30 % à la fin (laisse Buts + VelBallToGoal dominer)
            shaping_scale = 1.0 if progress < 0.25 else max(0.30, 1.0 - 0.70 * ((progress - 0.25) / 0.75))
            # Entropie cible adaptative : 1.70 (exploration) -> 0.95 (exécution chirurgicale)
            target_ent = 1.70 - 0.75 * progress

            if iteration % 8 == 0 and len(opp_pool) > 0:
                opp_model.load_state_dict(random.choice(list(opp_pool)))
            if iteration > 0 and iteration % 200 == 0:
                opp_pool.append({k: v.detach().clone() for k, v in model.state_dict().items()})

            model.eval()
            with torch.no_grad():
                for t in range(T):
                    buf_obs[t].copy_(obs_gpu)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, val = model(obs_gpu)
                    logits_f = logits.float()
                    probs = torch.softmax(logits_f, dim=-1)
                    act = torch.multinomial(probs, 1).squeeze(-1)
                    logp = F.log_softmax(logits_f, dim=-1).gather(-1, act.unsqueeze(-1)).squeeze(-1)

                    if opp_indices.numel() > 0:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            opp_logits = opp_model.act_logits(obs_gpu[opp_indices])
                        opp_act = torch.multinomial(torch.softmax(opp_logits.float(), dim=-1), 1).squeeze(-1)
                        act[opp_indices] = opp_act

                    buf_act[t].copy_(act)
                    buf_logp[t].copy_(logp)
                    buf_val[t].copy_(val.float())

                    act_cpu[:] = act.to(dtype=torch.int32, device="cpu").numpy()
                    lib.frl_step(
                        handle,
                        act_cpu.ctypes.data,
                        8,
                        args.max_ep_steps,
                        args.no_touch_steps,
                        float(shaping_scale),
                        obs_cpu.ctypes.data,
                        rew_cpu.ctypes.data,
                        done_cpu.ctypes.data,
                        stats_cpu.ctypes.data,
                    )

                    obs_gpu.copy_(torch.from_numpy(obs_cpu), non_blocking=True)
                    buf_rew[t].copy_(torch.from_numpy(rew_cpu), non_blocking=True)
                    buf_done[t].copy_(torch.from_numpy(done_cpu.astype(np.float32)), non_blocking=True)

                    win_goals += int(stats_cpu[0] + stats_cpu[1])
                    win_touches += int(stats_cpu[2])
                    win_shot_sum += float(stats_cpu[3]) * 0.1
                    win_air_t += int(stats_cpu[4])
                    win_demos += int(stats_cpu[5])
                    win_kick_cnt += int(stats_cpu[6])
                    win_kick_ms += int(stats_cpu[7])

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, next_val = model(obs_gpu)
                next_val = next_val.float()

            # Calcul GAE sur GPU
            adv = torch.empty_like(buf_rew)
            last_gae = torch.zeros((n_agents,), dtype=torch.float32, device=device)
            for t in range(T - 1, -1, -1):
                not_done = 1.0 - buf_done[t]
                nv = next_val if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + args.gamma * nv * not_done - buf_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * not_done * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

            flat_mask = train_mask.unsqueeze(0).expand(T, n_agents).reshape(-1)
            f_obs = buf_obs.reshape(-1, OBS_DIM)[flat_mask]
            f_act = buf_act.reshape(-1)[flat_mask]
            f_logp = buf_logp.reshape(-1)[flat_mask]
            f_adv = adv.reshape(-1)[flat_mask]
            f_ret = ret.reshape(-1)[flat_mask]
            f_val = buf_val.reshape(-1)[flat_mask]

            adv_std = f_adv.std()
            if adv_std > 1e-6:
                f_adv = (f_adv - f_adv.mean()) / (adv_std + 1e-8)

            n_samples = f_obs.shape[0]
            mb = min(args.minibatch, n_samples)
            model.train()
            ent_sum = 0.0
            n_mb = 0
            for _ in range(args.epochs):
                perm = torch.randperm(n_samples, device=device)
                for start in range(0, n_samples, mb):
                    idx = perm[start : start + mb]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, v_pred = model(f_obs[idx])
                    logits_f = logits.float()
                    v_pred = v_pred.float()
                    log_probs = F.log_softmax(logits_f, dim=-1)
                    new_logp = log_probs.gather(-1, f_act[idx].unsqueeze(-1)).squeeze(-1)
                    probs = log_probs.exp()
                    entropy = -(probs * log_probs).sum(dim=-1).mean()

                    ratio = (new_logp - f_logp[idx]).exp()
                    surr1 = ratio * f_adv[idx]
                    surr2 = torch.clamp(ratio, 0.8, 1.2) * f_adv[idx]
                    pol_loss = -torch.min(surr1, surr2).mean()

                    v_clip = f_val[idx] + torch.clamp(v_pred - f_val[idx], -2.5, 2.5)
                    v_loss = 0.5 * torch.max((v_pred - f_ret[idx]).pow(2), (v_clip - f_ret[idx]).pow(2)).mean()

                    loss = pol_loss + 0.5 * v_loss - cur_ent_coef * entropy
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()

                    ent_sum += float(entropy.item())
                    n_mb += 1

            iter_ent = ent_sum / max(1, n_mb)
            if iter_ent < target_ent - 0.15:
                cur_ent_coef = min(0.035, cur_ent_coef * 1.02)
            elif iter_ent > target_ent + 0.20:
                cur_ent_coef = max(0.002, cur_ent_coef * 0.985)

            iteration += 1
            step_delta = T * n_agents
            total_agent_steps += step_delta
            win_steps += step_delta

            now = time.perf_counter()
            if iteration <= 3 or (now - last_log_t) >= 10.0:
                dt_win = max(1e-3, now - win_t0)
                sps = win_steps / dt_win
                hist_ret = float(buf_rew[:, 2 * n_self_arenas :: 2].sum().item()) / max(1, n_hist_arenas)
                elapsed_min = (now - t_start) / 60.0
                remain_min = max(0.0, args.minutes - elapsed_min)
                prog_pct = min(100.0, 100.0 * elapsed_min / max(0.1, args.minutes))
                shot_kmh = (win_shot_sum / win_goals) if win_goals > 0 else 0.0
                kick_s = (win_kick_ms / win_kick_cnt / 1000.0) if win_kick_cnt > 0 else 0.0
                print(
                    f"[{elapsed_min:5.1f}/{args.minutes:.0f} min | {prog_pct:4.1f}% | reste {remain_min:5.1f}m] "
                    f"steps={total_agent_steps:12,d} | SPS={int(sps):7,d} | return_ep={hist_ret:6.2f} | "
                    f"entropie={iter_ent:.2f} | Iter={iteration} | Buts={win_goals} ({shot_kmh:.0f} km/h) | "
                    f"Touch={win_touches:,d} | AirT={win_air_t:,d} | Demo={win_demos} | Kick={kick_s:.2f}s | sh={shaping_scale:.2f}",
                    flush=True,
                )
                last_log_t = now
                win_goals = 0
                win_shot_sum = 0.0
                win_touches = 0
                win_air_t = 0
                win_demos = 0
                win_kick_cnt = 0
                win_kick_ms = 0
                win_steps = 0
                win_t0 = now

            if iteration == 1 or (now - last_eval_t) >= args.eval_interval_sec:
                ev = eval_rocketsim_match(model, baseline_cpu, n_episodes=8, max_steps=300)
                elapsed_min = (time.perf_counter() - t_start) / 60.0
                last_eval_metrics = {
                    "taux_buts_pct": ev["goal_rate_pct"],
                    "taux_touches_pct": ev["touch_rate_pct"],
                    "vitesse_tir_moy_kmh": ev["shot_speed_kmh"],
                }
                print(
                    f">>> [Iter {iteration} | {elapsed_min:.1f} min | {total_agent_steps:,d} steps] "
                    f"Buts: {ev['goal_rate_pct']:.1f}% | Touches: {ev['touch_rate_pct']:.1f}% | "
                    f"Tir moy: {ev['shot_speed_kmh']:.1f} km/h | KickRS={ev['kickoff_time_s']:.2f}s | "
                    f"AirT_RS={int(ev['air_touches'])} | Air%={ev['airborne_pct']:.1f}% | "
                    f"RocketSim_H2H_vs_Gen0: {int(ev['goals_new'])}-{int(ev['goals_base'])}",
                    flush=True,
                )
                history.append(
                    {
                        "iter": iteration,
                        "timesteps": total_agent_steps,
                        "minutes_ecoulees": round(elapsed_min, 1),
                        "taux_buts_pct": ev["goal_rate_pct"],
                        "taux_touches_pct": ev["touch_rate_pct"],
                        "vitesse_tir_moy_kmh": ev["shot_speed_kmh"],
                        "kickoff_time_rs_s": ev["kickoff_time_s"],
                        "air_touches_rs": int(ev["air_touches"]),
                        "airborne_pct_rs": ev["airborne_pct"],
                        "goals_vs_gen0": int(ev["goals_new"]),
                        "conceded_vs_gen0": int(ev["goals_base"]),
                    }
                )
                save_checkpoint(model, optimizer, iteration, total_agent_steps, last_eval_metrics, history)
                last_eval_t = time.perf_counter()
                last_save_t = last_eval_t
            elif (now - last_save_t) >= 120.0:
                save_checkpoint(model, optimizer, iteration, total_agent_steps, last_eval_metrics, history)
                last_save_t = now

    finally:
        save_checkpoint(model, optimizer, iteration, total_agent_steps, last_eval_metrics, history)
        lib.frl_destroy(handle)
        print(f"=== Session FinalRL terminée proprement ({total_agent_steps:,d} agent steps, iter={iteration}) ===", flush=True)


if __name__ == "__main__":
    main()
