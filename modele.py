"""Architecture Actor-Critic séparée [512, 512, 512] + LayerNorm + SiLU pour FinalRL.

Inspirée directement de GigaLearnCPP / RLGym-PPO / Element :
  - Réseaux Actor et Critic SÉPARÉS (aucune interférence de gradients entre politique et valeur)
  - LayerNorm + SiLU (convergence rapide et stable sur 109 features d'observation)
  - Initialisation orthogonale propre (gain 0.01 sur la tête politique -> entropie initiale équilibrée)
  - Inférence CPU < 0,4 ms (compatible temps réel 120 Hz dans RLBot et RL Forge 3D Viewer)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

OBS_DIM = 109
NUM_ACTIONS = 90


def _init_orth(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)


def _build_mlp(in_dim: int, hidden: int, out_dim: int, out_gain: float) -> nn.Sequential:
    l1 = nn.Linear(in_dim, hidden)
    l2 = nn.Linear(hidden, hidden)
    l3 = nn.Linear(hidden, hidden)
    l4 = nn.Linear(hidden, out_dim)
    _init_orth(l1, np.sqrt(2.0))
    _init_orth(l2, np.sqrt(2.0))
    _init_orth(l3, np.sqrt(2.0))
    _init_orth(l4, out_gain)
    return nn.Sequential(
        l1, nn.LayerNorm(hidden), nn.SiLU(),
        l2, nn.LayerNorm(hidden), nn.SiLU(),
        l3, nn.LayerNorm(hidden), nn.SiLU(),
        l4,
    )


class FinalRLActorCritic(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, num_actions: int = NUM_ACTIONS, hidden: int = 512) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden = hidden
        self.actor = _build_mlp(obs_dim, hidden, num_actions, out_gain=0.01)
        self.critic = _build_mlp(obs_dim, hidden, 1, out_gain=1.0)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        val = self.critic(obs).squeeze(-1)
        return logits, val

    def act_logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)


def charger_modele(chemin: Path | str, device: str = "cpu") -> Tuple[FinalRLActorCritic, Dict[str, Any]]:
    ckpt = torch.load(str(chemin), map_location=device, weights_only=False)
    obs_dim = int(ckpt.get("obs_dim", OBS_DIM))
    num_actions = int(ckpt.get("num_actions", NUM_ACTIONS))
    hidden = int(ckpt.get("hidden", 512))
    net = FinalRLActorCritic(obs_dim=obs_dim, num_actions=num_actions, hidden=hidden).to(device)
    net.load_state_dict(ckpt["model_state"])
    net.eval()
    infos = {
        "iteration": int(ckpt.get("iteration", 0)),
        "agent_steps": int(ckpt.get("agent_steps", 0)),
        "timesteps": int(ckpt.get("timesteps", ckpt.get("agent_steps", 0))),
        "taux_buts_pct": float(ckpt.get("taux_buts_pct", 0.0)),
        "vitesse_tir_moy_kmh": float(ckpt.get("vitesse_tir_moy_kmh", 0.0)),
    }
    return net, infos


@torch.no_grad()
def choisir_action(modele: FinalRLActorCritic, obs: np.ndarray, deterministe: bool = True) -> np.ndarray:
    x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    logits = modele.act_logits(x)
    if deterministe:
        idx = int(torch.argmax(logits, dim=-1).item())
    else:
        probs = torch.softmax(logits, dim=-1)
        idx = int(torch.multinomial(probs, 1).item())
    return np.array([idx], dtype=np.int64)
