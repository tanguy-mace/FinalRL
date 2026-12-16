"""Adaptateur RocketSim / RLBot v5 (`rlgym_compat`) pour FinalRL.

Produit le vecteur d'observation canonique 109D EXACTEMENT identique à `write_obs_109()`
dans `finalrl_sim.cpp` (zéro sim-to-real gap entre l'entraînement C++ et le vrai jeu Rocket League !).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from rlgym.api import AgentID, ObsBuilder, RLGym
from rlgym.rocket_league import common_values
from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.done_conditions import AnyCondition, GoalCondition, NoTouchTimeoutCondition, TimeoutCondition
from rlgym.rocket_league.reward_functions import GoalReward
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence

OBS_DIM = 109
NUM_PADS = 34
FIELD_Y = 5120.0
INV_P = 1.0 / 4096.0
INV_V = 1.0 / 2300.0
INV_W = 1.0 / 5.5
INV_BW = 1.0 / 6.0
INV_G = 1.0 / 6000.0

TABLE_ACTIONS = LookupTableAction.make_lookup_table().astype(np.float32)


class MonObservation(ObsBuilder[AgentID, np.ndarray, GameState, Tuple[str, int]]):
    def get_obs_space(self, agent: AgentID) -> Tuple[str, int]:
        return "real", OBS_DIM

    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        pass

    def build_obs(
        self,
        agents: List[AgentID],
        state: GameState,
        shared_info: Dict[str, Any],
    ) -> Dict[AgentID, np.ndarray]:
        out: Dict[AgentID, np.ndarray] = {}
        cars = list(state.cars.items())
        pad_timers = state.boost_pad_timers
        prev_actions = shared_info.get("prev_actions", {}) if isinstance(shared_info, dict) else {}

        for ag in agents:
            me = state.cars[ag]
            opp = next((c for oid, c in cars if oid != ag), me)
            is_orange = (me.team_num == common_values.ORANGE_TEAM)
            s = -1.0 if is_orange else 1.0

            def inv(v: np.ndarray) -> np.ndarray:
                return np.array([v[0] * s, v[1] * s, v[2]], dtype=np.float32)

            bpos = inv(state.ball.position)
            bvel = inv(state.ball.linear_velocity)
            bang = inv(state.ball.angular_velocity)

            mpos = inv(me.physics.position)
            mvel = inv(me.physics.linear_velocity)
            mfwd = inv(me.physics.forward)
            mrgt = inv(me.physics.right)
            mup = inv(me.physics.up)
            mang = inv(me.physics.angular_velocity)

            opos = inv(opp.physics.position)
            ovel = inv(opp.physics.linear_velocity)
            ofwd = inv(opp.physics.forward)
            oup = inv(opp.physics.up)

            rb = bpos - mpos
            rvb = bvel - mvel
            g_opp = np.array([0.0, FIELD_Y, 150.0], dtype=np.float32) - mpos
            g_own = np.array([0.0, -FIELD_Y, 150.0], dtype=np.float32) - mpos
            ro = opos - mpos

            me_boost = float(me.boost_amount / 100.0 if me.boost_amount > 1.0 else me.boost_amount)
            opp_boost = float(opp.boost_amount / 100.0 if opp.boost_amount > 1.0 else opp.boost_amount)
            me_has_jump = 1.0 if (not me.has_jumped or me.on_ground) else 0.0
            me_has_flip = 1.0 if (
                me.on_ground or bool(getattr(me, "has_flip", getattr(me, "can_flip", not getattr(me, "has_flipped", False))))
            ) else 0.0
            opp_has_flip = 1.0 if (
                opp.on_ground or bool(getattr(opp, "has_flip", getattr(opp, "can_flip", not getattr(opp, "has_flipped", False))))
            ) else 0.0
            hb_val = float(getattr(me, "handbrake", 0.0))
            me_demo = 1.0 if bool(getattr(me, "is_demoed", False)) else 0.0
            opp_demo = 1.0 if bool(getattr(opp, "is_demoed", False)) else 0.0

            pa = prev_actions.get(ag)
            if pa is None or len(pa) != 8:
                pa_arr = np.zeros(8, dtype=np.float32)
            else:
                pa_arr = np.asarray(pa, dtype=np.float32).reshape(8)

            vec = np.empty(OBS_DIM, dtype=np.float32)
            k = 0
            # 1. Balle (9)
            vec[k : k + 3] = bpos * INV_P; k += 3
            vec[k : k + 3] = bvel * INV_V; k += 3
            vec[k : k + 3] = bang * INV_BW; k += 3

            # 2. Moi (28)
            vec[k : k + 3] = mpos * INV_P; k += 3
            vec[k : k + 3] = mvel * INV_V; k += 3
            vec[k : k + 3] = mfwd; k += 3
            vec[k : k + 3] = mup; k += 3
            vec[k : k + 3] = mang * INV_W; k += 3

            vec[k] = float(np.dot(rb, mfwd)) * INV_P; k += 1
            vec[k] = float(np.dot(rb, mrgt)) * INV_P; k += 1
            vec[k] = float(np.dot(rb, mup)) * INV_P; k += 1
            vec[k] = float(np.dot(rvb, mfwd)) * INV_V; k += 1
            vec[k] = float(np.dot(rvb, mrgt)) * INV_V; k += 1
            vec[k] = float(np.dot(rvb, mup)) * INV_V; k += 1
            vec[k] = float(np.linalg.norm(rb)) * INV_P; k += 1

            vec[k] = float(np.clip(me_boost, 0.0, 1.0)); k += 1
            vec[k] = 1.0 if me.on_ground else 0.0; k += 1
            vec[k] = me_has_jump; k += 1
            vec[k] = me_has_flip; k += 1
            vec[k] = float(np.clip(hb_val, 0.0, 1.0)); k += 1
            vec[k] = me_demo; k += 1

            # 3. Cages locales (6)
            vec[k] = float(np.dot(g_opp, mfwd)) * INV_P; k += 1
            vec[k] = float(np.dot(g_opp, mrgt)) * INV_P; k += 1
            vec[k] = float(np.dot(g_opp, mup)) * INV_P; k += 1
            vec[k] = float(np.dot(g_own, mfwd)) * INV_P; k += 1
            vec[k] = float(np.dot(g_own, mrgt)) * INV_P; k += 1
            vec[k] = float(np.dot(g_own, mup)) * INV_P; k += 1

            # 4. Adversaire (19)
            vec[k : k + 3] = opos * INV_P; k += 3
            vec[k : k + 3] = ovel * INV_V; k += 3
            vec[k : k + 3] = ofwd; k += 3
            vec[k : k + 3] = oup; k += 3
            vec[k] = float(np.dot(ro, mfwd)) * INV_P; k += 1
            vec[k] = float(np.dot(ro, mrgt)) * INV_P; k += 1
            vec[k] = float(np.dot(ro, mup)) * INV_P; k += 1
            vec[k] = float(np.clip(opp_boost, 0.0, 1.0)); k += 1
            vec[k] = 1.0 if opp.on_ground else 0.0; k += 1
            vec[k] = opp_has_flip; k += 1
            vec[k] = opp_demo; k += 1

            # 5. Action précédente (8)
            vec[k : k + 8] = pa_arr; k += 8

            # 6. Distances & vitesse tactiques (5)
            vec[k] = float(np.linalg.norm(bvel)) * INV_V; k += 1
            vec[k] = float(np.linalg.norm(np.array([0.0, FIELD_Y, 150.0], dtype=np.float32) - bpos)) * INV_G; k += 1
            vec[k] = float(np.linalg.norm(np.array([0.0, -FIELD_Y, 150.0], dtype=np.float32) - bpos)) * INV_G; k += 1
            vec[k] = float(np.linalg.norm(np.array([0.0, -FIELD_Y, 150.0], dtype=np.float32) - mpos)) * INV_G; k += 1
            vec[k] = float(np.linalg.norm(bpos - opos)) * INV_P; k += 1

            # 7. Tous les 34 pads de boost (34)
            for p in range(NUM_PADS):
                idx = (NUM_PADS - 1 - p) if is_orange else p
                vec[k] = 1.0 if float(pad_timers[idx]) <= 0.0 else 0.0
                k += 1

            out[ag] = vec
        return out


def creer_environnement(render: bool = False) -> RLGym:
    return RLGym(
        state_mutator=MutatorSequence(FixedTeamSizeMutator(blue_size=1, orange_size=1), KickoffMutator()),
        obs_builder=MonObservation(),
        action_parser=RepeatAction(LookupTableAction(), repeats=8),
        reward_fn=GoalReward(),
        termination_cond=GoalCondition(),
        truncation_cond=AnyCondition(
            NoTouchTimeoutCondition(timeout_seconds=15.0),
            TimeoutCondition(timeout_seconds=40.0),
        ),
        transition_engine=RocketSimEngine(rlbot_delay=True),
    )
