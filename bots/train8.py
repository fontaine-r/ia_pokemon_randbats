import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from gymnasium import Wrapper
from poke_env.battle import AbstractBattle
from poke_env.environment import SingleAgentWrapper, SinglesEnv
from poke_env.player import (
    BattleOrder,
    DefaultBattleOrder,
    MaxBasePowerPlayer,
    Player,
    RandomPlayer,
    SimpleHeuristicsPlayer,
)
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

try:
    from . import train7
except ImportError:
    import train7


BATTLE_FORMAT = train7.BATTLE_FORMAT
MODEL_PATH8 = Path(__file__).with_name("trained_agent8.zip")
SNAP_DIR8 = Path(__file__).with_name("snapshots8")


class LegalActionWrapper(Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self._action_mask: np.ndarray | None = None

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._action_mask = observation["action_mask"]
        return observation, info

    def step(self, action):
        if self._action_mask is None:
            raise RuntimeError("The environment must be reset before taking an action.")

        action = int(np.asarray(action).item())
        if not self._action_mask[action]:
            valid_actions = np.flatnonzero(self._action_mask)
            if not len(valid_actions):
                raise RuntimeError("The environment has no valid actions.")

            if action >= 6:
                regular_move = 6 + ((action - 6) % 4)
                action = (
                    regular_move
                    if self._action_mask[regular_move]
                    else int(valid_actions[0])
                )
            else:
                action = int(valid_actions[0])

        observation, reward, terminated, truncated, info = self.env.step(
            np.asarray(action)
        )
        self._action_mask = observation["action_mask"]
        return observation, reward, terminated, truncated, info


class DQNPlayer(Player):
    def __init__(self, model: DQN, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.model = model

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        if battle.wait:
            return DefaultBattleOrder()

        train7.check_alignment(battle)
        action_mask = train7.get_action_mask6(battle)
        valid_actions = np.flatnonzero(action_mask)
        if not len(valid_actions):
            raise RuntimeError("The battle has no valid actions.")

        observation = {
            "observation": train7.build_observation(battle),
            "action_mask": action_mask.astype(np.float32),
        }
        device = self.model.device
        observation_tensor = {
            key: torch.as_tensor(value, dtype=torch.float32, device=device).unsqueeze(0)
            for key, value in observation.items()
        }
        mask_tensor = observation_tensor["action_mask"].bool()
        with torch.no_grad():
            q_values = self.model.policy.q_net(observation_tensor)
            q_values = q_values.masked_fill(~mask_tensor, -torch.inf)
            action = int(q_values.argmax(dim=1).item())

        return SinglesEnv.action_to_order(np.asarray(action), battle)


def _initial_league(n_envs: int) -> list[tuple[str, Any]]:
    opponents = (
        [("baseline", None)] * 3
        + [("heuristics", None)] * 2
        + [("max_power", None), ("random", None)]
        + [("old", path) for path in train7._old_agent_paths()[-2:]]
    )
    if len(opponents) >= n_envs:
        return opponents[:n_envs]
    return opponents + [("baseline", None)] * (n_envs - len(opponents))


def _league8(snaps: list[Path], n_envs: int) -> list[tuple[str, Any]]:
    if not snaps:
        return _initial_league(n_envs)

    fixed = _initial_league(max(0, n_envs - 4))
    n_snap = n_envs - len(fixed)
    return fixed + [
        ("snap", snaps[-1] if i % 2 == 0 else random.choice(snaps))
        for i in range(n_snap)
    ]


def _make_env8(spec: tuple[str, Any]):
    def create():
        env = train7.SelfPlayEnv6(
            battle_format=BATTLE_FORMAT, log_level=40, open_timeout=None
        )
        player_kwargs = {
            "battle_format": BATTLE_FORMAT,
            "start_listening": False,
            "max_concurrent_battles": 1,
        }
        kind, argument = spec
        if kind == "baseline":
            opponent = train7.BaselinePlayer6(epsilon=0.05, **player_kwargs)
        elif kind == "heuristics":
            opponent = SimpleHeuristicsPlayer(**player_kwargs)
        elif kind == "max_power":
            opponent = MaxBasePowerPlayer(**player_kwargs)
        elif kind == "random":
            opponent = RandomPlayer(**player_kwargs)
        elif kind == "old":
            opponent = train7.load_agent(
                argument,
                start_listening=False,
                max_concurrent_battles=1,
            )
        elif kind == "snap":
            opponent_model = DQN.load(argument, device="cpu")
            opponent = DQNPlayer(opponent_model, **player_kwargs)
        else:
            raise ValueError(f"Unknown opponent type: {kind}")
        wrapped_env = SingleAgentWrapper(env, opponent)
        return Monitor(LegalActionWrapper(wrapped_env))

    return create


def train_q(
    model_path: str | Path = MODEL_PATH8,
    n_phases: int = 8,
    steps_per_phase: int = 42_144,
    n_envs: int = 12,
    eval_battles: int = 60,
    snap_dir: str | Path = SNAP_DIR8,
) -> DQN:
    if n_phases < 1 or steps_per_phase < 1 or n_envs < 1 or eval_battles < 1:
        raise ValueError("Training phases, steps, environments, and battles must be positive.")

    model_path = Path(model_path)
    snap_dir = Path(snap_dir)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    player_kwargs = {
        "battle_format": BATTLE_FORMAT,
        "max_concurrent_battles": 10,
    }
    vec_env = SubprocVecEnv(
        [_make_env8(spec) for spec in _league8([], n_envs)]
    )
    vec_env_closed = False
    snaps: list[Path] = []

    try:
        dqn = DQN(
            "MultiInputPolicy",
            vec_env,
            learning_rate=1e-4,
            buffer_size=100_000,
            learning_starts=5_000,
            batch_size=256,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=10_000,
            exploration_fraction=0.20,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,
            device="cpu",
            verbose=1,
        )

        best = -float("inf")
        for phase in range(1, n_phases + 1):
            if phase > 1:
                vec_env.close()
                vec_env = SubprocVecEnv(
                    [_make_env8(spec) for spec in _league8(snaps, n_envs)]
                )
                vec_env_closed = False
                dqn.set_env(vec_env)

            print(f"Phase {phase}/{n_phases}", flush=True)
            dqn.learn(
                total_timesteps=steps_per_phase,
                reset_num_timesteps=False,
            )

            snap = snap_dir / f"dqn_snap_{phase:02d}"
            dqn.save(snap)
            snaps.append(snap)

            results = train7.evaluate(
                DQNPlayer(dqn, **player_kwargs),
                eval_battles,
            )
            score = float(np.mean(list(results.values())))
            print(f"Phase {phase}: score = {score:.3f}", flush=True)

            if score > best:
                best = score
                dqn.save(model_path)
                print(f"New best model: {best:.3f}", flush=True)

        vec_env.close()
        vec_env_closed = True
        final = DQN.load(model_path, device="cpu")
        train7.evaluate(
            DQNPlayer(final, **player_kwargs),
            eval_battles * 3,
        )
        return final
    finally:
        if not vec_env_closed:
            vec_env.close()


if __name__ == "__main__":
    train_q()
