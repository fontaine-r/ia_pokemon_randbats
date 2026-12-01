import asyncio
import random
import warnings
from pathlib import Path
from typing import Any, Awaitable
import numpy as np
import supersuit as ss
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium.spaces import Box, Discrete
from gymnasium.spaces import Dict as DictSpace
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import SubprocVecEnv
from poke_env.battle import AbstractBattle
from poke_env.data import GenData
from poke_env.environment import SingleAgentWrapper, SinglesEnv
from poke_env.player import (
    BattleOrder,
    DefaultBattleOrder,
    MaxBasePowerPlayer,
    Player,
    RandomPlayer,
    SimpleHeuristicsPlayer,
)
BATTLE_FORMAT = "gen9randombattle"
N_FEATURES = 12
MODEL_PATH2 = Path(__file__).with_name("trained_agent2.zip")
def get_action_mask(battle: AbstractBattle) -> np.ndarray:
    mask = np.array(SinglesEnv.get_action_mask(battle))
    if battle.active_pokemon is None or battle.opponent_active_pokemon is None:
        return mask

    available_move_ids = {move.id for move in battle.available_moves}
    type_chart = GenData.from_gen(battle.gen).type_chart
    known_moves = list(battle.active_pokemon.moves.values())[:4]

    for move_index, move in enumerate(known_moves):
        if move.id not in available_move_ids or move.category.name == "STATUS":
            continue
        effectiveness = move.type.damage_multiplier(
            battle.opponent_active_pokemon.type_1,
            battle.opponent_active_pokemon.type_2,
            type_chart=type_chart,
        )
        if effectiveness == 0:
            for action_index in (
                6 + move_index,
                10 + move_index,
                14 + move_index,
                18 + move_index,
                22 + move_index,
            ):
                if action_index < len(mask):
                    mask[action_index] = 0

    if not mask.any():
        return np.array(SinglesEnv.get_action_mask(battle))
    return mask
class MaskedActorCriticPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(
            *args,
            **kwargs,
            net_arch=[64, 64],
            features_extractor_class=FeaturesExtractor,
        )

    def forward(self, obs, deterministic=False):
        self._mask = obs["action_mask"]
        return super().forward(obs, deterministic)

    def evaluate_actions(self, obs, actions):
        self._mask = obs["action_mask"]
        return super().evaluate_actions(obs, actions)

    def _get_action_dist_from_latent(self, latent_pi):
        action_logits = self.action_net(latent_pi)
        mask = torch.where(self._mask == 1, 0, float("-inf"))
        return self.action_dist.proba_distribution(action_logits + mask)
class FeaturesExtractor(BaseFeaturesExtractor):
    """Extracts the observation tensor from the dict obs and declares features_dim
    so SB3 builds the MLP with the right input size."""

    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=N_FEATURES)

    def forward(self, obs):
        return obs["observation"]
class PolicyPlayer(Player):
    policy: ActorCriticPolicy | None

    def __init__(
        self, policy: ActorCriticPolicy | None = None, *args: Any, **kwargs: Any
    ):
        super().__init__(*args, **kwargs)
        self.policy = policy

    def choose_move(
        self, battle: AbstractBattle
    ) -> BattleOrder | Awaitable[BattleOrder]:
        if battle.wait:
            return DefaultBattleOrder()
        obs = self.embed_battle(battle)
        mask = get_action_mask(battle)
        with torch.no_grad():
            obs_dict = {
                "observation": torch.as_tensor(
                    obs, device=self.policy.device
                ).unsqueeze(0),
                "action_mask": torch.as_tensor(
                    mask, device=self.policy.device
                ).unsqueeze(0),
            }
            action, _, _ = self.policy.forward(obs_dict, deterministic=True)
        action = action.cpu().numpy()[0]
        return SinglesEnv.action_to_order(action, battle)

    @staticmethod
    def embed_battle(battle: AbstractBattle):
        moves_base_power = -np.ones(4)
        moves_dmg_multiplier = np.ones(4)
        available_moves = {move.id: move for move in battle.available_moves}
        if battle.active_pokemon is not None:
            for i, move in enumerate(list(battle.active_pokemon.moves.values())[:4]):
                available_move = available_moves.get(move.id)
                if available_move is None:
                    continue
                moves_base_power[i] = available_move.base_power / 100
                if battle.opponent_active_pokemon is not None:
                    moves_dmg_multiplier[i] = available_move.type.damage_multiplier(
                        battle.opponent_active_pokemon.type_1,
                        battle.opponent_active_pokemon.type_2,
                        type_chart=GenData.from_gen(battle.gen).type_chart,
                    )
        fainted_mon_team = len([mon for mon in battle.team.values() if mon.fainted]) / 6
        fainted_mon_opponent = (
            len([mon for mon in battle.opponent_team.values() if mon.fainted]) / 6
        )
        our_hp = (
            battle.active_pokemon.current_hp_fraction if battle.active_pokemon else 0.0
        )
        opp_hp = (
            battle.opponent_active_pokemon.current_hp_fraction
            if battle.opponent_active_pokemon
            else 0.0
        )
        return np.concatenate(
            [
                moves_base_power,
                moves_dmg_multiplier,
                [fainted_mon_team, fainted_mon_opponent],
                [our_hp, opp_hp],
            ],
            dtype=np.float32,
        )
class SelfPlayEnv(SinglesEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.observation_spaces = {
            agent: Box(-1, 4, shape=(N_FEATURES,), dtype=np.float32)
            for agent in self.possible_agents
        }

    def calc_reward(self, battle) -> float:
        return self.reward_computing_helper(
            battle,
            fainted_value=2.0,
            hp_value=1.0,
            status_value=0.5,
            victory_value=30.0,
        )

    def embed_battle(self, battle: AbstractBattle):
        return PolicyPlayer.embed_battle(battle)
class SelfPlayEnv2(SelfPlayEnv):
    def calc_reward2(self, battle) -> float:
        return self.reward_computing_helper(
            battle,
            fainted_value=3.0,
            hp_value=1.5,
            status_value=0.5,
            victory_value=50.0,
        )

    def calc_reward(self, battle) -> float:
        return self.calc_reward2(battle)
def train2(model_path: str | Path = MODEL_PATH2):
    num_envs = 4
    env = SelfPlayEnv2(battle_format=BATTLE_FORMAT, log_level=40, open_timeout=None)
    vec_env = ss.pettingzoo_env_to_vec_env_v1(env)
    vec_env = ss.concat_vec_envs_v1(
        vec_env,
        num_vec_envs=num_envs,
        num_cpus=num_envs,
        base_class="stable_baselines3",
    )
    ppo = PPO(
        MaskedActorCriticPolicy,
        vec_env,
        learning_rate=1e-4,
        n_steps=4096 // (2 * num_envs),
        batch_size=256,
        gamma=0.995,
        ent_coef=0.005,
        device="cpu",
    )

    ppo.learn(196_608)
    vec_env.close()
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    ppo.save(model_path)

    agent = PolicyPlayer(
        policy=ppo.policy, battle_format=BATTLE_FORMAT, max_concurrent_battles=10
    )
    opponents: list[Player] = [
        RandomPlayer(battle_format=BATTLE_FORMAT, max_concurrent_battles=10)
    ]
    asyncio.run(agent.battle_against(*opponents, n_battles=1))
    return agent

if __name__ == "__main__":
    train2()
