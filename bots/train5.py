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
N_FEATURES3 = 46
MODEL_PATH = Path(__file__).with_name("trained_agent.zip")
MODEL_PATH2 = Path(__file__).with_name("trained_agent2.zip")
MODEL_PATH3 = Path(__file__).with_name("trained_agent3.zip")
MODEL_PATH4 = Path(__file__).with_name("trained_agent4.zip")
MODEL_PATH5 = Path(__file__).with_name("trained_agent5.zip")
TRAINING_GAMMA = 0.995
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
class StrategicFeaturesExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=N_FEATURES3)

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
class StrategicMaskedActorCriticPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(
            *args,
            **kwargs,
            net_arch=[128, 128],
            features_extractor_class=StrategicFeaturesExtractor,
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
def _best_damage_score(attacker, target, type_chart) -> float:
    if attacker is None or target is None:
        return 0.0

    best_score = 0.0
    for move in attacker.moves.values():
        if move.category.name == "STATUS":
            continue
        effectiveness = move.type.damage_multiplier(
            target.type_1, target.type_2, type_chart=type_chart
        )
        best_score = max(best_score, move.base_power * effectiveness)
    return min(best_score / 600.0, 1.0)
class StrategicPolicyPlayer(PolicyPlayer):
    @staticmethod
    def embed_battle(battle: AbstractBattle):
        base_features = PolicyPlayer.embed_battle(battle)
        team = list(battle.team.values())[:6]
        type_chart = GenData.from_gen(battle.gen).type_chart
        team_hp = []
        team_offense = []
        team_threat = []

        for index in range(6):
            pokemon = team[index] if index < len(team) else None
            team_hp.append(
                pokemon.current_hp_fraction if pokemon is not None else 0.0
            )
            team_offense.append(
                _best_damage_score(
                    pokemon, battle.opponent_active_pokemon, type_chart
                )
            )
            team_threat.append(
                _best_damage_score(battle.opponent_active_pokemon, pokemon, type_chart)
            )

        boost_names = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")

        def active_features(pokemon):
            if pokemon is None:
                return [0.0] * 8
            boosts = [
                max(-6, min(6, pokemon.boosts.get(name, 0))) / 6
                for name in boost_names
            ]
            return boosts + [float(pokemon.status is not None)]

        return np.concatenate(
            [
                base_features,
                team_hp,
                team_offense,
                team_threat,
                active_features(battle.active_pokemon),
                active_features(battle.opponent_active_pokemon),
            ],
            dtype=np.float32,
        )
def load_agent(model_path: str | Path = MODEL_PATH, **player_kwargs: Any) -> PolicyPlayer:
    """Load a previously trained agent without running training again."""
    ppo = PPO.load(model_path, device="cpu")
    player_kwargs.setdefault("battle_format", BATTLE_FORMAT)
    player_kwargs.setdefault("max_concurrent_battles", 10)
    observation_space = ppo.observation_space
    observation_shape = observation_space.spaces["observation"].shape
    if observation_shape == (N_FEATURES3,):
        player_class = StrategicPolicyPlayer
    elif observation_shape == (N_FEATURES,):
        player_class = PolicyPlayer
    else:
        raise ValueError(
            f"Unsupported agent observation shape: {observation_shape}"
        )
    return player_class(policy=ppo.policy, **player_kwargs)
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
class SelfPlayEnv3(SelfPlayEnv2):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.observation_spaces = {
            agent: Box(-1, 4, shape=(N_FEATURES3,), dtype=np.float32)
            for agent in self.possible_agents
        }

    def embed_battle(self, battle: AbstractBattle):
        return StrategicPolicyPlayer.embed_battle(battle)
class SelfPlayEnv5(SelfPlayEnv3):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._last_matchup_potential: dict[AbstractBattle, float] = {}

    @staticmethod
    def _matchup_potential(battle: AbstractBattle) -> float:
        active = battle.active_pokemon
        opponent = battle.opponent_active_pokemon
        if active is None or opponent is None:
            return 0.0

        type_chart = GenData.from_gen(battle.gen).type_chart
        offensive_potential = _best_damage_score(active, opponent, type_chart)
        defensive_pressure = _best_damage_score(opponent, active, type_chart)
        return (
            active.current_hp_fraction * offensive_potential
            - opponent.current_hp_fraction * defensive_pressure
        )

    def calc_reward(self, battle: AbstractBattle) -> float:
        reward = self.reward_computing_helper(
            battle,
            fainted_value=3.0,
            hp_value=1.5,
            status_value=0.5,
            victory_value=50.0,
        )
        potential = (
            0.0 if battle.finished else self._matchup_potential(battle)
        )
        shaping_reward = 0.0
        if battle in self._last_matchup_potential:
            previous_potential = self._last_matchup_potential[battle]
            shaping_reward = TRAINING_GAMMA * potential - previous_potential

        if battle.finished:
            self._last_matchup_potential.pop(battle, None)
        else:
            self._last_matchup_potential[battle] = potential

        return reward + shaping_reward
def _create_training_env(
    opponent_name: str, env_class: type[SelfPlayEnv3] = SelfPlayEnv3
):
    def create_env():
        env = env_class(battle_format=BATTLE_FORMAT, log_level=40, open_timeout=None)
        if opponent_name == "agent1":
            opponent = load_agent(
                MODEL_PATH, start_listening=False, max_concurrent_battles=1
            )
        elif opponent_name == "agent2":
            opponent = load_agent(
                MODEL_PATH2, start_listening=False, max_concurrent_battles=1
            )
        elif opponent_name == "agent3":
            opponent = load_agent(
                MODEL_PATH3, start_listening=False, max_concurrent_battles=1
            )
        elif opponent_name == "agent4":
            opponent = load_agent(
                MODEL_PATH4, start_listening=False, max_concurrent_battles=1
            )
        elif opponent_name == "random":
            opponent = RandomPlayer(
                battle_format=BATTLE_FORMAT,
                start_listening=False,
                max_concurrent_battles=1,
            )
        elif opponent_name == "max_power":
            opponent = MaxBasePowerPlayer(
                battle_format=BATTLE_FORMAT,
                start_listening=False,
                max_concurrent_battles=1,
            )
        elif opponent_name == "heuristics":
            opponent = SimpleHeuristicsPlayer(
                battle_format=BATTLE_FORMAT,
                start_listening=False,
                max_concurrent_battles=1,
            )
        else:
            raise ValueError(f"Unknown training opponent: {opponent_name}")
        return Monitor(SingleAgentWrapper(env, opponent))

    return create_env
def _train_against_opponent_pool(
    model_path: str | Path,
    total_timesteps: int,
    env_class: type[SelfPlayEnv3] = SelfPlayEnv3,
):
    opponent_names = (
        "agent1",
        "agent2",
        "agent3",
        "agent4",
        "random",
        "max_power",
        "heuristics",
    )
    vec_env = SubprocVecEnv(
        [_create_training_env(name, env_class) for name in opponent_names]
    )
    ppo = PPO(
        StrategicMaskedActorCriticPolicy,
        vec_env,
        learning_rate=1e-4,
        n_steps=1024,
        batch_size=256,
        gamma=TRAINING_GAMMA,
        ent_coef=0.003,
        device="cpu",
    )

    ppo.learn(total_timesteps)
    vec_env.close()
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    ppo.save(model_path)

    agent = StrategicPolicyPlayer(
        policy=ppo.policy, battle_format=BATTLE_FORMAT, max_concurrent_battles=10
    )
    opponents: list[Player] = [
        RandomPlayer(battle_format=BATTLE_FORMAT, max_concurrent_battles=10),
        MaxBasePowerPlayer(battle_format=BATTLE_FORMAT, max_concurrent_battles=10),
        SimpleHeuristicsPlayer(battle_format=BATTLE_FORMAT, max_concurrent_battles=10),
    ]
    asyncio.run(agent.battle_against(*opponents, n_battles=5))
    return agent
def train5(model_path: str | Path = MODEL_PATH5):
    return _train_against_opponent_pool(
        model_path,
        total_timesteps=786_432,
        env_class=SelfPlayEnv5,
    )

if __name__ == "__main__":
    train5()
