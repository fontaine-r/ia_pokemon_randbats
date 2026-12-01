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


MODEL_PATH6 = Path(__file__).with_name("trained_agent6.zip")
SNAP_DIR = Path(__file__).with_name("snapshots6")
GAMMA6 = 0.99
N_ACTIONS = 26
N_SLOTS = 10
N_ACT = 16
N_GLOBAL = 117
N_OBS = N_GLOBAL + N_SLOTS * N_ACT
TYPE_NAMES = [
    "NORMAL", "FIRE", "WATER", "ELECTRIC", "GRASS", "ICE", "FIGHTING", "POISON",
    "GROUND", "FLYING", "PSYCHIC", "BUG", "ROCK", "GHOST", "DRAGON", "DARK",
    "STEEL", "FAIRY",
]
BOOSTS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")
SIDE_CONDS = (
    ("STEALTH_ROCK", 1), ("SPIKES", 3), ("TOXIC_SPIKES", 2), ("STICKY_WEB", 1),
    ("REFLECT", 1), ("LIGHT_SCREEN", 1), ("AURORA_VEIL", 1), ("TAILWIND", 1),
)
HAZARDS = {
    "stealthrock": ("STEALTH_ROCK", 1),
    "spikes": ("SPIKES", 3),
    "toxicspikes": ("TOXIC_SPIKES", 2),
    "stickyweb": ("STICKY_WEB", 1),
}
ABILITY_IMMUNITY = {
    "levitate": "GROUND", "eartheater": "GROUND", "flashfire": "FIRE",
    "wellbakedbody": "FIRE", "waterabsorb": "WATER", "stormdrain": "WATER",
    "dryskin": "WATER", "voltabsorb": "ELECTRIC", "lightningrod": "ELECTRIC",
    "motordrive": "ELECTRIC", "sapsipper": "GRASS",
}
STATUS_IDX = {"BRN": 0, "PAR": 1, "SLP": 2, "PSN": 3, "TOX": 3, "FRZ": 4}
G_OWN_HP, G_OPP_HP, G_ALIVE_ME, G_ALIVE_OPP = 0, 1, 2, 3
G_CAN_TERA, G_THREAT, G_MY_BEST = 54, 61, 62
_TYPE_CHARTS: dict[int, Any] = {}
_ALIGN_CHECKED = False
def _type_chart(gen: int):
    if gen not in _TYPE_CHARTS:
        _TYPE_CHARTS[gen] = GenData.from_gen(gen).type_chart
    return _TYPE_CHARTS[gen]
def _types(p) -> list:
    ts = [t for t in (p.types or ()) if t is not None]
    if not ts and p.type_1 is not None:
        ts = [p.type_1]
    return ts
def _eff(mtype, dfn, tc) -> float:
    ts = _types(dfn)
    if not ts:
        return 1.0
    try:
        return float(
            mtype.damage_multiplier(ts[0], ts[1] if len(ts) > 1 else None, type_chart=tc)
        )
    except Exception:
        return 1.0
def _boost(b: int) -> float:
    return (2 + b) / 2 if b >= 0 else 2 / (2 - b)
def _stat(p, name: str) -> float:
    s = (p.stats or {}).get(name)
    if s:
        return float(s)
    base = p.base_stats[name]
    lvl = p.level or 80
    core = (2 * base + 31 + 21) * lvl // 100
    return float(core + lvl + 10 if name == "hp" else core + 5)
def _max_hp(p, own: bool) -> float:
    if own and p.max_hp:
        return float(p.max_hp)
    return _stat(p, "hp")
def _speed(p) -> float:
    s = _stat(p, "spe") * _boost(p.boosts.get("spe", 0))
    if p.status is not None and p.status.name == "PAR":
        s *= 0.5
    if p.item == "choicescarf":
        s *= 1.5
    return s
def _acc(m) -> float:
    a = m.accuracy
    return 1.0 if (a is True or a is None) else float(min(a, 1.0))
def _dmg_core(att, dfn, mtype, phys: bool, bp: float, tc) -> float:
    level = att.level or 80
    a_name, d_name = ("atk", "def") if phys else ("spa", "spd")
    A = _stat(att, a_name) * _boost(att.boosts.get(a_name, 0))
    D = _stat(dfn, d_name) * _boost(dfn.boosts.get(d_name, 0))
    base = ((2 * level / 5 + 2) * bp * A / max(D, 1.0)) / 50 + 2
    stab = 1.5 if mtype in _types(att) else 1.0
    burn = 0.5 if (phys and att.status is not None and att.status.name == "BRN") else 1.0
    item = 1.0
    if att.item == "choiceband" and phys:
        item = 1.5
    elif att.item == "choicespecs" and not phys:
        item = 1.5
    elif att.item == "lifeorb":
        item = 1.3
    return base * stab * burn * item * 0.925
def _move_damage(att, dfn, move, tc) -> tuple[float, float]:
    if move.category.name == "STATUS":
        return 0.0, 1.0
    eff = _eff(move.type, dfn, tc)
    ab = getattr(dfn, "ability", None)
    if ab in ABILITY_IMMUNITY and ABILITY_IMMUNITY[ab] == move.type.name:
        eff = 0.0
    if eff == 0:
        return 0.0, 0.0
    fixed = getattr(move, "damage", 0)
    if fixed:
        return (float(att.level or 80) if fixed == "level" else float(fixed)), eff
    bp = move.base_power or 60
    phys = move.category.name == "PHYSICAL"
    d = _dmg_core(att, dfn, move.type, phys, bp, tc) * eff
    hits = getattr(move, "expected_hits", 1) or 1
    return d * hits, eff
def _threat(att, dfn, tc, att_own: bool, dfn_own: bool) -> float:
    best, n_known = 0.0, 0
    for m in att.moves.values():
        if m.category.name == "STATUS":
            continue
        n_known += 1
        d, _ = _move_damage(att, dfn, m, tc)
        best = max(best, d * _acc(m))
    if not att_own and n_known < 4:
        phys = _stat(att, "atk") >= _stat(att, "spa")
        for t in _types(att):
            d = _dmg_core(att, dfn, t, phys, 80, tc) * _eff(t, dfn, tc) * 0.8
            best = max(best, d)
    return float(min(best / _max_hp(dfn, dfn_own), 1.5))
def _type_vec(types) -> list[float]:
    names = {t.name for t in types if t is not None}
    return [1.0 if n in names else 0.0 for n in TYPE_NAMES]
def _status_vec(p) -> list[float]:
    v = [0.0] * 5
    if p.status is not None and p.status.name in STATUS_IDX:
        v[STATUS_IDX[p.status.name]] = 1.0
    return v
def _boost_vec(p) -> list[float]:
    return [max(-6, min(6, p.boosts.get(n, 0))) / 6 for n in BOOSTS]
def _side_vec(conds: dict) -> list[float]:
    present = {c.name: v for c, v in conds.items()}
    return [min(present.get(n, 0) / cap, 1.0) for n, cap in SIDE_CONDS]
def _any_name(d: dict, *needles: str) -> float:
    names = [k.name for k in d]
    return float(any(n in name for name in names for n in needles))
def _move_features(me, opp, m, tc, ctx, opp_side) -> list[float]:
    f = [0.0] * N_ACT
    status = m.category.name == "STATUS"
    dmg, eff = _move_damage(me, opp, m, tc)
    acc = _acc(m)
    f[0], f[1] = 1.0, 1.0
    f[2] = min(dmg * acc / ctx["opp_max"], 1.5)
    f[3] = float((not status) and dmg > 0 and dmg >= ctx["opp_cur"])
    f[4] = acc
    f[5] = max(-1.0, min(1.0, m.priority / 3.0))
    f[6] = float((not status) and m.type in _types(me))
    f[7] = eff / 4.0
    f[8] = float(status)
    f[9] = float((getattr(m, "heal", 0) or 0) > 0)
    sb = getattr(m, "self_boost", None) or (
        m.boosts if getattr(m, "target", None) == "self" else None
    )
    f[10] = float(bool(sb) and any(v > 0 for v in sb.values()))
    h = HAZARDS.get(m.id)
    f[11] = float(h is not None and opp_side.get(h[0], 0) < h[1])
    f[12] = float(getattr(m, "status", None) is not None and opp.status is None)
    f[13] = (m.current_pp / m.max_pp) if getattr(m, "max_pp", 0) else 1.0
    f[14] = float(ctx["outspeed"] or m.priority > 0)
    f[15] = float(bool(getattr(m, "self_switch", False)))
    return f
def _switch_features(c, opp, tc, ctx) -> list[float]:
    f = [0.0] * N_ACT
    f[0] = 1.0
    f[2] = c.current_hp_fraction
    best, best_eff = 0.0, 0.0
    for m in c.moves.values():
        if m.category.name == "STATUS":
            continue
        d, e = _move_damage(c, opp, m, tc)
        best = max(best, d * _acc(m))
        best_eff = max(best_eff, e)
    f[3] = min(best / ctx["opp_max"], 1.5)
    f[4] = _threat(opp, c, tc, False, True)
    f[5] = float(_speed(c) > ctx["opp_spe"])
    f[6] = float(best > 0 and best >= ctx["opp_cur"])
    f[7] = float(f[4] >= c.current_hp_fraction)
    f[8] = float(c.status is not None)
    f[9] = best_eff / 4.0
    opp_types = _types(opp)
    f[10] = max((_eff(t, c, tc) for t in opp_types), default=1.0) / 4.0
    return f
def build_observation(battle: AbstractBattle) -> np.ndarray:
    obs = np.zeros(N_OBS, dtype=np.float32)
    me, opp = battle.active_pokemon, battle.opponent_active_pokemon
    if me is None or opp is None:
        return obs
    tc = _type_chart(battle.gen)
    team = list(battle.team.values())[:6]
    opp_max = _max_hp(opp, False)
    ctx = {
        "opp_max": opp_max,
        "opp_cur": opp.current_hp_fraction * opp_max,
        "opp_spe": _speed(opp),
        "outspeed": _speed(me) > _speed(opp),
    }
    opp_side = {c.name: v for c, v in battle.opponent_side_conditions.items()}

    slots = np.zeros((N_SLOTS, N_ACT), dtype=np.float32)
    for j, c in enumerate(team):
        if not c.fainted and not c.active:
            slots[j] = _switch_features(c, opp, tc, ctx)
    available = {m.id: m for m in battle.available_moves}
    for i, m in enumerate(list(me.moves.values())[:4]):
        am = available.get(m.id)
        if am is not None:
            slots[6 + i] = _move_features(me, opp, am, tc, ctx, opp_side)

    alive_me = sum(not c.fainted for c in team)
    alive_opp = max(0, 6 - sum(c.fainted for c in battle.opponent_team.values()))
    my_best = float(slots[6:10, 2].max())
    threat = _threat(opp, me, tc, False, True)
    tera_type = getattr(me, "tera_type", None)

    g = []
    g += [me.current_hp_fraction, opp.current_hp_fraction]
    g += [alive_me / 6, alive_opp / 6]
    g += _boost_vec(me) + _boost_vec(opp)
    g += _status_vec(me) + _status_vec(opp)
    g += [
        float(ctx["outspeed"]),
        float(np.clip(np.log2(_speed(me) / max(_speed(opp), 1.0)), -2, 2) / 2),
    ]
    g += _side_vec(battle.side_conditions) + _side_vec(battle.opponent_side_conditions)
    w = battle.weather or {}
    g += [
        _any_name(w, "SUN", "DESOLATE"),
        _any_name(w, "RAIN", "PRIMORDIAL"),
        _any_name(w, "SAND"),
        _any_name(w, "SNOW", "HAIL"),
    ]
    fl = battle.fields or {}
    g += [
        _any_name(fl, "ELECTRIC"),
        _any_name(fl, "GRASSY"),
        _any_name(fl, "MISTY"),
        _any_name(fl, "PSYCHIC"),
    ]
    g += [
        float(bool(getattr(battle, "can_tera", False))),
        float(bool(getattr(battle, "used_tera", False))),
        float(bool(getattr(battle, "opponent_used_tera", False))),
    ]
    g += [
        min(battle.turn / 50, 1.0),
        float(bool(battle.force_switch)),
        float(bool(getattr(battle, "trapped", False))),
    ]
    g += [len(opp.moves) / 4]
    g += [threat, my_best]
    g += _type_vec(_types(me)) + _type_vec(_types(opp)) + _type_vec([tera_type])
    assert len(g) == N_GLOBAL, len(g)
    obs[:N_GLOBAL] = np.clip(np.asarray(g, dtype=np.float32), -5, 5)
    obs[N_GLOBAL:] = slots.reshape(-1)
    return obs
def get_action_mask6(battle: AbstractBattle) -> np.ndarray:
    mask = np.array(SinglesEnv.get_action_mask(battle))
    if battle.active_pokemon is None or battle.opponent_active_pokemon is None:
        return mask
    tc = _type_chart(battle.gen)
    opp = battle.opponent_active_pokemon
    available = {m.id for m in battle.available_moves}
    for i, m in enumerate(list(battle.active_pokemon.moves.values())[:4]):
        if m.id not in available or m.category.name == "STATUS":
            continue
        if _eff(m.type, opp, tc) == 0:
            for a in (6 + i, 10 + i, 14 + i, 18 + i, 22 + i):
                if a < len(mask):
                    mask[a] = 0
    if not mask.any():
        return np.array(SinglesEnv.get_action_mask(battle))
    return mask
def check_alignment(battle: AbstractBattle) -> None:
    global _ALIGN_CHECKED
    if _ALIGN_CHECKED or battle.active_pokemon is None:
        return
    _ALIGN_CHECKED = True
    try:
        mask = SinglesEnv.get_action_mask(battle)
        team = list(battle.team.values())
        moves = list(battle.active_pokemon.moves.values())
        for a in range(10):
            if a >= len(mask) or not mask[a]:
                continue
            o = getattr(SinglesEnv.action_to_order(np.asarray(a), battle), "order", None)
            if a < 6:
                ok = getattr(o, "species", None) == team[a].species
            else:
                ok = getattr(o, "id", None) == moves[a - 6].id
            if not ok:
                warnings.warn(
                    f"[train6] action/feature misalignment at action {a}: {o}"
                )
                return
    except Exception as exc:
        warnings.warn(f"[train6] alignment check could not run: {exc}")
def score_actions(obs: np.ndarray, mask: np.ndarray, battle: AbstractBattle) -> int:
    g = obs[:N_GLOBAL]
    slots = obs[N_GLOBAL:].reshape(N_SLOTS, N_ACT)
    own_hp, opp_hp = g[G_OWN_HP], g[G_OPP_HP]
    threat = g[G_THREAT]
    scores = np.full(N_ACTIONS, -1e9)

    if battle.force_switch:
        for j in range(6):
            if mask[j]:
                f = slots[j]
                scores[j] = (
                    1.8 * min(f[3], opp_hp)
                    - 1.8 * min(f[4], 1.0)
                    + 0.4 * f[5]
                    + 0.4 * f[2]
                )
        return int(np.argmax(scores))

    for i in range(4):
        a = 6 + i
        if not mask[a]:
            continue
        f = slots[a]
        if f[8]:
            s = 0.8 * f[12] * float(opp_hp > 0.4)
            s += 2.0 * f[9] * max(0.0, 0.65 - own_hp)
            s += 0.7 * f[10] * float(own_hp > 0.7 and threat < 0.4)
            s += 0.6 * f[11] * float(g[G_ALIVE_OPP] >= 0.5)
            s -= 0.3
        else:
            s = 3.0 * min(f[2], opp_hp) + 1.5 * f[3] * (1.0 if f[14] else 0.6)
            s += 0.2 * f[5] * f[3] + 0.15 * f[15]
        s -= 1.8 * min(threat, 1.0) * (1.0 - f[3] * f[14])
        scores[a] = s
    for j in range(6):
        if mask[j]:
            f = slots[j]
            scores[j] = (
                1.8 * min(f[3], opp_hp)
                - 1.8 * min(f[4], 1.0)
                + 0.4 * f[5]
                + 0.4 * f[2]
                - 0.9
            )
    if not (scores > -1e8).any():
        return int(np.argmax(mask))
    action = int(np.argmax(scores))
    late_game = g[G_ALIVE_ME] <= 0.5 or g[G_ALIVE_OPP] <= 0.5
    if (
        6 <= action < 10
        and g[G_CAN_TERA]
        and own_hp >= 0.6
        and late_game
        and not slots[action, 8]
        and mask[action + 16]
    ):
        action += 16
    return action
class BaselinePlayer6(Player):
    def __init__(self, *args, epsilon: float = 0.0, record: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.epsilon, self.record = epsilon, record
        self._traj: dict[str, list] = {}
        self.data: list = []

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        if battle.wait:
            return DefaultBattleOrder()
        check_alignment(battle)
        obs, mask = build_observation(battle), get_action_mask6(battle)
        if battle.active_pokemon is None or battle.opponent_active_pokemon is None:
            action = int(np.argmax(mask))
        elif random.random() < self.epsilon:
            valid = [a for a in range(10) if mask[a]]
            action = random.choice(valid) if valid else int(np.argmax(mask))
        else:
            action = score_actions(obs, mask, battle)
        if self.record:
            self._traj.setdefault(battle.battle_tag, []).append(
                (obs, mask.astype(np.float32), action)
            )
        return SinglesEnv.action_to_order(np.asarray(action), battle)

    def _battle_finished_callback(self, battle: AbstractBattle):
        steps = self._traj.pop(battle.battle_tag, [])
        if not self.record or not steps:
            return
        outcome = 1.0 if battle.won else -1.0
        T = len(steps)
        for t, (o, m, a) in enumerate(steps):
            self.data.append((o, m, a, outcome * GAMMA6 ** (T - 1 - t)))
class PassThroughExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=N_OBS)

    def forward(self, obs):
        return obs["observation"]
class PerActionPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs.pop("features_extractor_class", None)
        kwargs.pop("net_arch", None)
        kwargs.setdefault("ortho_init", False)
        super().__init__(*args, features_extractor_class=PassThroughExtractor, **kwargs)

    def _build(self, lr_schedule) -> None:
        H = 128
        self.global_enc = nn.Sequential(
            nn.Linear(N_GLOBAL, 256), nn.ReLU(), nn.Linear(256, H), nn.ReLU()
        )
        self.slot_enc = nn.Sequential(
            nn.Linear(N_ACT + H, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU()
        )
        self.slot_mix = nn.Sequential(nn.Linear(2 * H, H), nn.ReLU())
        self.slot_head = nn.Linear(H, 1)
        self.tera_head = nn.Linear(H, 1)
        self.value_head = nn.Sequential(
            nn.Linear(2 * H, H), nn.ReLU(), nn.Linear(H, 1)
        )
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _logits_values(self, obs):
        x = obs["observation"].float()
        mask = obs["action_mask"].float().clone()
        B = x.shape[0]
        g = x[:, :N_GLOBAL]
        a = x[:, N_GLOBAL:].reshape(B, N_SLOTS, N_ACT)
        ge = self.global_enc(g)
        ae = self.slot_enc(
            torch.cat([a, ge.unsqueeze(1).expand(-1, N_SLOTS, -1)], dim=-1)
        )
        avail = a[:, :, 0:1]
        ctx = (ae * avail).sum(1) / avail.sum(1).clamp(min=1.0)
        ae = self.slot_mix(
            torch.cat([ae, ctx.unsqueeze(1).expand(-1, N_SLOTS, -1)], dim=-1)
        )
        slot_logit = self.slot_head(ae).squeeze(-1)
        tera_logit = slot_logit[:, 6:10] + self.tera_head(ae[:, 6:10]).squeeze(-1)
        logits = torch.cat(
            [slot_logit, torch.zeros(B, 12, device=x.device), tera_logit], dim=1
        )
        value = self.value_head(torch.cat([ge, ctx], dim=-1))
        mask[:, 10:22] = 0
        empty = mask.sum(dim=1, keepdim=True) == 0
        fallback = torch.zeros_like(mask)
        fallback[:, :10] = 1
        mask = torch.where(empty, fallback, mask)
        return logits.masked_fill(mask < 0.5, float("-inf")), value

    def forward(self, obs, deterministic: bool = False):
        logits, values = self._logits_values(obs)
        dist = self.action_dist.proba_distribution(action_logits=logits)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, values, dist.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        logits, values = self._logits_values(obs)
        dist = self.action_dist.proba_distribution(action_logits=logits)
        return values, dist.log_prob(actions), dist.entropy()

    def get_distribution(self, obs):
        logits, _ = self._logits_values(obs)
        return self.action_dist.proba_distribution(action_logits=logits)

    def predict_values(self, obs):
        return self._logits_values(obs)[1]

    def _predict(self, observation, deterministic: bool = False):
        return self.get_distribution(observation).get_actions(
            deterministic=deterministic
        )
def make_policy() -> PerActionPolicy:
    obs_space = DictSpace(
        {
            "observation": Box(-10, 10, shape=(N_OBS,), dtype=np.float32),
            "action_mask": Box(0, 1, shape=(N_ACTIONS,), dtype=np.float32),
        }
    )
    return PerActionPolicy(obs_space, Discrete(N_ACTIONS), lr_schedule=lambda _: 1e-4)
def save_policy(policy: PerActionPolicy, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), path)
def load_policy6(path: str | Path = MODEL_PATH6) -> PerActionPolicy:
    policy = make_policy()
    policy.load_state_dict(torch.load(path, map_location="cpu"))
    policy.set_training_mode(False)
    return policy
class PolicyPlayer6(Player):
    def __init__(
        self, policy: PerActionPolicy, *args, deterministic: bool = True, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.policy, self.deterministic = policy, deterministic

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        if battle.wait:
            return DefaultBattleOrder()
        check_alignment(battle)
        obs, mask = build_observation(battle), get_action_mask6(battle)
        with torch.no_grad():
            d = {
                "observation": torch.as_tensor(obs).unsqueeze(0),
                "action_mask": torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0),
            }
            action, _, _ = self.policy.forward(d, deterministic=self.deterministic)
        action = action.cpu().numpy()[0]
        return SinglesEnv.action_to_order(action, battle)
class SelfPlayEnv6(SinglesEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.observation_spaces = {
            agent: Box(-10, 10, shape=(N_OBS,), dtype=np.float32)
            for agent in self.possible_agents
        }
        self._last_matchup_potential: dict[AbstractBattle, float] = {}

    @staticmethod
    def get_action_mask(battle):
        return get_action_mask6(battle)

    def calc_reward(self, battle) -> float:
        reward = self.reward_computing_helper(
            battle,
            fainted_value=0.06,
            hp_value=0.03,
            status_value=0.005,
            victory_value=1.0,
        )
        potential = (
            0.0 if battle.finished else _matchup_potential(battle)
        )
        shaping_reward = 0.0
        if battle in self._last_matchup_potential:
            previous_potential = self._last_matchup_potential[battle]
            shaping_reward = GAMMA6 * potential - previous_potential

        if battle.finished:
            self._last_matchup_potential.pop(battle, None)
        else:
            self._last_matchup_potential[battle] = potential

        return reward + shaping_reward

    def embed_battle(self, battle: AbstractBattle):
        return build_observation(battle)
def _old_agent_paths() -> list[Path]:
    return [p for p in (MODEL_PATH3, MODEL_PATH4, MODEL_PATH5) if p.exists()]
def _make_env6(spec: tuple[str, Any]):
    def create():
        env = SelfPlayEnv6(battle_format=BATTLE_FORMAT, log_level=40, open_timeout=None)
        kw = dict(
            battle_format=BATTLE_FORMAT, start_listening=False, max_concurrent_battles=1
        )
        kind, arg = spec
        if kind == "baseline":
            opp = BaselinePlayer6(epsilon=0.05, **kw)
        elif kind == "heuristics":
            opp = SimpleHeuristicsPlayer(**kw)
        elif kind == "max_power":
            opp = MaxBasePowerPlayer(**kw)
        elif kind == "random":
            opp = RandomPlayer(**kw)
        elif kind == "old":
            opp = load_agent(arg, start_listening=False, max_concurrent_battles=1)
        elif kind == "snap":
            opp = PolicyPlayer6(load_policy6(arg), deterministic=False, **kw)
        else:
            raise ValueError(kind)
        return Monitor(SingleAgentWrapper(env, opp))

    return create
def _league(snaps: list[Path], n_envs: int) -> list[tuple[str, Any]]:
    fixed = (
        [("baseline", None)] * 3
        + [("heuristics", None)] * 2
        + [("max_power", None), ("random", None)]
        + [("old", p) for p in _old_agent_paths()[-2:]]
    )[: max(0, n_envs - 4)]
    n_snap = n_envs - len(fixed)
    return fixed + [
        ("snap", snaps[-1] if i % 2 == 0 else random.choice(snaps))
        for i in range(n_snap)
    ]
def collect_expert_data(
    n_battles: int = 400, epsilon: float = 0.08
) -> dict[str, np.ndarray]:
    kw = dict(battle_format=BATTLE_FORMAT, max_concurrent_battles=10)
    per = max(1, n_battles // 4)
    pairs, experts = [], []
    for make_opp in (SimpleHeuristicsPlayer, MaxBasePowerPlayer, RandomPlayer, None):
        ex = BaselinePlayer6(epsilon=epsilon, record=True, **kw)
        experts.append(ex)
        if make_opp is None:
            opp = BaselinePlayer6(epsilon=epsilon, record=True, **kw)
            experts.append(opp)
        else:
            opp = make_opp(**kw)
        pairs.append((ex, opp, make_opp.__name__ if make_opp else "baseline-mirror"))

    async def run():
        for ex, opp, _ in pairs:
            await ex.battle_against(opp, n_battles=per)

    asyncio.run(run())
    rows = [r for ex in experts for r in ex.data]
    return {
        "obs": np.stack([r[0] for r in rows]).astype(np.float32),
        "mask": np.stack([r[1] for r in rows]).astype(np.float32),
        "act": np.array([r[2] for r in rows], dtype=np.int64),
        "ret": np.array([r[3] for r in rows], dtype=np.float32),
    }
def pretrain_policy(
    policy: PerActionPolicy,
    data: dict,
    epochs: int = 15,
    batch: int = 512,
    lr: float = 1e-3,
) -> None:
    obs = torch.as_tensor(data["obs"])
    mask = torch.as_tensor(data["mask"])
    act = torch.as_tensor(data["act"])
    ret = torch.as_tensor(data["ret"]).unsqueeze(1)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    policy.set_training_mode(True)
    n = len(act)
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot_pi = tot_v = acc = 0.0
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            logits, v = policy._logits_values(
                {"observation": obs[idx], "action_mask": mask[idx]}
            )
            logp = torch.log_softmax(logits, dim=-1)
            loss_pi = -logp.gather(1, act[idx].unsqueeze(1)).mean()
            loss_v = F.mse_loss(v, ret[idx])
            opt.zero_grad()
            (loss_pi + 0.5 * loss_v).backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            tot_pi += loss_pi.item() * len(idx)
            tot_v += loss_v.item() * len(idx)
            acc += (logits.argmax(-1) == act[idx]).float().sum().item()
    policy.set_training_mode(False)
def evaluate(agent: Player, n_battles: int = 60) -> dict[str, float]:
    kw = dict(battle_format=BATTLE_FORMAT, max_concurrent_battles=10)
    opps = {
        "heuristics": SimpleHeuristicsPlayer(**kw),
        "max_power": MaxBasePowerPlayer(**kw),
        "baseline": BaselinePlayer6(**kw),
    }

    async def run():
        res = {}
        for name, opp in opps.items():
            w0 = agent.n_won_battles
            await agent.battle_against(opp, n_battles=n_battles)
            res[name] = (agent.n_won_battles - w0) / n_battles
        return res

    return asyncio.run(run())
def train6(
    model_path: str | Path = MODEL_PATH6,
    n_phases: int = 8,
    steps_per_phase: int = 42_144,
    n_envs: int = 12,
    bc_battles: int = 400,
    eval_battles: int = 60,
):
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    pkw = dict(battle_format=BATTLE_FORMAT, max_concurrent_battles=10)

    policy = make_policy()
    pretrain_policy(policy, collect_expert_data(bc_battles))
    snap0 = SNAP_DIR / "snap_00.pt"
    save_policy(policy, snap0)
    evaluate(PolicyPlayer6(policy, **pkw), eval_battles)
    snaps, ppo, best = [snap0], None, -1.0
    for phase in range(1, n_phases + 1):
        print(f"Entraînements terminés : {phase - 1}/{n_phases}", flush=True)
        vec_env = SubprocVecEnv([_make_env6(s) for s in _league(snaps, n_envs)])
        if ppo is None:
            ppo = PPO(
                PerActionPolicy,
                vec_env,
                learning_rate=1e-4,
                n_steps=512,
                batch_size=512,
                n_epochs=4,
                gamma=GAMMA6,
                gae_lambda=0.95,
                clip_range=0.15,
                ent_coef=0.01,
                vf_coef=0.5,
                target_kl=0.03,
                device="cpu",
            )
            ppo.policy.load_state_dict(policy.state_dict())
        else:
            ppo.set_env(vec_env)
        ppo.learn(steps_per_phase, reset_num_timesteps=False)
        vec_env.close()

        snap = SNAP_DIR / f"snap_{phase:02d}.pt"
        save_policy(ppo.policy, snap)
        snaps.append(snap)

        ppo.policy.set_training_mode(False)
        res = evaluate(PolicyPlayer6(ppo.policy, **pkw), eval_battles)
        score = float(np.mean(list(res.values())))
        if score > best:
            best = score
            save_policy(ppo.policy, model_path)

    final = load_policy6(model_path)
    evaluate(PolicyPlayer6(final, **pkw), eval_battles * 3)
    return final

if __name__ == "__main__":
    train6()
