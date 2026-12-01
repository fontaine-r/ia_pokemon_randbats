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

if __package__:
    from . import train8
else:
    import train8

BATTLE_FORMAT = "gen9randombattle"
N_FEATURES = 12
N_FEATURES3 = 46
MODEL_PATH = Path(__file__).with_name("trained_agent.zip")
MODEL_PATH2 = Path(__file__).with_name("trained_agent2.zip")
MODEL_PATH3 = Path(__file__).with_name("trained_agent3.zip")
MODEL_PATH4 = Path(__file__).with_name("trained_agent4.zip")
MODEL_PATH5 = Path(__file__).with_name("trained_agent5.zip")
MODEL_PATH7 = Path(__file__).with_name("trained_agent7.zip")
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
async def battle_agents(
    first_agent: Player, second_agent: Player
) -> None:
    await first_agent.battle_against(second_agent, n_battles=1)
MODEL_PATH6 = Path(__file__).with_name("trained_agent6.zip")
MODEL_PATH8 = Path(__file__).with_name("trained_agent8.zip")
MODEL_PATH9 = Path(__file__).with_name("trained_agent9.zip")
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
async def play(agent: PolicyPlayer) -> None:
    await agent.accept_challenges("playergryt", 1)
def main() -> None:
    agent6 = PolicyPlayer6(
        load_policy6(MODEL_PATH6),
        battle_format=BATTLE_FORMAT,
        max_concurrent_battles=10,
    )
    agent7 = PolicyPlayer6(
        load_policy6(MODEL_PATH7),
        battle_format=BATTLE_FORMAT,
        max_concurrent_battles=10,
    )
    agent8 = train8.DQNPlayer(
        train8.DQN.load(MODEL_PATH8, device="cpu"),
        battle_format=BATTLE_FORMAT,
        max_concurrent_battles=10,
    )
    agent9 = train8.DQNPlayer(
        train8.DQN.load(MODEL_PATH9, device="cpu"),
        battle_format=BATTLE_FORMAT,
        max_concurrent_battles=10,
    )
    async def run_tournament() -> None:
        for opponent in (agent7, agent8, agent9):
            for _ in range(10):
                await battle_agents(agent6, opponent)
        await play(agent7)
        #await play(agent7)

    asyncio.run(run_tournament())


if __name__ == "__main__":
    main()
