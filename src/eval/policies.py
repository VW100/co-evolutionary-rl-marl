"""
Load policies from disk for evaluation.

Each training run saves `policy_<team>.pt` (a state_dict) and optionally
`archive_<team>.pt` (a list of state_dicts). This module gives a uniform way
to load any of those into the right network class for a given env.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from src.algos.common.networks import (
    ContinuousActor,
    ContinuousActorCritic,
    DeterministicActor,
    DiscreteActor,
    DiscreteActorCritic,
)
from src.envs.mpe import TeamSpec


def make_policy_net(spec: TeamSpec, kind: str = "ppo", hidden: int = 64) -> nn.Module:
    """`kind` is one of:
       - 'ppo'             : DiscreteActorCritic / ContinuousActorCritic (PPO/IPPO checkpoints)
       - 'mappo'           : DiscreteActor / ContinuousActor (centralised-critic checkpoints — actor only)
       - 'maddpg'          : DeterministicActor (MADDPG checkpoints — actor only)
    """
    if kind == "ppo":
        if spec.is_discrete:
            return DiscreteActorCritic(spec.obs_dim, spec.act_dim, hidden=hidden)
        return ContinuousActorCritic(spec.obs_dim, spec.act_dim, hidden=hidden)
    if kind == "mappo":
        if spec.is_discrete:
            return DiscreteActor(spec.obs_dim, spec.act_dim, hidden=hidden)
        return ContinuousActor(spec.obs_dim, spec.act_dim, hidden=hidden)
    if kind == "maddpg":
        return DeterministicActor(spec.obs_dim, spec.act_dim, hidden=hidden)
    raise ValueError(f"unknown policy kind '{kind}'")


def _detect_kind(state: dict) -> str:
    """Sniff the checkpoint format. PPO/IPPO save the whole AC net; MAPPO/MADDPG save {'actor': ..., 'critic': ...}."""
    if isinstance(state, dict) and "actor" in state and "critic" in state:
        # could be MAPPO or MADDPG; both store the actor under 'actor'.
        # MADDPG stores a sigmoid-output Sequential called `net`; MAPPO stores `actor.0..` etc.
        actor = state["actor"]
        if any(k.startswith("net.") for k in actor):
            return "maddpg"
        return "mappo"
    return "ppo"


def load_policy(path: str | Path, spec: TeamSpec, kind: str | None = None, hidden: int = 64) -> nn.Module:
    state = torch.load(path, map_location="cpu", weights_only=True)
    detected = _detect_kind(state)
    if kind is None:
        kind = detected
    net = make_policy_net(spec, kind=kind, hidden=hidden)
    if kind in ("mappo", "maddpg"):
        net.load_state_dict(state["actor"])
    else:
        net.load_state_dict(state)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False
    return net


def _detect_archive_kind(snap: dict) -> str:
    """Sniff one archive snapshot's keys: IPPO stores whole actor-critic,
    MAPPO stores just the actor, MADDPG's DeterministicActor uses a `net.*` prefix."""
    keys = list(snap.keys())
    has_critic = any(k.startswith("critic.") for k in keys)
    has_actor_prefix = any(k.startswith("actor.") for k in keys)
    has_net_prefix = any(k.startswith("net.") for k in keys)
    if has_critic:
        return "ppo"           # DiscreteActorCritic / ContinuousActorCritic
    if has_actor_prefix:
        return "mappo"         # standalone DiscreteActor / ContinuousActor
    if has_net_prefix:
        return "maddpg"        # DeterministicActor
    return "ppo"


def load_archive(path: str | Path, spec: TeamSpec,
                 kind: str | None = None, hidden: int = 64) -> list[nn.Module]:
    """Load every snapshot in an archive_<team>.pt file as a list of frozen nets.

    If `kind` is None, auto-detect from the first snapshot's keys.
    """
    blob = torch.load(path, map_location="cpu", weights_only=True)
    snaps = blob["snapshots"]
    if not snaps:
        return []
    detected = kind or _detect_archive_kind(snaps[0])
    nets = []
    for sd in snaps:
        net = make_policy_net(spec, kind=detected, hidden=hidden)
        net.load_state_dict(sd)
        net.eval()
        for p in net.parameters():
            p.requires_grad = False
        nets.append(net)
    return nets
