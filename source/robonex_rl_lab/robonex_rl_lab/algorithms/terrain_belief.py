from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

import rsl_rl.runners.on_policy_runner as _on_policy_runner
from rsl_rl.modules import ActorCritic
from rsl_rl.networks import EmpiricalNormalization

from .smooth_ppo import SmoothPPO, resolve_obs_term_slice

__all__ = [
    "BELIEF_GROUP",
    "PartialNormalization",
    "TerrainBeliefActorCritic",
    "TerrainBeliefEstimator",
    "TerrainBeliefPPO",
    "belief_losses",
]

BELIEF_GROUP = "terrain_belief"
VELOCITY_SIZE = 3
CONFIDENCE_SIZE = 1
LOG_VAR_RANGE = (-8.0, 4.0)


def _mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for index in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[index], sizes[index + 1]))
        if index < len(sizes) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class PartialNormalization(EmpiricalNormalization):
    def __init__(self, num_obs: int, fixed_mean: torch.Tensor, fixed_scale: torch.Tensor, eps: float = 1e-2) -> None:
        super().__init__(num_obs + fixed_mean.numel(), eps=eps)
        self.num_obs = num_obs
        if fixed_scale.min().item() <= eps:
            raise ValueError(f"fixed scales must exceed eps {eps}")
        self._mean[:, num_obs:] = fixed_mean
        self._std[:, num_obs:] = fixed_scale - eps
        self._var[:, num_obs:] = (fixed_scale - eps).square()

    def normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self._mean[:, : self.num_obs]) / (self._std[:, : self.num_obs] + self.eps)

    @torch.jit.unused
    def update(self, x: torch.Tensor) -> None:
        if x.shape[-1] != self.num_obs:
            raise RuntimeError(f"normalizer update got {x.shape[-1]} values, expected {self.num_obs}")
        if not self.training:
            return
        n = self.num_obs
        self.count += x.shape[0]
        rate = x.shape[0] / self.count
        mean, var = self._mean[:, :n].clone(), self._var[:, :n].clone()
        delta = x.mean(dim=0, keepdim=True) - mean
        new_mean = mean + rate * delta
        new_var = var + rate * (x.var(dim=0, unbiased=False, keepdim=True) - var
                                + delta * (x.mean(dim=0, keepdim=True) - new_mean))
        self._mean[:, :n] = new_mean
        self._var[:, :n] = new_var
        self._std[:, :n] = new_var.sqrt()


class TerrainBeliefEstimator(nn.Module):
    def __init__(self, num_obs: int, num_rays: int, encoder_dims: list[int], feature_dim: int, gru_dims: list[int],
                 decoder_dim: int, refine_limit: float, map_scale: float, map_center: float,
                 confidence_sigma: float) -> None:
        super().__init__()
        if len(gru_dims) != 2:
            raise ValueError("gru_dims needs two sizes")
        self.num_rays = num_rays
        self.gru_dims = tuple(int(d) for d in gru_dims)
        self.refine_limit = float(refine_limit)
        self.map_scale = float(map_scale)
        self.map_center = float(map_center)
        self.confidence_sigma = float(confidence_sigma)
        self.encoder = _mlp([num_obs, *encoder_dims, feature_dim])
        self.map_head = nn.Linear(feature_dim, num_rays)
        self.velocity_head = nn.Linear(feature_dim, VELOCITY_SIZE)
        self.gru_1 = nn.GRUCell(feature_dim + VELOCITY_SIZE, self.gru_dims[0])
        self.gru_2 = nn.GRUCell(self.gru_dims[0], self.gru_dims[1])
        memory = sum(self.gru_dims)
        self.decoder = _mlp([memory + feature_dim, decoder_dim, num_rays])
        self.log_var_head = nn.Linear(memory, 1)

    @property
    def hidden_size(self) -> int:
        return sum(self.gru_dims)

    @property
    def output_size(self) -> int:
        return self.num_rays + VELOCITY_SIZE + CONFIDENCE_SIZE

    def encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feature = F.elu(self.encoder(obs))
        instant = self.map_center + self.map_scale * self.map_head(feature)
        return feature, instant, self.velocity_head(feature)

    def remember(self, feature: torch.Tensor, velocity: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        h1, h2 = hidden.split(self.gru_dims, dim=-1)
        h1 = self.gru_1(torch.cat((feature, velocity.detach()), dim=-1), h1)
        h2 = self.gru_2(h1, h2)
        return torch.cat((h1, h2), dim=-1)

    def decode(self, feature: torch.Tensor, instant: torch.Tensor,
               hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        refine = self.refine_limit * torch.tanh(self.decoder(torch.cat((hidden, feature), dim=-1)))
        log_var = self.log_var_head(hidden).clamp(*LOG_VAR_RANGE)
        return instant.detach() + refine, log_var

    def confidence(self, log_var: torch.Tensor) -> torch.Tensor:
        return torch.exp(-self.map_scale * torch.exp(0.5 * log_var) / self.confidence_sigma)

    def step(self, obs: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feature, instant, velocity = self.encode(obs)
        hidden = self.remember(feature, velocity, hidden)
        belief, log_var = self.decode(feature, instant, hidden)
        return torch.cat((belief, velocity, self.confidence(log_var)), dim=-1), hidden

    def unroll(self, obs: torch.Tensor, hidden: torch.Tensor, dones: torch.Tensor) -> dict[str, torch.Tensor]:
        feature, instant, velocity = self.encode(obs)
        states = []
        for t in range(obs.shape[0]):
            if t > 0:
                hidden = hidden * (1.0 - dones[t - 1])
            hidden = self.remember(feature[t], velocity[t], hidden)
            states.append(hidden)
        belief, log_var = self.decode(feature, instant, torch.stack(states))
        return {"instant": instant, "velocity": velocity, "belief": belief, "log_var": log_var}


def _smooth_l1(error: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(error, torch.zeros_like(error))


def belief_losses(out: dict[str, torch.Tensor], target_map: torch.Tensor, target_velocity: torch.Tensor,
                  grid_shape: tuple[int, int], map_scale: float) -> dict[str, torch.Tensor]:
    error = (out["belief"] - target_map) / map_scale
    grid = error.unflatten(-1, grid_shape)
    grad = _smooth_l1(grid.diff(dim=-1)) + _smooth_l1(grid.diff(dim=-2))
    curv = _smooth_l1(grid.diff(n=2, dim=-1)) + _smooth_l1(grid.diff(n=2, dim=-2))
    square = error.detach().square().mean(dim=-1, keepdim=True)
    return {
        "map": _smooth_l1(error),
        "grad": grad,
        "curv": curv,
        "instant": _smooth_l1((out["instant"] - target_map) / map_scale),
        "velocity": F.mse_loss(out["velocity"], target_velocity),
        "uncertainty": 0.5 * (square * torch.exp(-out["log_var"]) + out["log_var"]).mean(),
    }


class TerrainBeliefActorCritic(ActorCritic):
    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        belief_map_group: str = "critic_terrain",
        belief_encoder_dims: list[int] = [256],
        belief_feature_dim: int = 128,
        belief_gru_dims: list[int] = [64, 32],
        belief_decoder_dim: int = 128,
        belief_refine_limit: float = 0.25,
        belief_map_scale: float = 0.1,
        belief_map_center: float = 0.0,
        belief_velocity_scale: float = 0.5,
        belief_confidence_sigma: float = 0.05,
        **kwargs,
    ) -> None:
        if not kwargs.get("actor_obs_normalization"):
            raise ValueError("TerrainBeliefActorCritic needs actor_obs_normalization")
        if BELIEF_GROUP in obs.keys():
            raise ValueError(f"the environment already has an observation group {BELIEF_GROUP!r}")
        if belief_map_group in obs_groups["policy"]:
            raise ValueError(f"the actor must not read the privileged group {belief_map_group!r}")
        num_obs = sum(obs[group].shape[-1] for group in obs_groups["policy"])
        num_rays = obs[belief_map_group].shape[-1]
        groups = {name: list(value) for name, value in obs_groups.items()}
        groups["policy"].append(BELIEF_GROUP)
        width = num_rays + VELOCITY_SIZE + CONFIDENCE_SIZE
        sample = obs.copy()
        sample[BELIEF_GROUP] = torch.zeros(obs.batch_size[0], width, device=obs[belief_map_group].device)
        super().__init__(sample, groups, num_actions, **kwargs)
        self.env_policy_groups = list(obs_groups["policy"])
        self.estimator = TerrainBeliefEstimator(
            num_obs, num_rays, list(belief_encoder_dims), belief_feature_dim, list(belief_gru_dims),
            belief_decoder_dim, belief_refine_limit, belief_map_scale, belief_map_center, belief_confidence_sigma)
        center = torch.cat((torch.full((num_rays,), float(belief_map_center)), torch.zeros(VELOCITY_SIZE),
                            torch.full((CONFIDENCE_SIZE,), 0.5)))
        scale = torch.cat((torch.full((num_rays,), float(belief_map_scale)),
                           torch.full((VELOCITY_SIZE,), float(belief_velocity_scale)),
                           torch.full((CONFIDENCE_SIZE,), 0.5)))
        self.actor_obs_normalizer = PartialNormalization(num_obs, center, scale)
        self.hidden = None
        print(f"Terrain belief estimator: {self.estimator}")

    def env_actor_obs(self, obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs[group] for group in self.env_policy_groups], dim=-1)

    def current_hidden(self, obs: TensorDict) -> torch.Tensor:
        count = obs.batch_size[0]
        if self.hidden is None:
            weight = self.estimator.map_head.weight
            return torch.zeros(count, self.estimator.hidden_size, device=weight.device, dtype=weight.dtype)
        if self.hidden.shape[0] != count:
            raise RuntimeError(f"terrain memory holds {self.hidden.shape[0]} robots, got {count}; reset the policy")
        return self.hidden

    @torch.no_grad()
    def with_belief(self, obs: TensorDict) -> TensorDict:
        if BELIEF_GROUP in obs.keys():
            raise RuntimeError("observations already carry a terrain belief")
        normalized = self.actor_obs_normalizer.normalize_obs(self.env_actor_obs(obs))
        belief, self.hidden = self.estimator.step(normalized, self.current_hidden(obs))
        out = obs.copy()
        out[BELIEF_GROUP] = belief
        return out

    def reset(self, dones: torch.Tensor | None = None) -> None:
        if dones is None:
            self.hidden = None
        elif self.hidden is not None:
            self.hidden = self.hidden * (1.0 - dones.to(self.hidden).view(-1, 1))

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        if BELIEF_GROUP not in obs.keys():
            obs = self.with_belief(obs)
        return super().act_inference(obs)

    def update_normalization(self, obs: TensorDict) -> None:
        self.actor_obs_normalizer.update(self.env_actor_obs(obs))
        if self.critic_obs_normalization:
            self.critic_obs_normalizer.update(self.get_critic_obs(obs))


class TerrainBeliefPPO(SmoothPPO):
    def __init__(
        self,
        policy,
        belief_learning_rate: float = 1.0e-3,
        belief_epochs: int = 2,
        belief_mini_batches: int = 4,
        belief_max_grad_norm: float = 1.0,
        belief_grid_shape: tuple[int, int] = (11, 17),
        belief_map_group: str = "critic_terrain",
        belief_velocity_group: str = "critic",
        belief_velocity_term: str = "base_lin_vel",
        belief_loss_weights: dict[str, float] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(policy, **kwargs)
        if self.is_multi_gpu:
            raise ValueError("TerrainBeliefPPO supports one GPU per run")
        env = self.symmetry.get("_env") if self.symmetry else None
        if env is None:
            raise ValueError("TerrainBeliefPPO needs the environment (symmetry_cfg) to find the true velocity")
        self.belief_grid_shape = tuple(int(v) for v in belief_grid_shape)
        rays = self.policy.estimator.num_rays
        if self.belief_grid_shape[0] * self.belief_grid_shape[1] != rays:
            raise ValueError(f"grid {self.belief_grid_shape} does not hold {rays} rays")
        lo, hi, history, _ = resolve_obs_term_slice(
            env.unwrapped.observation_manager, [belief_velocity_group], belief_velocity_term)
        if (hi - lo) != history * VELOCITY_SIZE:
            raise RuntimeError(f"term {belief_velocity_term!r} has {(hi - lo) // history} values per frame, expected 3")
        self.belief_velocity_slice = (hi - VELOCITY_SIZE, hi)
        self.belief_velocity_group = belief_velocity_group
        self.belief_map_group = belief_map_group
        self.belief_epochs = int(belief_epochs)
        self.belief_mini_batches = int(belief_mini_batches)
        self.belief_max_grad_norm = float(belief_max_grad_norm)
        self.belief_loss_weights = dict(belief_loss_weights or {
            "map": 1.0, "grad": 2.0, "curv": 1.0, "instant": 0.3, "velocity": 1.0, "uncertainty": 0.03})
        estimator = {id(p) for p in self.policy.estimator.parameters()}
        self.optimizer = torch.optim.Adam(
            [p for p in self.policy.parameters() if id(p) not in estimator], lr=self.learning_rate)
        self.belief_optimizer = torch.optim.Adam(self.policy.estimator.parameters(), lr=float(belief_learning_rate))
        self.rollout_hidden = None

    def _actor_manager_groups(self) -> list[str]:
        return list(self.policy.env_policy_groups)

    def _actor_extra_features(self) -> int:
        return self.policy.estimator.output_size

    def init_storage(self, training_type, num_envs, num_transitions_per_env, obs, actions_shape) -> None:
        sample = obs.copy()
        sample[BELIEF_GROUP] = torch.zeros(num_envs, self.policy.estimator.output_size, device=self.device)
        super().init_storage(training_type, num_envs, num_transitions_per_env, sample, actions_shape)
        self.rollout_hidden = torch.zeros(num_envs, self.policy.estimator.hidden_size, device=self.device)

    def act(self, obs: TensorDict) -> torch.Tensor:
        if self.storage.step == 0:
            self.rollout_hidden.copy_(self.policy.current_hidden(obs))
        return super().act(self.policy.with_belief(obs))

    def update_belief(self) -> dict[str, float]:
        estimator, storage = self.policy.estimator, self.storage
        observations = storage.observations
        with torch.no_grad():
            obs = self.policy.actor_obs_normalizer.normalize_obs(
                torch.cat([observations[group] for group in self.policy.env_policy_groups], dim=-1))
        target_map = observations[self.belief_map_group]
        lo, hi = self.belief_velocity_slice
        target_velocity = observations[self.belief_velocity_group][..., lo:hi]
        dones = storage.dones.to(obs.dtype)
        totals: dict[str, float] = {}
        count = 0
        for _ in range(self.belief_epochs):
            for ids in torch.randperm(storage.num_envs, device=self.device).chunk(self.belief_mini_batches):
                out = estimator.unroll(obs[:, ids], self.rollout_hidden[ids], dones[:, ids])
                losses = belief_losses(out, target_map[:, ids], target_velocity[:, ids], self.belief_grid_shape,
                                       estimator.map_scale)
                loss = sum(self.belief_loss_weights[name] * value for name, value in losses.items())
                self.belief_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(estimator.parameters(), self.belief_max_grad_norm)
                self.belief_optimizer.step()
                for name, value in losses.items():
                    totals[name] = totals.get(name, 0.0) + value.item()
                count += 1
        self.belief_optimizer.zero_grad(set_to_none=True)
        logs = {f"belief_{name}": value / count for name, value in totals.items()}
        logs.update(self._belief_quality(target_map, target_velocity))
        return logs

    @torch.no_grad()
    def _belief_quality(self, target_map: torch.Tensor, target_velocity: torch.Tensor) -> dict[str, float]:
        rays = self.policy.estimator.num_rays
        belief = self.storage.observations[BELIEF_GROUP]
        used_map, used_velocity = belief[..., :rays], belief[..., rays:rays + VELOCITY_SIZE]
        relief = target_map - target_map.mean(dim=-1, keepdim=True)
        relief_error = used_map - used_map.mean(dim=-1, keepdim=True) - relief
        return {
            "belief_map_rmse_m": (used_map - target_map).square().mean().sqrt().item(),
            "belief_relief_r2": (1.0 - relief_error.square().mean() / relief.square().mean().clamp_min(1e-8)).item(),
            "belief_velocity_rmse": (used_velocity - target_velocity).square().mean().sqrt().item(),
            "belief_confidence": belief[..., -1].mean().item(),
        }

    def update(self) -> dict[str, float]:
        logs = self.update_belief()
        logs = {**super().update(), **logs}
        return logs


_on_policy_runner.TerrainBeliefActorCritic = TerrainBeliefActorCritic
_on_policy_runner.TerrainBeliefPPO = TerrainBeliefPPO
