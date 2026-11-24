"""Single canonical CEM (Cross-Entropy Method) planner.

Follows the official LeWM planner (``stable_worldmodel.solver.CEMSolver``):
  - candidates are drawn in STANDARDISED action space, N(mu, sigma) with sigma0 = 1, so the proposal
    scale is the per-dimension action std of the evaluation dataset (mu = its mean);
  - one plan step may bundle ``action_block`` consecutive raw actions (frame skip);
  - the first sample of every iteration is the current mean;
  - 300 samples, 30 elites, 10-30 iterations; executing / replanning is the caller's job.

``predict`` is read as one-step-ahead: its output at position k is the latent after the action
aligned with token k. With a context longer than one token the window GROWS inside the rollout
(1, 2, ..., ``history_size`` tokens), exactly like ``LeWM.rollout``.

[2026-11-24] Candidates used to be N(0, 1) in NATIVE action units, hard-clamped to the bounds. For
expert data (PushT action std 0.21) that searched far outside the data distribution and depressed
every model (direct-dynamics control on PushT: 20% -> 36% once the proposal scale matched the data).
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch


def make_native_action_predict_hook(
    model_action_dim: int,
    action_low,
    action_high,
    device: str | torch.device,
    predict_hook: Callable[[object, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    action_block: int = 1,
):
    """Adapt native CEM controls to the bounded, zero-padded training input.

    CEM controls are native raw actions, bundled ``action_block`` per plan step: (..., action_block * A).
    They are clamped to the native bounds and each raw action of the block is zero-padded to
    ``model_action_dim`` (generalist checkpoints were trained on padded actions), so the model
    receives (..., action_block * model_action_dim).
    """
    low = torch.as_tensor(action_low, dtype=torch.float32, device=device)
    high = torch.as_tensor(action_high, dtype=torch.float32, device=device)
    if low.ndim != 1 or high.shape != low.shape or not torch.all(low < high):
        raise ValueError("Native action bounds must be ordered, matching 1D arrays")
    if action_block < 1:
        raise ValueError("action_block must be a positive integer")
    native_dim = low.numel()
    padding = model_action_dim - native_dim
    if padding < 0:
        raise ValueError("Model action dimension is smaller than the native action dimension")
    low = low.repeat(action_block)
    high = high.repeat(action_block)

    def predict_native_actions(model, ctx_emb, ctx_act):
        if ctx_act.shape[-1] != low.numel():
            raise ValueError("CEM action dimension does not match the native action bounds")
        actions = torch.clamp(ctx_act, min=low, max=high)
        if padding:
            lead = actions.shape[:-1]
            grouped = actions.reshape(*lead, action_block, native_dim) if action_block > 1 else actions
            grouped = torch.nn.functional.pad(grouped, (0, padding))
            actions = grouped.reshape(*lead, action_block * model_action_dim) if action_block > 1 else grouped
        if predict_hook is not None:
            return predict_hook(model, ctx_emb, actions)
        return model.predict(ctx_emb, actions)

    return predict_native_actions


def uniform_action_stats(action_low, action_high) -> tuple[np.ndarray, np.ndarray]:
    """Mean / std of a uniform policy over the action box (random-rollout datasets)."""
    low = np.asarray(action_low, dtype=np.float64)
    high = np.asarray(action_high, dtype=np.float64)
    return (low + high) / 2.0, (high - low) / np.sqrt(12.0)


class CEM:
    """Cross-Entropy Method planner for any model with `predict(ctx_emb, ctx_act)`.

    The model must expose:
        model.predict(ctx_emb: (B, K, D), ctx_act: (B, K, A_block)) -> (B, K, D)
        whose output at position k is the latent one plan step after token k.

    Plan steps bundle ``action_block`` raw actions, so ``horizon`` counts plan steps and the
    executed sequence is ``plan.reshape(horizon * action_block, action_dim)``.
    """

    def __init__(
        self,
        model,
        action_dim: int,
        horizon: int = 5,
        n_samples: int = 300,
        n_elites: int = 30,
        n_iters: int = 10,
        history_size: int = 1,
        sigma_init: float = 1.0,
        device: str | torch.device = "cuda",
        predict_hook: Callable[[object, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        *,
        action_mean=None,
        action_std=None,
        action_low=None,
        action_high=None,
        action_block: int = 1,
    ):
        if action_mean is None and action_std is None:
            if action_low is None or action_high is None:
                raise ValueError("CEM needs the dataset action mean/std, or action bounds for a uniform proposal")
            action_mean, action_std = uniform_action_stats(action_low, action_high)
        mean = np.asarray(action_mean, dtype=np.float64).reshape(-1)
        std = np.asarray(action_std, dtype=np.float64).reshape(-1)
        if mean.shape != (action_dim,) or std.shape != (action_dim,):
            raise ValueError(f"Action statistics must have shape ({action_dim},), got {mean.shape}")
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
            raise ValueError("Action statistics must be finite with a positive std")
        self.model = model
        self.action_dim = int(action_dim)
        self.action_block = int(action_block)
        self.horizon = int(horizon)
        self.n_samples = n_samples
        self.n_elites = n_elites
        self.n_iters = n_iters
        self.history_size = int(history_size)      # model context length in tokens
        self.sigma_init = sigma_init
        self.device = device
        self.predict_hook = predict_hook or (lambda m, emb, act: m.predict(emb, act))
        tile = np.tile(mean, self.action_block), np.tile(std, self.action_block)
        self.mean = torch.as_tensor(tile[0], dtype=torch.float32, device=device)
        self.std = torch.as_tensor(tile[1], dtype=torch.float32, device=device)
        if (action_low is None) != (action_high is None):
            raise ValueError("Provide both action bounds or neither")
        if action_low is not None:
            self.low = torch.as_tensor(np.tile(np.asarray(action_low, np.float64).reshape(-1), self.action_block),
                                       dtype=torch.float32, device=device)
            self.high = torch.as_tensor(np.tile(np.asarray(action_high, np.float64).reshape(-1), self.action_block),
                                        dtype=torch.float32, device=device)
            if self.low.shape != self.mean.shape or torch.any(self.low >= self.high):
                raise ValueError("Action bounds must be ordered 1D arrays matching the action dimension")
        else:
            self.low = self.high = None

    @property
    def step_dim(self) -> int:
        """Decision variables per plan step (raw actions bundled in one step)."""
        return self.action_dim * self.action_block

    def _native(self, standardised: torch.Tensor) -> torch.Tensor:
        native = self.mean + self.std * standardised
        return torch.clamp(native, self.low, self.high) if self.low is not None else native

    @torch.no_grad()
    def _rollout_cost(self, z_init: torch.Tensor, z_goal: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Roll out (N, H, step_dim) plans through model.predict and compute the terminal cost.

        z_init:  (D,) current observed latent, or (n, D) observed history of which only the CURRENT
                 token is used (earlier tokens have no aligned candidate action);
        z_goal:  (D,) goal latent;
        returns: (N,) squared L2 distance between the planned and goal latents.
        """
        N, H, step_dim = actions.shape
        if step_dim != self.step_dim:
            raise ValueError(f"Plans must have {self.step_dim} controls per step, got {step_dim}")
        if z_init.ndim == 1:
            current = z_init
        elif z_init.ndim == 2:
            current = z_init[-1]
        else:
            raise ValueError("Initial latent must be (D,) or (n, D)")
        seq = [current.expand(N, -1)]
        for t in range(H):
            k = min(self.history_size, t + 1)                 # context grows 1, 2, ..., history_size
            h_in = torch.stack(seq[t + 1 - k:t + 1], dim=1)   # (N, k, D)
            nxt = self.predict_hook(self.model, h_in, actions[:, t + 1 - k:t + 1])[:, -1]
            seq.append(nxt)
        return ((seq[-1] - z_goal.unsqueeze(0)) ** 2).sum(-1)  # (N,)

    @torch.no_grad()
    def plan(self, z_init: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        """Run CEM optimization, return the best native plan (horizon, step_dim)."""
        H, D = self.horizon, self.step_dim
        N, K, T = self.n_samples, self.n_elites, self.n_iters
        mu = torch.zeros(H, D, device=self.device)
        sigma = torch.full((H, D), float(self.sigma_init), device=self.device)
        for _ in range(T):
            standardised = mu.unsqueeze(0) + sigma.unsqueeze(0) * torch.randn(N, H, D, device=self.device)
            standardised[0] = mu                                      # first sample = current mean
            candidates = self._native(standardised)
            costs = self._rollout_cost(z_init, z_goal, candidates)
            elites = standardised[torch.topk(costs, K, largest=False).indices]
            mu = elites.mean(dim=0)
            sigma = elites.std(dim=0).clamp_min(1e-4)
        # Final round: sample once more from the converged distribution, return the best
        standardised = mu.unsqueeze(0) + sigma.unsqueeze(0) * torch.randn(N, H, D, device=self.device)
        candidates = self._native(standardised)
        costs = self._rollout_cost(z_init, z_goal, candidates)
        return candidates[costs.argmin()]

    @torch.no_grad()
    def first_action(self, z_init: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        """MPC mode: return only the first plan step of the optimized plan."""
        return self.plan(z_init, z_goal)[0]
