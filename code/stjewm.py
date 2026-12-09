"""ST-JEWM — Pure SNN reconstruction-free world model.

This is the response to the NMI reviewer challenge that the prior hybrid
(LeWM Transformer + SNN side-channel) is not a pure SNN model. This version
**fully replaces** the LeWM Transformer with a stack of MultiCompartment SNN
cells.

Architecture (pixel input):
    pixels -> ViT-Tiny (frozen) -> projector -> z_enc (B, T, 192)
    actions -> ActionMLP (1-layer) -> a_emb (B, T, 192)
    z_enc + a_emb -> MultiCompStack(4 layers) -> h (B, T, 192)
    spike -> GatedSpikeTrace(ctx=[a_emb, h]) -> r_t
    z_final = h + trace_proj(trace) -> next-state latent

Architecture (state input):
    state -> StateProjector (MLP) -> z_enc
    ... same as above ...

Loss:  pred_loss + lambda_sigreg * sigreg_loss + lambda_goal * goal_loss

Trainable params: ~4.6M
"""

from __future__ import annotations

import sys
from enum import Enum

sys.path.insert(0, "/home/lx/LeWM")
sys.path.insert(0, "/home/lx/snn/code")

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from src.encoder import Encoder

from snn_cell import MultiCompartmentCell


class ReadoutMode(str, Enum):
    """Controls what latent state is exposed by `forward()` and `predict()`.

    The membrane-forbidden protocol mandates that planner / predictor modules
    cannot read the full continuous hidden state. We support:
        - HIDDEN_LEAK       (default, legacy): z_final = h + trace_proj(trace)
        - TRACE_ONLY        (NMI requirement): z_final = trace_proj(trace)
        - MEMBRANE_READOUT  : z_final = h_post_cell  # legacy hidden-readout control
        - SPIKE_GATED       : z_final = h * spike.float().detach()
                              # continuous hidden × binary mask (legacy "SPIKE_ONLY"
                              # behavior, now renamed to be unambiguous)
        - RAW_SPIKE         : z_final = raw_spike_proj(spike.float())
                              # raw binary-event predictive state; learns a
                              # Linear(d, d) over the spike train so the latent
                              # depends only on spikes, not on the continuous h
                              # (honors membrane-forbidden protocol)
        - RATE_ONLY         : z_final = causal_moving_average(spike)
        - NO_TRACE          : z_final = h  # ablation: no trace branch

    Back-compat: the string "spike_only" is accepted by `STJEWM.__init__` and
    silently mapped to `SPIKE_GATED`. The legacy `ReadoutMode.SPIKE_ONLY` is
    preserved as a module-level alias equal to `ReadoutMode.SPIKE_GATED` so
    existing checkpoints whose `args["readout_mode"] == "spike_only"` still
    construct cleanly.
    """
    TRACE_ONLY = "trace_only"
    HIDDEN_LEAK = "hidden_leak"
    MEMBRANE_READOUT = "membrane_readout"
    SPIKE_GATED = "spike_gated"
    RAW_SPIKE = "raw_spike"
    RATE_ONLY = "rate_only"
    NO_TRACE = "no_trace"
    FUSION = "fusion"


# Back-compat alias: legacy module-level `SPIKE_ONLY` symbol now points at the
# same enum member as `ReadoutMode.SPIKE_GATED`, so any caller that did
# `from code.stjewm import SPIKE_ONLY` still gets a valid enum member. The
# value of that member is "spike_gated". For string-form back-compat
# (`args["readout_mode"] == "spike_only"`), `STJEWM.__init__` performs an
# explicit remap to "spike_gated" before constructing the enum.
SPIKE_ONLY = ReadoutMode.SPIKE_GATED

# ============== B1: Gated Spike Trace (reused from v3) ==============
class GatedSpikeTrace(nn.Module):
    """Content-aware exponential trace: r_t = alpha_t * r_{t-1} + (1 - alpha_t) * s_t.

    alpha_t = sigma(W_gate . [r_{t-1}, s_t, c_t]) where c_t is the conditioning
    context (action + z_pred). Allows the trace to 'forget fast' when not
    relevant and 'remember long' when context demands it.
    """

    def __init__(self, d_hidden: int, d_context: int, init_alpha: float = 0.9):
        super().__init__()
        # gate input: r_{t-1} (D) + s_t (D) + c_t (d_context)
        self.gate = nn.Linear(2 * d_hidden + d_context, d_hidden, bias=True)
        # init bias so initial alpha ~= init_alpha
        with torch.no_grad():
            bias = torch.full(
                (d_hidden,),
                float(torch.log(torch.tensor(init_alpha / (1 - init_alpha))).item()),
            )
            self.gate.bias.copy_(bias)
            self.gate.weight.zero_()
        self.d_hidden = d_hidden
        self.init_alpha = float(init_alpha)

    def scale_half_life(self, factor: float) -> None:
        """Scale the initial trace half-life by `factor` (gate bias shift; call before training)."""
        alpha = torch.sigmoid(self.gate.bias).detach()
        h = torch.log(torch.tensor(2.0)) / (1.0 - alpha).clamp_min(1e-6)
        alpha2 = 1.0 - torch.exp(-math.log(2.0) / (h * factor))
        with torch.no_grad():
            self.gate.bias.add_(torch.log(alpha2 / (1 - alpha2)) - torch.log(alpha / (1 - alpha)))
        self.init_alpha = float(alpha2.mean())

    def forward(self, spike: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Compute gated trace.

        Args:
            spike: (B, T, D) binary spikes from cell
            context: (B, T, d_context) conditioning (action + z_pred)

        Returns:
            trace: (B, T, D) gated spike trace
        """
        B, T, D = spike.shape
        r = torch.zeros(B, D, device=spike.device, dtype=spike.dtype)
        traces = []
        for t in range(T):
            s = spike[:, t]
            gate_in = torch.cat([r, s, context[:, t]], dim=-1)
            alpha = torch.sigmoid(self.gate(gate_in))  # (B, D)
            r = alpha * r + (1.0 - alpha) * s
            traces.append(r)
        return torch.stack(traces, dim=1)


# ============== A2: MultiCompStack ==============
class MultiCompStack(nn.Module):
    """Stack of N MultiCompartment SNN cells with LayerNorm + residual.

    Each layer:
        s_l  = MultiCompCell(h_{l-1})     # dendritic spike
        r_l  = post_mlp_l(s_l)            # learnable per-cell readout
        h_l  = h_{l-1} + LayerNorm(r_l)   # residual + LN

    The MultiComp cell is a 3-dendrite + 1-soma spiking compartment with rich
    dendritic computation. The per-cell post-MLP gives the stack learnable
    capacity to mix channels (the SNN cell itself is recurrent over time but
    does not mix channels on its own).
    """

    def __init__(
        self,
        d_hid: int = 192,
        n_layers: int = 4,
        n_d: int = 3,
        trace_beta: float = 0.9,
        mlp_hidden: int | None = None,
    ):
        super().__init__()
        self.d_hid = d_hid
        self.d_hid = d_hid
        self.n_layers = n_layers
        # 12x expansion -> per cell ~885K params, stack ~3.5M, total ~5M
        if mlp_hidden is None:
            mlp_hidden = 12 * d_hid
        self.cells = nn.ModuleList(
            [
                MultiCompartmentCell(
                    d_in=d_hid, d_hid=d_hid, N_d=n_d, trace_beta=trace_beta
                )
                for _ in range(n_layers)
            ]
        )
        self.post_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_hid, mlp_hidden),
                    nn.GELU(),
                    nn.Linear(mlp_hidden, d_hid),
                )
                for _ in range(n_layers)
            ]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(d_hid, eps=1e-6) for _ in range(n_layers)]
        )

    def forward(self, x: torch.Tensor) -> dict:
        """Forward through the stack.

        Args:
            x: (B, T, D) input embeddings (e.g. z_enc + a_emb)

        Returns:
            dict with:
                h: (B, T, D) final hidden state after the stack
                spike: (B, T, D) spikes from the LAST layer
                spike_layers: list of (B, T, D) spikes from each layer
                trace: (B, T, D) gated trace from the LAST layer (pre-gate)
        """
        spike_layers = []
        h = x
        cell_out = None
        for cell, post_mlp, norm in zip(self.cells, self.post_mlps, self.norms):
            cell_out = cell(h)
            spk = cell_out["spike"]  # (B, T, D)
            spike_layers.append(spk)
            # Per-cell learnable readout -> residual + LayerNorm
            r = post_mlp(spk)
            h = h + norm(r)
        return {
            "h": h,
            "spike": spike_layers[-1],
            "spike_layers": spike_layers,
            "trace": cell_out.get("trace"),
        }


# ============== Simple action encoder (1-layer MLP) ==============
class ActionMLP(nn.Module):
    """1-layer linear action encoder: action_dim -> emb_dim.

    The LeWM Embedder uses 1D-conv smoothing plus a 2-layer MLP, but this model uses
    minimal additional params; a single linear projection suffices.
    """

    def __init__(self, action_dim: int, emb_dim: int = 192):
        super().__init__()
        self.proj = nn.Linear(action_dim, emb_dim)

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        # a: (B, T, action_dim) -> (B, T, emb_dim)
        return self.proj(a)


# ============== State projector (DMC: low-dim state -> 192) ==============
class StateProjector(nn.Module):
    """State input projector: low-dim state vector -> 192-D token embedding."""

    def __init__(self, state_dim: int, emb_dim: int = 192):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(state_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.proj(s)


# ============== Main model: STJEWM ==============
class STJEWM(nn.Module):
    """ST-JEWM: Pure SNN reconstruction-free world model.
    Pipeline:
        pixels/state -> encoder -> z_enc (B, T, 192)
        action -> ActionMLP -> a_emb (B, T, 192)
        h = z_enc + a_emb
        h, spikes = MultiCompStack(h)
        trace = GatedSpikeTrace(spikes, ctx=[a_emb, h])
        z_final = h + trace_proj(trace)

    NO Transformer, NO AdaLN, NO attention. Pure spike-based dynamics.
    """

    def __init__(
        self,
        d_hid: int = 192,
        embed_dim: int = 192,
        action_dim: int = 10,
        action_emb_dim: int = 192,
        state_dim: int | None = None,  # if set, use StateProjector for low-dim state input
        cell_n_layers: int = 4,
        n_d: int = 3,
        trace_beta: float = 0.9,
        freeze_encoder: bool = True,
        image_size: int = 224,
        patch_size: int = 14,
        readout_mode: str = "hidden_leak",
        action_film: bool = False,
        block_mode: str = "per_step",
        block_k: int = 1,
        timescale_scale: float = 1.0,
        act_at_head: bool = False,
    ):
        super().__init__()
        self.d_hid = d_hid
        self.embed_dim = embed_dim
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.trace_beta = trace_beta
        # Back-compat: legacy checkpoints store readout_mode="spike_only" but
        # the enum member has been renamed to SPIKE_GATED ("spike_gated").
        # Map the legacy string to the new name before constructing the enum.
        if isinstance(readout_mode, str) and readout_mode == "spike_only":
            readout_mode = "spike_gated"
        self.readout_mode = ReadoutMode(readout_mode)

        # ViT-Tiny encoder (frozen by default)
        self.encoder = Encoder(image_size=image_size, patch_size=patch_size)
        # Projector: ViT hidden_dim -> embed_dim
        # LeWM uses MLP(input_dim -> hidden_dim -> output_dim) with BatchNorm1d;
        # we use a simpler 2-layer MLP to keep params low.
        self.projector = nn.Sequential(
            nn.Linear(self.encoder.hidden_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

        # Action encoder (1-layer MLP per spec)
        self.action_encoder = ActionMLP(action_dim=action_dim, emb_dim=action_emb_dim)

        # Optional state projector (for DMC-style low-dim state input)
        self.state_projector = (
            StateProjector(state_dim, embed_dim) if state_dim is not None else None
        )

        # A2: MultiCompStack (the predictor — replaces Transformer)
        self.stack = MultiCompStack(
            d_hid=d_hid, n_layers=cell_n_layers, n_d=n_d, trace_beta=trace_beta
        )

        # B1: Gated Spike Trace
        # context = [a_emb, h] -> 2 * d_hid
        self.gated_trace = GatedSpikeTrace(
            d_hidden=d_hid, d_context=2 * d_hid, init_alpha=trace_beta
        )

        # Trace projection (skip-style, added to h)
        self.trace_proj = nn.Linear(d_hid, d_hid, bias=False)

        # RAW_SPIKE readout projection: turns the binary spike train into a
        # useful latent without ever consulting the continuous hidden state
        # `h`. Only instantiated when needed so legacy checkpoints (which
        # never had this buffer) keep matching the old state_dict layout.
        if self.readout_mode == ReadoutMode.RAW_SPIKE:
            self.raw_spike_proj = nn.Linear(d_hid, d_hid, bias=True)
        else:
            self.raw_spike_proj = None

        # FUSION readout: learned projection over the membrane-free variables
        # {spikes s_t, causal rate r_t, gated trace c_t} (v4 improvement arm:
        # single-source readouts either average the fast dynamics away
        # (trace) or carry little state information).
        if self.readout_mode == ReadoutMode.FUSION:
            self.fusion_proj = nn.Linear(3 * d_hid, d_hid, bias=True)
        else:
            self.fusion_proj = None

        # FiLM action modulation (v4 improvement arm): the additive
        # `z_enc + a_emb` lets random-action training ignore the action
        # pathway (probe: SNN rollouts are action-insensitive). Multiplicative
        # per-dim modulation makes the action pathway load-bearing.
        self.action_film = bool(action_film)
        if self.action_film:
            self.act_film = nn.Sequential(
                nn.Linear(action_emb_dim, d_hid),
                nn.SiLU(),
                nn.Linear(d_hid, 2 * d_hid),
            )
        else:
            self.act_film = None

        # v4-P3: neural timescale scaling (short 0.5x / nominal 1x / long 2x effective
        # integration). Scales the somatic + dendritic membrane buffers and the cell
        # trace beta (half-life scales linearly for small 1-beta), and the gated-trace
        # initial alpha half-life.
        self.timescale_scale = float(timescale_scale)
        if abs(self.timescale_scale - 1.0) > 1e-9:
            for cell in self.stack.cells:
                cell.tau_d.mul_(self.timescale_scale)
                cell.tau_s.mul_(self.timescale_scale)
                cell.decay_d.copy_(torch.exp(-cell.dt / cell.tau_d))
                cell.decay_s.copy_(torch.exp(-cell.dt / cell.tau_s))
                hl = math.log(2.0) / max(1.0 - cell.trace_beta, 1e-9)
                cell.trace_beta = float(math.exp(-math.log(2.0) / (self.timescale_scale * hl)))
            self.gated_trace.scale_half_life(self.timescale_scale)

        # v4-P3: action block temporal encoding. per_step = baseline W*a per step;
        # ordered/mean_pool/shuffled/pulse/hold filter the per-step action embedding
        # over the last block_k steps (energy-matched to the per-step baseline).
        self.block_mode = str(block_mode)
        self.block_k = int(block_k)
        if self.block_mode != "per_step":
            self.block_gru = nn.GRU(action_dim, action_emb_dim, batch_first=True)
            self.block_proj = nn.Linear(action_emb_dim, action_emb_dim)
        else:
            self.block_gru = None
            self.block_proj = None

        # Freeze encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        # Stash config
        self.act_at_head = bool(act_at_head)
        self._cfg = dict(
            d_hid=d_hid, embed_dim=embed_dim, action_dim=action_dim,
            action_emb_dim=action_emb_dim, state_dim=state_dim,
            cell_n_layers=cell_n_layers, n_d=n_d, trace_beta=trace_beta,
            freeze_encoder=freeze_encoder, image_size=image_size, patch_size=patch_size,
            action_film=self.action_film,
            block_mode=self.block_mode, block_k=self.block_k,
            timescale_scale=self.timescale_scale,
            act_at_head=self.act_at_head,
        )

    # ============== Action embedding (per-step vs block temporal encoding) ==============
    def _action_embed(self, a: torch.Tensor) -> torch.Tensor:
        """a: (B, T, A_raw) -> (B, T, emb_dim).

        per_step: emb_t = W a_t (v4 baseline).
        block modes filter the per-step embedding over the last block_k steps:
          ordered    causal GRU over the raw actions (time order preserved);
          mean_pool  average of the last block_k per-step embeddings;
          shuffled   GRU over within-block permuted actions;
          pulse      GRU embedding zeroed except at block starts;
          hold       block-start embedding held for the following block_k steps.
        All block embeddings are energy-matched to the per-step baseline RMS.
        """
        emb = self.action_encoder(a)                       # (B, T, D)
        if self.block_mode == "per_step" or self.block_k <= 1:
            return emb
        B, T, D = emb.shape
        K = self.block_k
        base_rms = emb.pow(2).mean().sqrt().clamp_min(1e-6)
        raw = a
        if self.block_mode == "shuffled":
            perm = torch.randperm(K, device=raw.device)
            pad_t = (-T) % K
            if pad_t:
                raw = F.pad(raw, (0, 0, 0, pad_t))
            raw = raw.view(B, (T + pad_t) // K, K, raw.shape[-1])
            raw = raw[:, :, perm].reshape(B, -1, raw.shape[-1])[:, :T]
        gru_out, _ = self.block_gru(raw)
        if self.block_mode == "mean_pool":
            pad = F.pad(emb.transpose(1, 2), (K - 1, 0))   # (B, D, T+K-1)
            emb = F.avg_pool1d(pad, kernel_size=K, stride=1).transpose(1, 2)
        elif self.block_mode in ("ordered", "shuffled"):
            emb = self.block_proj(gru_out)
        elif self.block_mode == "pulse":
            emb = self.block_proj(gru_out)
            mask = (torch.arange(T, device=emb.device) % K == 0).float()
            emb = emb * mask[None, :, None]
        elif self.block_mode == "hold":
            emb = self.block_proj(gru_out)[:, ::K]           # one embedding per block
            emb = emb.repeat_interleave(K, dim=1)[:, :T]
        filt_rms = emb.pow(2).mean().sqrt().clamp_min(1e-6)
        return emb * (base_rms / filt_rms)

    # ============== Encoders ==============
    def _encode_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observation -> (B, T, embed_dim).

        obs can be:
            (B, T, 3, H, W) pixel input — uses ViT encoder + projector
            (B, T, state_dim) state input — uses state_projector
        """
        if self.state_dim is not None and obs.shape[-1] == self.state_dim:
            return self.state_projector(obs)
        B, T = obs.shape[:2]
        flat = obs.reshape(B * T, *obs.shape[2:])
        feat = self.encoder(flat)  # (B*T, hidden_dim)
        emb = self.projector(feat).reshape(B, T, -1)
        return emb

    # ============== Readout mode (membrane-forbidden protocol) ==============
    def _readout(self, h: torch.Tensor, spike: torch.Tensor, trace: torch.Tensor) -> torch.Tensor:
        """Apply the configured readout mode to combine h/spike/trace into z_final.

        - HIDDEN_LEAK:       z = h + trace_proj(trace)                       (legacy)
        - TRACE_ONLY:        z = trace_proj(trace)                          (NMI)
        - MEMBRANE_READOUT:  z = h                                          (legacy hidden-readout control)
        - SPIKE_GATED:       z = h * spike.float().detach()                 (continuous hidden × binary mask)
        - RAW_SPIKE:         z = raw_spike_proj(spike.float())              (pure spike * linear projection;
                                                                            no `h` is read at all — honors
                                                                            membrane-forbidden protocol)
        - RATE_ONLY:         z = causal four-step mean of surrogate-gradient spikes
                             (left zero padding; no continuous hidden readout)
        - NO_TRACE:          z = h                                          (ablation)
        """
        mode = self.readout_mode
        if mode == ReadoutMode.HIDDEN_LEAK:
            return h + self.trace_proj(trace)
        if mode == ReadoutMode.TRACE_ONLY:
            return self.trace_proj(trace)
        if mode == ReadoutMode.MEMBRANE_READOUT:
            return h
        if mode == ReadoutMode.SPIKE_GATED:
            # Legacy "spike_only" math: continuous hidden state gated by the
            # binary spike train. The gating is detached so spikes act as a
            # pure mask.
            return h * spike.float().detach()
        if mode == ReadoutMode.RAW_SPIKE:
            # Real raw-binary-event predictive state: the latent is a learned
            # linear projection of the spike train only. The continuous hidden
            # `h` is NEVER read here, satisfying the membrane-forbidden
            # protocol. `raw_spike_proj` is instantiated in __init__ only when
            # this mode is selected.
            return self.raw_spike_proj(spike.float())
        if mode == ReadoutMode.RATE_ONLY:
            # Only the current and previous three spikes enter this readout.
            # Keep online surrogate gradients; losses detach teacher targets.
            sp_t = spike.float().transpose(1, 2)       # (B, D, T)
            pooled = F.avg_pool1d(F.pad(sp_t, (3, 0)), kernel_size=4, stride=1)
            return pooled.transpose(1, 2)
        if mode == ReadoutMode.NO_TRACE:
            return h
        if mode == ReadoutMode.FUSION:
            # learned projection over membrane-free variables only:
            # [spikes s_t, causal rate r_t, gated trace c_t] -> z. No h.
            sp_t = spike.float().transpose(1, 2)
            rate = F.avg_pool1d(F.pad(sp_t, (3, 0)), kernel_size=4, stride=1).transpose(1, 2)
            return self.fusion_proj(torch.cat([spike.float(), rate, trace], dim=-1))
        raise ValueError(f"Unknown readout mode: {mode}")

    # ============== API: match v3 exactly ==============
    def encode(self, x: torch.Tensor, a: torch.Tensor) -> dict:
        """Encode (obs, action) -> {'emb': (B,T,D), 'act_emb': (B,T,D)}.

        Matches v3 STJEWMv3.encode(images, actions) signature.
        """
        emb = self._encode_obs(x)  # (B, T, D)
        act_emb = self._action_embed(a)  # (B, T, D)
        return {"emb": emb, "act_emb": act_emb}

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> dict:
        """Full forward: returns dict with 'emb' (the predicted latent)."""
        enc = self.encode(x, a)
        emb = enc["emb"]           # (B, T, D)
        act_emb = enc["act_emb"]   # (B, T, D)
        # A2: MultiCompStack on z_enc + a_emb
        h_in = emb + act_emb
        if self.act_film is not None:
            gamma, beta = self.act_film(act_emb).chunk(2, dim=-1)
            h_in = h_in * (1.0 + gamma) + beta
        stack_out = self.stack(h_in)
        h = stack_out["h"]              # (B, T, D)
        spike = stack_out["spike"]      # (B, T, D)
        # B1: Gated Spike Trace — context = [a_emb, h]
        context = torch.cat([act_emb, h], dim=-1)  # (B, T, 2D)
        trace = self.gated_trace(spike, context)    # (B, T, D)
        # z_final = h + trace_proj(trace)  (legacy; replaced by _readout)
        z_final = self._readout(h, spike, trace)
        return {
            "emb": z_final,
            "emb_pre_cell": emb,
            "act_emb": act_emb,
            "spike": spike,
            "trace": trace,
            "spike_layers": stack_out["spike_layers"],
            "h": h,
        }

    def predict(self, ctx_emb: torch.Tensor, ctx_act: torch.Tensor) -> torch.Tensor:
        """Per-step prediction. Matches v3 STJEWMv3.predict signature.

        ctx_act can be either raw actions (action_dim) or pre-encoded (192-D).
        """
        if ctx_act.shape[-1] == self.d_hid:
            act_emb = ctx_act
        else:
            act_emb = self._action_embed(ctx_act)
        if getattr(self, "act_at_head", False):
            stack_out = self.stack(ctx_emb)
            z = self._readout(stack_out["h"], stack_out["spike"], stack_out["trace"]) + act_emb
            return z
        # Run MultiCompStack
        h_in = ctx_emb + act_emb
        if self.act_film is not None:
            gamma, beta = self.act_film(act_emb).chunk(2, dim=-1)
            h_in = h_in * (1.0 + gamma) + beta
        stack_out = self.stack(h_in)
        h = stack_out["h"]
        spike = stack_out["spike"]
        # Gated trace
        context = torch.cat([act_emb, h], dim=-1)
        trace = self.gated_trace(spike, context)
        return self._readout(h, spike, trace)

    @staticmethod
    def criterion(pred_emb: torch.Tensor, tgt_emb: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(pred_emb, tgt_emb)

    @torch.no_grad()
    def rollout(self, init_emb: torch.Tensor, action_sequence: torch.Tensor, history_size: int = 3) -> torch.Tensor:
        """Autoregressive latent rollout (matches JEPA.rollout)."""
        B, T, A = action_sequence.shape
        h = init_emb[:, -history_size:].clone()
        preds = []
        for t in range(T):
            a_t = action_sequence[:, t: t + history_size]
            if a_t.shape[1] < history_size:
                pad = torch.zeros(B, history_size - a_t.shape[1], A, device=a_t.device, dtype=a_t.dtype)
                a_t = torch.cat([a_t, pad], dim=1)
            nxt = self.predict(h, a_t)[:, -1]
            preds.append(nxt)
            h = torch.cat([h, nxt.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)

    @torch.no_grad()
    def cost(self, pred_emb: torch.Tensor, goal_emb: torch.Tensor) -> torch.Tensor:
        return ((pred_emb - goal_emb) ** 2).flatten(1).sum(-1)

    @torch.no_grad()
    def get_cost(self, info_dict, action_candidates):
        """swm.Costable protocol: cost for action candidates.

        info_dict: {'goal_emb': (B, D), 'init_emb': (B, H, D)}
        action_candidates: (B, K, T, action_dim)
        """
        goal_emb = info_dict["goal_emb"]
        init_emb = info_dict["init_emb"]
        B, K, T, A = action_candidates.shape
        history_size = init_emb.shape[1]
        # Embed actions: (B, K, T, A) -> (B, K, T, D)
        act_flat = action_candidates.reshape(B * K, T, A)
        act_emb_flat = self.action_encoder(act_flat)
        act_emb = act_emb_flat.reshape(B, K, T, -1)
        # Replicate init across K
        init_k = init_emb.unsqueeze(1).expand(-1, K, -1, -1).reshape(B * K, history_size, init_emb.shape[2])
        h = init_k
        for t in range(T):
            avail = T - t
            if avail >= history_size:
                a_t = act_emb[:, :, t:t + history_size].reshape(B * K, history_size, -1)
            else:
                a_t_partial = act_emb[:, :, t:].reshape(B * K, avail, -1)
                pad = torch.zeros(B * K, history_size - avail, act_emb.shape[-1],
                                  device=act_emb.device, dtype=act_emb.dtype)
                a_t = torch.cat([a_t_partial, pad], dim=1)
            h_in = h[:, -history_size:]
            nxt = self.predict(h_in, a_t)[:, -1]
            h = torch.cat([h, nxt.unsqueeze(1)], dim=1)
        z_final = h[:, -1].reshape(B, K, -1)
        goal_exp = goal_emb.unsqueeze(1).expand(-1, K, -1)
        return ((z_final - goal_exp) ** 2).sum(-1)


# ============== Factory ==============
def make_stjewm(
    obs_dim: int | None = None,
    action_dim: int = 10,
    n_layers: int = 4,
    n_neurons: int = 192,
    n_d: int = 3,
    trace_beta: float = 0.9,
    freeze_encoder: bool = True,
    image_size: int = 224,
    patch_size: int = 14,
    readout_mode: str = "hidden_leak",
) -> STJEWM:
    """Factory: build a pure-SNN STJEWM world model.

    Args:
        obs_dim: observation dim. If int and != 3*image_size^2, treated as
            state_dim (low-dim state input like DMC). If None, use pixel
            encoder.
        action_dim: action dimension.
        n_layers: number of MultiComp SNN cells in the stack.
        n_neurons: hidden dim (default 192 to match ViT-Tiny).
        n_d: number of dendrites per cell.
        trace_beta: initial trace decay.
        freeze_encoder: freeze ViT weights.
        image_size: ViT image size.
        patch_size: ViT patch size.
        readout_mode: how `forward()` / `predict()` combine h/spike/trace
            (see `ReadoutMode`). Default `"hidden_leak"` reproduces v2 behavior.

    Returns:
        STJEWM model.
    """
    # Heuristic: state_dim if obs_dim is small (< 100) and not 3 (RGB)
    state_dim = None
    if obs_dim is not None and obs_dim < 100 and obs_dim != 3:
        state_dim = obs_dim

    return STJEWM(
        d_hid=n_neurons,
        embed_dim=n_neurons,
        action_dim=action_dim,
        action_emb_dim=n_neurons,
        state_dim=state_dim,
        cell_n_layers=n_layers,
        n_d=n_d,
        trace_beta=trace_beta,
        freeze_encoder=freeze_encoder,
        image_size=image_size,
        patch_size=patch_size,
        readout_mode=readout_mode,
    )


# ============== Smoke test ==============
if __name__ == "__main__":
    import time

    # Pixel-input model
    print("=" * 60)
    print("STJEWM smoke test — pixel input")
    print("=" * 60)
    model = make_stjewm(obs_dim=3 * 224 * 224, action_dim=10, n_layers=4, n_neurons=192)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    n_frozen = n_total - n_params
    print(f"STJEWM params: trainable={n_params:,}  total={n_total:,}  frozen={n_frozen:,}")

    assert 4_000_000 <= n_params <= 6_000_000, (
        f"trainable params {n_params:,} outside target [4M, 6M]"
    )

    B, T = 2, 5
    images = torch.randn(B, T, 3, 224, 224)
    actions = torch.randn(B, T, 10)
    t0 = time.time()
    out = model(images, actions)
    dt = time.time() - t0
    print(f"emb shape: {tuple(out['emb'].shape)}")
    print(f"spike shape: {tuple(out['spike'].shape)}")
    print(f"trace shape: {tuple(out['trace'].shape)}")
    print(f"forward time: {dt:.2f}s")
    assert out["emb"].shape == (B, T, 192), f"emb shape {out['emb'].shape} != ({B},{T},192)"

    # Spike sparsity
    sparsity = 1.0 - out["spike"].float().mean().item()
    print(f"spike sparsity: {sparsity:.3f}")
    assert 0.75 <= sparsity <= 0.95, f"spike sparsity {sparsity:.3f} outside [0.75, 0.95]"

    # Test predict() API
    ctx_emb = torch.randn(B, 3, 192)
    ctx_act = torch.randn(B, 3, 10)
    pred = model.predict(ctx_emb, ctx_act)
    print(f"predict shape: {tuple(pred.shape)}")
    assert pred.shape == (B, 3, 192)

    # Test predict with pre-encoded actions
    ctx_act_emb = torch.randn(B, 3, 192)
    pred2 = model.predict(ctx_emb, ctx_act_emb)
    print(f"predict(pre-encoded) shape: {tuple(pred2.shape)}")

    # State-input model (DMC-like)
    print()
    print("=" * 60)
    print("STJEWM smoke test — state input (DMC)")
    print("=" * 60)
    model_state = make_stjewm(obs_dim=9, action_dim=1, n_layers=4, n_neurons=192)
    state = torch.randn(B, T, 9)
    act = torch.randn(B, T, 1)
    out_s = model_state(state, act)
    print(f"state emb shape: {tuple(out_s['emb'].shape)}")
    assert out_s["emb"].shape == (B, T, 192)
    sparsity_s = 1.0 - out_s["spike"].float().mean().item()
    print(f"state spike sparsity: {sparsity_s:.3f}")
    assert 0.75 <= sparsity_s <= 0.95, f"state spike sparsity {sparsity_s:.3f} outside [0.75, 0.95]"

    print()
    print("=" * 60)
    print("OK STJEWM smoke test")
    print("=" * 60)

