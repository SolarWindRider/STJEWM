"""P1 — real-environment paired-action-branch benchmark: PREDICTION phase.

For each model (v4 cross_benchmark_F1 checkpoints, training seeds 0/1/2) and each
environment's truth branches (from p1_truth), run free-running latent rollouts:

  * initial context: frozen-encoder encoding of the restored initial observation
    (history_size=1, replicated to the model's predict_context_len);
  * actions: the candidate bank in native units, mapped exactly like the closed-loop
    protocol (clamp to bounds, zero-pad to model action dim, bundle action_block);
  * prefixes recorded at raw steps 1..H; terminal latents at H=5/25/40;
  * true-terminal latents: the SAME frozen encoder applied to the recorded true
    observations at steps 5/25/40 (per-model coordinate system);
  * goal latents: encoder applied to the recorded goal states (AGR goals).

Outputs per (env, model, seed): predictions.npz with z_pred(H+1, S, C, D) prefixes,
z_true(H+1, S, D), z_goal(S, D), plus protocol metadata.

    python -m code.scripts.p1_predict --envs reacher,cheetah,hopper \
        --models stjewm_spike_only,stjewm_trace_only,gru_baseline,lewm_baseline \
        --out /data/lx/tmp/results/cf_round_v2/p1_counterfactual
"""
from __future__ import annotations

import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/lx/snn")
from code.checkpoint_io import load_trained_model
from code.core.cem import make_native_action_predict_hook

PAD_OBS, PAD_ACT = 128, 56
MODEL_ROOT = Path("/data/lx/tmp/results/v4/cross_benchmark_F1")


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()[:16]


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model, ck_args, sd = load_trained_model(ck, state_fallback=PAD_OBS, action_fallback=PAD_ACT,
                                            device=device)
    if not hasattr(model, "action_block"):
        model.action_block = 1
    if not hasattr(model, "predict_context_len"):
        model.predict_context_len = max(1, int(ck_args.get("history_size") or 1))
    return model, ck_args


@torch.no_grad()
def encode_states(model, states, device):
    """states (N, native) -> (N, D) latents via the frozen encoder (zero action)."""
    s = torch.from_numpy(np.asarray(states, np.float32)).to(device)
    s = torch.nn.functional.pad(s, (0, PAD_OBS - s.shape[-1]))
    from code.core.encode import encode_batch
    return encode_batch(model, s, PAD_ACT).cpu().numpy()


@torch.no_grad()
def rollout_branches(model, z_init, actions, low, high, device, prefix_steps):
    """Free-running rollouts replicating CEM._rollout_cost semantics exactly.

    z_init: (D,) initial latent; actions: (C, H, A_native) raw actions;
    prefix_steps: raw steps at which to record the predicted latent.
    Returns (len(recorded), C, D).

    CEM semantics: plan-step t bundles `action_block` raw actions; the context is the
    last k = min(predict_context_len, t+1) latents; the action window is the same k
    plan-step actions (earlier tokens have no aligned candidate action).
    """
    C, H, A = actions.shape
    ab = int(getattr(model, "action_block", 1))
    k_model = int(getattr(model, "predict_context_len", 1))
    hook = make_native_action_predict_hook(PAD_ACT, low, high, device, None, action_block=ab)
    z0 = torch.from_numpy(z_init).float().to(device)
    z0 = z0[None, :].expand(C, -1)                         # (C, D): shared initial latent
    seq = [z0]                                             # latent tokens
    blocks = [torch.from_numpy(actions[:, b0: b0 + ab].reshape(C, ab * A)).float().to(device)
              for b0 in range(0, H, ab)]
    got = {}
    for t, blk in enumerate(blocks):
        k = min(k_model, t + 1)
        ctx = torch.stack(seq[t + 1 - k: t + 1], dim=1)     # (C, k, D)
        act_k = torch.stack(blocks[t + 1 - k: t + 1], dim=1)  # (C, k, ab*A_native)
        zn = hook(model, ctx, act_k)[:, -1]                 # (C, D)
        seq.append(zn)
        covered = min(ab, H - t * ab)
        for ps in prefix_steps:
            if (t + 1) * ab >= ps and ps not in got:
                got[ps] = zn
    out = torch.stack([got[ps] for ps in prefix_steps if ps in got], 0)
    return out.cpu().numpy().astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", default="reacher,cheetah,hopper")
    p.add_argument("--models", default="stjewm_spike_only,stjewm_trace_only,gru_baseline,lewm_baseline")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default="/data/lx/tmp/results/cf_round_v2/p1_counterfactual")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = a.device
    prefix_steps = [5, 25, 40]

    for env_name in a.envs.split(","):
        truth = np.load(out / f"true_branches_{env_name}.npz", allow_pickle=True)
        bank = truth["bank"]                                   # (C, H, A)
        manifest = json.loads(str(truth["manifest"]))
        states = np.stack([np.asarray(m["init_qpos"], np.float32) for m in manifest])
        goals = np.stack([np.asarray(m["goal_qpos"], np.float32) for m in manifest])
        S, C, H, A = len(manifest), bank.shape[0], bank.shape[1], bank.shape[2]
        # physical truth observations at prefix steps: truth array (S*C, H+1, obs)
        obs_all = truth["truth"].reshape(S, C, H + 1, -1)
        integ = json.load(open(out / f"reset_integrity_{env_name}.json"))
        low = np.asarray(integ["action_low"], np.float32)
        high = np.asarray(integ["action_high"], np.float32)

        for model_name in a.models.split(","):
            for seed in [int(s) for s in a.seeds.split(",")]:
                ckpt = MODEL_ROOT / model_name / f"seed_{seed}" / "final.pt"
                if not ckpt.exists():
                    print(f"[skip] missing {ckpt}"); continue
                model, ck_args = load_model(ckpt, device)
                z_init = encode_states(model, states, device)              # (S, D)
                z_goal = encode_states(model, goals, device)               # (S, D)
                z_true_prefix = {ps: encode_states(model, obs_all[:, :, ps, :].reshape(-1, obs_all.shape[-1]),
                                                   device).reshape(S, C, -1) for ps in prefix_steps}
                z_pred = np.zeros((len(prefix_steps), S, C, z_init.shape[-1]), dtype=np.float32)
                for si in range(S):
                    z_pred[:, si] = rollout_branches(model, z_init[si], bank, low, high, device, prefix_steps)
                np.savez_compressed(
                    out / f"predictions_{env_name}_{model_name}_seed{seed}.npz",
                    z_pred=z_pred,
                    z_true=np.stack([z_true_prefix[ps] for ps in prefix_steps]),  # (P, S, C, D)
                    z_goal=z_goal, z_init=z_init,
                    prefix_steps=np.array(prefix_steps),
                    checkpoint=str(ckpt), checkpoint_sha16=sha16(ckpt),
                    model_action_block=int(getattr(model, "action_block", 1)),
                    predict_context_len=int(getattr(model, "predict_context_len", 1)),
                )
                print(f"[p1p] {env_name} {model_name} s{seed}: z_pred{z_pred.shape} "
                      f"(block={getattr(model,'action_block',1)}, ctx={getattr(model,'predict_context_len',1)})",
                      flush=True)
                del model
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
