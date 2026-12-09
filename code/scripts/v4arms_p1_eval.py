"""Phase 1 — P1 counterfactual benchmark on the v4 improvement arms (zero training).

Question: do stronger action-conditioning objectives (FiLM / fusion readout /
action-contrastive hinge / rollout loss) restore the SNN's action-effect
direction fidelity (CAF), or is the failure intrinsic to the spike predictor?

Includes stjewm_spike_only_h3 as the matched no-FiLM control (same arch/training).

    python -m code.scripts.v4arms_p1_eval --device cuda:1
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/lx/snn")
from code.checkpoint_io import load_trained_model
from code.core.cem import make_native_action_predict_hook
from code.core.encode import encode_batch, encode_obs

PAD_OBS, PAD_ACT, HORIZON = 128, 56, 40
PREFIX = [5, 25, 40]
CKPT_ROOT = Path("/data/lx/tmp/results/v4_arms/generalist_16env")
OUT = Path("/data/lx/tmp/results/audit_v31/v4arms_p1_eval")

ARMS = ["stjewm_spike_only_h3", "stjewm_spike_film_h3", "stjewm_fusion_film_h3",
        "stjewm_fusion_film_con_h3", "stjewm_fusion_film_full_h3", "stjewm_fusion_film_full_h1"]


@torch.no_grad()
def rollout(model, z0, actions, low, high, device):
    C, H, A = actions.shape
    ab = int(getattr(model, "action_block", 1) or 1)
    k = int(getattr(model, "predict_context_len", 1) or 1)
    hook = make_native_action_predict_hook(PAD_ACT, low, high, device, None, action_block=ab)
    z_init = torch.from_numpy(z0).float().to(device)
    seq = [z_init[None, :].expand(C, -1)]
    blks = [torch.from_numpy(actions[:, b0:b0+ab].reshape(C, ab * A)).float().to(device)
            for b0 in range(0, H, ab)]
    rec = {}
    for t, blk in enumerate(blks):
        kk = min(k, t + 1)
        ctx = torch.stack(seq[t + 1 - kk: t + 1], dim=1)
        act_k = torch.stack(blks[t + 1 - kk: t + 1], dim=1)
        zn = hook(model, ctx, act_k)[:, -1]
        seq.append(zn)
        for j, ps in enumerate(PREFIX):
            if ps <= (t + 1) * ab and ps not in rec:
                rec[ps] = zn.cpu().numpy()
    return np.stack([rec[ps] for ps in PREFIX]).astype(np.float32)


def encode_states(model, states, device):
    s = np.asarray(states, np.float32)
    s = np.pad(s, ((0, 0), (0, PAD_OBS - s.shape[-1])))
    return encode_batch(model, torch.from_numpy(s).float().to(device), PAD_ACT).cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--seeds", default="0")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = a.device

    for env_name in ("reacher", "cheetah", "hopper"):
        truth = np.load(f"/data/lx/tmp/results/cf_round_v2/p1_counterfactual/true_branches_{env_name}.npz",
                        allow_pickle=True)
        bank = truth["bank"]
        manifest = json.loads(str(truth["manifest"]))
        S = len(manifest)
        states0 = np.stack([np.asarray(m["init_qpos"], np.float32) for m in manifest])
        goals = np.stack([np.asarray(m["goal_qpos"], np.float32) for m in manifest])
        obs_all = truth["truth"].reshape(S, bank.shape[0], HORIZON + 1, -1)
        integ = json.load(open(f"/data/lx/tmp/results/cf_round_v2/p1_counterfactual/reset_integrity_{env_name}.json"))
        low = np.asarray(integ["action_low"], np.float32)
        high = np.asarray(integ["action_high"], np.float32)

        for arm in ARMS:
            ckpt = CKPT_ROOT / arm / "seed_0" / "final.pt"
            outf = OUT / f"pred_{env_name}_{arm}_s0.npz"
            if outf.exists():
                print(f"[skip] {outf}"); continue
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            model, ck_args, _ = load_trained_model(ck, state_fallback=PAD_OBS,
                                                   action_fallback=PAD_ACT, device=device)
            model.action_block = int(getattr(model, "action_block", 1) or 1)
            model.predict_context_len = int(getattr(model, "predict_context_len", 1) or 1)
            z_init = encode_states(model, states0, device)
            z_goal = encode_states(model, goals, device)
            zd = z_init.shape[1]
            Zs = np.zeros((len(PREFIX), S, bank.shape[0], zd), np.float32)
            with torch.no_grad():
                for si in range(S):
                    Zs[:, si] = rollout(model, z_init[si], bank, low, high, device)
            z_true = np.zeros((len(PREFIX), S, bank.shape[0], zd), np.float32)
            with torch.no_grad():
                for pi_, ps in enumerate(PREFIX):
                    o = obs_all[:, :, ps, :]
                    o_pad = np.pad(o.reshape(-1, o.shape[-1]), ((0, 0), (0, PAD_OBS - o.shape[-1])))
                    z_true[pi_] = encode_batch(model, torch.from_numpy(o_pad).float().to(device),
                                               PAD_ACT).cpu().numpy().reshape(S, bank.shape[0], zd)
            np.savez_compressed(outf, z_pred=Zs, z_true=z_true, z_goal=z_goal, z_init=z_init,
                                prefix_steps=np.array(PREFIX), checkpoint=str(ckpt),
                                action_block=model.action_block,
                                predict_context_len=model.predict_context_len)
            print(f"[v4a] {env_name} {arm}: saved", flush=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
