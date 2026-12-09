"""v5 P1 counterfactual evaluation for the observability/matching matrix.

For each v5 arm checkpoint: free-running rollouts over the SAME truth banks as
cf_round_v2 (qpos-only banks for o1s/o2/o3/matching arms; qvel-obs banks for o4),
then the identical CAF/magnitude/ranking/regret metrics (canonical full-496 pairs).

    python -m code.scripts.v5_p1_eval --device cuda:0 --seeds 0,1,2
"""
from __future__ import annotations

import argparse, hashlib, itertools, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/lx/snn")
from code.checkpoint_io import load_trained_model
from code.core.cem import make_native_action_predict_hook
from code.core.encode import encode_batch, encode_obs

PAD_OBS, PAD_ACT, HORIZON = 128, 56, 40
PREFIX = [5, 25, 40]
V5_ROOT = Path("/data/lx/tmp/results/v5_matrix/cross_benchmark_F1")
OUT = Path("/data/lx/tmp/results/audit_v31/v5_p1_eval")

# arm -> (model_key, uses_qvel_obs)
V5_ARMS = []
for m in ("spike", "lewm", "gru"):
    V5_ARMS += [(f"o1s_{m}", m, False), (f"o2_{m}", m, False),
                (f"o3_{m}", m, False), (f"o4_{m}", m, True)]
V5_ARMS += [("lewm_k1", "lewm", False), ("snn_k5ord", "spike", False), ("gru192", "gru", False)]


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()[:16]


@torch.no_grad()
def rollout(model, z0, actions, low, high, device, prefix):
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seeds", default="0,1,2")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = a.device

    for env_name in ("reacher", "cheetah", "hopper"):
        # qpos-only truth (non-O4 arms) and qvel-obs truth (O4 arms)
        truths = {}
        for suffix in ("", "_qvelobs"):
            f = out_true = Path(f"/data/lx/tmp/results/cf_round_v2/p1_counterfactual/true_branches_{env_name}{suffix}.npz")
            if not f.exists() and suffix == "_qvelobs":
                subprocess_truth(env_name, suffix)
            truths[suffix or "plain"] = np.load(f, allow_pickle=True)
        tp = truths["plain"]

        for arm, mk, qvel in V5_ARMS:
            tr = truths["_qvelobs" if qvel else "plain"]
            bank = tr["bank"]
            manifest = json.loads(str(tr["manifest"]))
            S = len(manifest)
            states0 = np.stack([np.asarray(m["init_qpos"], np.float32) for m in manifest])
            goals = np.stack([np.asarray(m["goal_qpos"], np.float32) for m in manifest])
            obs_all = tr["truth"].reshape(S, bank.shape[0], HORIZON + 1, -1)
            integ_f = Path(f"/data/lx/tmp/results/cf_round_v2/p1_counterfactual/reset_integrity_{env_name}{('_qvelobs' if qvel else '')}.json")
            integ = json.load(open(integ_f))
            low = np.asarray(integ["action_low"], np.float32)
            high = np.asarray(integ["action_high"], np.float32)

            for seed in [int(s) for s in a.seeds.split(",")]:
                ckpt = V5_ROOT / f"{arm}_{env_name}_s{seed}" / f"seed_{seed}" / "final.pt"
                tag = f"{env_name}_{arm}_{mk}_s{seed}"
                outf = OUT / f"pred_{tag}.npz"
                if not ckpt.exists():
                    print(f"[skip] {ckpt} missing"); continue
                if outf.exists():
                    print(f"[skip] {outf} exists"); continue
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
                        Zs[:, si] = rollout(model, z_init[si], bank, low, high, device, PREFIX)
                z_true = np.zeros((len(PREFIX), S, bank.shape[0], zd), np.float32)
                with torch.no_grad():
                    for pi_, ps in enumerate(PREFIX):
                        o = obs_all[:, :, ps, :]
                        o_pad = np.pad(o.reshape(-1, o.shape[-1]), ((0, 0), (0, PAD_OBS - o.shape[-1])))
                        z_true[pi_] = encode_batch(model, torch.from_numpy(o_pad).float().to(device),
                                                   PAD_ACT).cpu().numpy().reshape(S, bank.shape[0], zd)
                np.savez_compressed(outf, z_pred=Zs, z_true=z_true, z_goal=z_goal, z_init=z_init,
                                    prefix_steps=np.array(PREFIX), checkpoint=str(ckpt),
                                    checkpoint_sha16=sha16(ckpt),
                                    action_block=model.action_block,
                                    predict_context_len=model.predict_context_len)
                print(f"[v5p1] {tag}: saved", flush=True)
                del model
                torch.cuda.empty_cache()


def subprocess_truth(env_name, suffix):
    """Generate qvel-obs truth branches on demand."""
    import subprocess
    cmd = [sys.executable, "-u", "-m", "code.scripts.p1_truth", "--env", env_name,
           "--n-states", "16", "--n-cand", "32", "--horizon", "40", "--qvel-obs"]
    subprocess.run(cmd, cwd="/home/lx/snn", check=True)


def encode_states(model, states, device):
    s = np.asarray(states, np.float32)
    s = np.pad(s, ((0, 0), (0, PAD_OBS - s.shape[-1])))
    return encode_batch(model, torch.from_numpy(s).float().to(device), PAD_ACT).cpu().numpy()


if __name__ == "__main__":
    main()
