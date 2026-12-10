import sys, json, itertools, hashlib, csv
from pathlib import Path
import numpy as np
import torch
from scipy.stats import kendalltau
sys.path.insert(0, "/home/lx/snn")
from code.checkpoint_io import load_trained_model
from code.core.cem import make_native_action_predict_hook
from code.core.encode import encode_batch

PAD_OBS, PAD_ACT, HORIZON = 128, 56, 40
PREFIX = [5, 25, 40]
ROOT = Path("/data/lx/tmp/results/v5_matrix/cross_benchmark_F1")
OUT = Path("/data/lx/tmp/results/audit_v31/acthead_p1_eval"); OUT.mkdir(parents=True, exist_ok=True)
P1 = Path("/data/lx/tmp/results/cf_round_v2/p1_counterfactual")
device = "cuda:2"
rows = []
for env_name in ("reacher", "cheetah", "hopper"):
    truth = np.load(P1 / f"true_branches_{env_name}.npz", allow_pickle=True)
    bank = truth["bank"]
    manifest = json.loads(str(truth["manifest"]))
    S = len(manifest)
    states0 = np.stack([np.asarray(m["init_qpos"], np.float32) for m in manifest])
    goals = np.stack([np.asarray(m["goal_qpos"], np.float32) for m in manifest])
    obs_all = truth["truth"].reshape(S, 32, 41, -1)
    integ = json.load(open(P1 / f"reset_integrity_{env_name}.json"))
    low = np.asarray(integ["action_low"], np.float32); high = np.asarray(integ["action_high"], np.float32)
    c_phys = np.load(P1 / f"phys_costs_{env_name}.npy")
    ii, jj = map(np.array, zip(*itertools.combinations(range(32), 2)))
    for seed in (0, 1, 2):
        ckpt = ROOT / f"snn_acthead_{env_name}_s{seed}" / f"seed_{seed}" / "final.pt"
        model, ck_args, _ = load_trained_model(torch.load(ckpt, map_location="cpu", weights_only=False),
                                               state_fallback=PAD_OBS, action_fallback=PAD_ACT, device=device)
        model.action_block = 1
        model.predict_context_len = int(ck_args.get("history_size") or 1)
        hook = make_native_action_predict_hook(PAD_ACT, low, high, torch.device(device), None, action_block=1)
        s_pad = torch.from_numpy(np.pad(states0, ((0,0),(0,PAD_OBS-states0.shape[1])))).float().to(device)
        z_init = encode_batch(model, s_pad, PAD_ACT).cpu().numpy()
        g_pad = np.pad(goals, ((0,0),(0,PAD_OBS-goals.shape[1])))
        z_goal = encode_batch(model, torch.from_numpy(g_pad).float().to(device), PAD_ACT).cpu().numpy()
        zd = z_init.shape[1]
        Zs = np.zeros((len(PREFIX), S, 32, zd), np.float32)
        with torch.no_grad():
            for si in range(S):
                z0 = torch.from_numpy(z_init[si]).float().to(device)
                seq = [z0[None, :].expand(32, -1)]
                blks = [torch.from_numpy(bank[:, b0:b0+1].reshape(32, -1)).float().to(device) for b0 in range(HORIZON)]
                rec = {}
                for t, blk in enumerate(blks):
                    kk = min(model.predict_context_len, t+1)
                    ctx = torch.stack(seq[t+1-kk:t+1], dim=1)
                    act_k = torch.stack(blks[t+1-kk:t+1], dim=1)
                    zn = hook(model, ctx, act_k)[:, -1]
                    seq.append(zn)
                    for j, ps in enumerate(PREFIX):
                        if ps <= t+1 and ps not in rec: rec[ps] = zn.cpu().numpy()
                for j, ps in enumerate(PREFIX): Zs[j, si] = rec[ps]
        z_true = np.zeros((len(PREFIX), S, 32, zd), np.float32)
        with torch.no_grad():
            for pi_, ps in enumerate(PREFIX):
                o = obs_all[:, :, ps, :]
                o_pad = np.pad(o.reshape(-1, o.shape[-1]), ((0,0),(0,PAD_OBS-o.shape[-1])))
                z_true[pi_] = encode_batch(model, torch.from_numpy(o_pad).float().to(device), PAD_ACT).cpu().numpy().reshape(S, 32, zd)
        np.savez_compressed(OUT / f"pred_{env_name}_s{seed}.npz", z_pred=Zs, z_true=z_true, z_goal=z_goal,
                            checkpoint=str(ckpt), checkpoint_sha16=hashlib.sha256(ckpt.read_bytes()).hexdigest()[:16])
        zg = z_goal[:, None, :]
        for pi_, H in enumerate(PREFIX):
            per = []
            for s in range(S):
                zp, zt = Zs[pi_, s], z_true[pi_, s]
                dp = zp[ii]-zp[jj]; dt = zt[ii]-zt[jj]
                num = (dp*dt).sum(1); den = np.linalg.norm(dp,axis=1)*np.linalg.norm(dt,axis=1)
                v = den > 1e-9
                caf = float(np.nanmedian(np.where(v, num/np.maximum(den,1e-12), np.nan)))
                cp = c_phys[pi_, s]; pc = ((zp-zg[s])**2).sum(-1)
                tau = float(kendalltau(pc, cp).statistic) if np.std(pc)>0 else np.nan
                op, of = np.argsort(pc), np.argsort(cp)
                per.append((caf, int(op[0]==of[0]), float(cp[op[0]]-cp.min()), tau))
            rows.append(dict(env=env_name, seed=seed, horizon=H,
                             caf=round(float(np.nanmedian([x[0] for x in per])),4),
                             coverage=round(float(np.mean([np.isfinite(x[0]) for x in per])),3),
                             top1=round(float(np.mean([x[1] for x in per])),3),
                             reg_model=round(float(np.median([x[2] for x in per])),4),
                             tau=round(float(np.nanmedian([x[3] for x in per])),4)))
        del model; torch.cuda.empty_cache()
        for r in rows[-3:]:
            print(f"[acthead] {env_name} s{seed} H{r['horizon']}: CAF={r['caf']:+.4f} cov={r['coverage']:.2f} tau={r['tau']:+.3f} top1={r['top1']:.2f} regM={r['reg_model']:.4f}", flush=True)
with open(Path("/data/lx/tmp/results/audit_v31") / "acthead_p1_metrics.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("saved acthead_p1_metrics.csv")
