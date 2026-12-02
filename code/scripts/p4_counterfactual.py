"""P4 — real-environment counterfactual action-effect fidelity (v4-P3/P4).

For each fixed physical initial state (restored with recorded velocities):
  1. build a candidate action bank (signal classes + the dataset's own
     continuation sequence as candidate 0);
  2. execute every candidate in the real environment for the eval budget and
     record the true end state;
  3. roll the checkpoint's latent dynamics over each candidate and record the
     predicted end latent;
  4. ridge-probe the model's pairwise latent differences onto true pairwise
     state differences -> CAF (median pairwise cosine), goal-cost Kendall tau,
     planner regret, magnitude ratio.

    python -m code.scripts.p4_counterfactual --ckpt <final.pt> \
        --split generalist_16env --env reacher --n-states 16 --n-cand 64 \
        --out /data/lx/tmp/results/p4_cf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/lx/snn")

REPO = Path("/home/lx/snn")
ENV_SOURCE = {"cartpole": "cartpole_2d", "pendulum": "pendulum_2d", "humanoid_cmu": "humanoid_CMU"}
STATE_SCALE = {"pusht": 500.0, "tworoom": 250.0}


def spec_entry(env_id: str, split: str) -> dict:
    import json
    paths = [REPO / "configs" / "v4" / f"{split}.json"] + sorted((REPO / "configs" / "v4").glob("*.json"))
    for cfg in paths:
        raw = json.loads(cfg.read_text())
        for e in (raw.get("specs", []) if isinstance(raw, dict) else raw):
            if e["env_id"] == env_id:
                return e
    raise KeyError(env_id)


def fullstate_path(env_id: str) -> str | None:
    import json
    mkey = {"cartpole": "cartpole_2d", "pendulum": "pendulum_2d",
            "humanoid_cmu": "humanoid_CMU"}.get(env_id, env_id)
    man = REPO / "data" / "dm_control" / "eval_fullstate" / "manifest.json"
    if man.exists():
        m = json.loads(man.read_text())
        if mkey in m and Path(m[mkey]["path"]).exists():
            return m[mkey]["path"]
    return None


def candidate_bank(n_cand: int, T: int, A: int, rms: float, seed: int) -> tuple[torch.Tensor, list[str]]:
    g = np.random.default_rng(seed)
    t = np.arange(T)

    def norm(sig):
        s = np.sqrt((sig ** 2).mean())
        return sig / max(s, 1e-9) * rms

    sigs = {"dc": np.tile(norm(g.normal(size=A)), (T, 1))}
    for name, w in (("sin_pi8", np.pi / 8), ("sin_pi4", np.pi / 4), ("sin_pi", np.pi)):
        ph = g.uniform(0, 2 * np.pi, size=(1, A))
        sigs[name] = norm(np.sin(w * t)[:, None] * np.sin(ph) + np.cos(w * t)[:, None] * np.cos(ph))
    sigs["alt"] = norm(np.sign(np.cos(np.pi * t))[:, None] * g.normal(size=(1, A)))
    sigs["iid"] = norm(g.normal(size=(T, A)))
    ar = np.zeros((T, A)); ar[0] = g.normal(size=A)
    for k in range(1, T):
        ar[k] = 0.8 * ar[k - 1] + 0.6 * g.normal(size=A)
    sigs["ar1"] = norm(ar)
    names = list(sigs)
    out = torch.from_numpy(np.stack([sigs[k] for k in names])).float()
    return out, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="generalist_16env")
    ap.add_argument("--env", required=True)
    ap.add_argument("--n-states", type=int, default=16)
    ap.add_argument("--n-cand", type=int, default=64)
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--goal-offset", type=int, default=25)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="/data/lx/tmp/results/p4_cf")
    a = ap.parse_args()
    import json
    from code.checkpoint_io import load_trained_model
    from code.eval import closed_loop as CL
    from code.eval.closed_loop import recorded_sim_state, _set_env_state
    from code.core.encode import encode_obs

    env_id = ENV_SOURCE.get(a.env, a.env)
    entry = spec_entry(env_id, a.split)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model, ck_args, sd = load_trained_model(ck, device=a.device)
    from code.checkpoint_io import infer_io_dims
    state_dim, action_dim = infer_io_dims(sd, ck_args)
    native = env_native = None
    env = CL.make_env(a.env, entry["path"])
    native = env.spec.obs_dim
    scale = STATE_SCALE.get(a.env, 1.0)
    ctx_len = int(getattr(model, "predict_context_len", 1) or 1)
    blk = int(getattr(model, "action_block", 1))

    from code.data import load_dataset
    fs = fullstate_path(env_id)
    data_path = fs or entry["path"]
    kwargs = {k: v for k, v in entry.items() if k not in ("env_id", "max_windows", "history_size", "goal_offset")}
    kwargs.update(path=data_path, history_size=1, goal_offset=a.goal_offset, max_windows=None, env_id=env_id)
    base = load_dataset(**kwargs)
    starts = np.asarray(base.legal_starts)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(starts), size=min(a.n_states, len(starts)), replace=False)
    items = [base[int(i)] for i in idx]
    acts_arr = np.asarray(base.actions).astype(np.float32)
    acts_arr = acts_arr.reshape(-1, acts_arr.shape[-1])
    act_rms = float(np.sqrt((acts_arr ** 2).mean()))
    print(f"env={a.env} states={len(items)} data={data_path} act_rms={act_rms:.3f} "
          f"ctx_len={ctx_len} blk={blk} state_dim={state_dim}", flush=True)

    cand, cand_names = candidate_bank(a.n_cand, a.budget, action_dim, act_rms, 123)
    cand = cand.to(a.device)
    recorded = []
    for i in idx:
        aw = acts_arr[starts[i]: starts[i] + a.budget]                       # (50, A_raw)
        aw = np.pad(aw, ((0, max(0, a.budget - len(aw))),
                         (0, max(0, action_dim - aw.shape[-1]))))            # (50, action_dim)
        recorded.append(aw)
    rec_t = torch.from_numpy(np.stack(recorded)).float().to(a.device)

    per_state, caf_all, tau_all, regret_all = [], [], [], []
    for si, it in enumerate(items):
        init = np.asarray(it["init_state"], dtype=np.float32)[:native] * scale
        goal = np.asarray(it["goal_state"], dtype=np.float32)[:native] * scale
        sim = recorded_sim_state(it)
        init_model = np.pad(init / scale, (0, max(state_dim - native, 0))).astype(np.float32)
        rec = recorded[si]
        bank = torch.cat([rec_t[si: si + 1], cand], 0)          # candidate 0 = recorded continuation
    nb = bank.shape[0]
    # ---- 1) real-environment execution of every candidate from the same restored state
    true_end = []
    for ci in range(nb):
        env.reset(seed=1000 + si)
        _set_env_state(env, init, sim_state=sim)
        end = init.copy()
        for t in range(a.budget):
            _, _, _, _ = env.step(np.clip(bank[ci, t].cpu().numpy(),
                                          -1, 1).astype(np.float32)[: env.spec.action_dim])
            if t == a.budget - 1:
                end = np.asarray(env.get_state(), dtype=np.float32)[:native]
        true_end.append(end * scale)
    true_end_t = torch.from_numpy(np.stack(true_end)).float().to(a.device)   # (nb, native)
    # candidate 0 (recorded continuation) lands on the dataset's goal state by replay fidelity
    cost_true = (true_end_t - true_end_t[0]).norm(dim=1)
    # ---- 2) model rollouts (batched over candidates)
    with torch.no_grad():
        e0 = encode_obs(model, torch.from_numpy(init_model).float().reshape(1, 1, -1).to(a.device),
                        action_dim, a.device)                # (D,)
        hist = e0.view(1, 1, -1).repeat_interleave(nb, dim=1)            # (nb, ctx_len, D)
        seq_p = F.pad(bank, (0, action_dim - bank.shape[-1]))            # (nb, T, A_model)
        z_end = []
        blk = getattr(model, "action_block", 1)
        ctx_len = int(getattr(model, "predict_context_len", 1) or 1)
        if blk > 1:
            for pos in range(seq_p.shape[1] // blk):
                a_win = seq_p[:, pos * blk: (pos + 1) * blk].reshape(nb, 1, blk * seq_p.shape[-1])
                z = model.predict(hist, a_win)[:, :, -1]                 # (nb, 1, D)
                z_end.append(z[:, 0])
                hist = torch.cat([hist[:, 1:], z[:, 0, None]], dim=1)
        else:
            for t in range(seq_p.shape[1]):
                z = model.predict(hist, seq_p[:, t: t + 1])              # (nb, 1, D)
                z_end.append(z[:, 0])
                hist = torch.cat([hist[:, 1:], z[:, 0]], dim=1)
        Zend = z_end[-1]                                     # (nb, D) predicted end latents
    # ---- 3) probe + fidelity metrics
    dZ = (Zend[:, None] - Zend[None, :]).reshape(-1, Zend.shape[-1])
    dx = torch.from_numpy((true_end_t[:, None] - true_end_t[None, :]).reshape(-1, native)).float().to(a.device)
    iu = torch.triu_indices(nb, nb, offset=1)
    Xp, Yp = dZ[iu[0] * nb + iu[1]], dx[iu[0] * nb + iu[1]]
    Wp = torch.linalg.solve(Xp.T @ Xp + 1e-2 * torch.eye(Xp.shape[1], device=a.device), Xp.T @ Yp)
    proj_end = Zend @ Wp                                     # (nb, native) predicted end states
    dp = (proj_end[:, None] - proj_end[None, :]).reshape(-1, native)
    num = (dp * dx).sum(1)
    den = (dp.norm(dim=1) * dx.norm(dim=1)).clamp_min(1e-9)
    caf = float((num / den).median().item())
    mag = float((dp.norm(dim=1).median() / dx.norm(dim=1).median()).item())
    cost_model = (proj_end - proj_end[0]).norm(dim=1)        # cost vs recorded continuation's end
    tau = float(np.corrcoef(cost_model.cpu().numpy(), cost_true.cpu().numpy())[0, 1])
    regret = float(cost_true[int(cost_model.argmin())] - cost_true.min())
    rec_rank = int((cost_true.argsort().argsort()[0]).item())
    per_state.append(dict(state=si, caf=caf, mag_ratio=mag, kendall_tau=tau,
                          regret=regret, recorded_rank=rec_rank))
    print(f"[p4] state {si}: CAF={caf:.3f} mag_ratio={mag:.2f} tau={tau:.3f} "
          f"regret={regret:.3f} recorded_rank={rec_rank}", flush=True)

    agg = {k: float(np.median(v)) for k, v in
           (("caf", caf_all), ("kendall_tau", tau_all), ("regret", regret_all)).__iter__()}
    agg["mag_ratio"] = float(np.median([r["mag_ratio"] for r in per_state]))
    out = Path(a.out) / Path(a.ckpt).parent.parent.name / Path(a.ckpt).parent.name
    out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(ckpt=a.ckpt, env=a.env, split=a.split, budget=a.budget,
                   n_states=a.n_states, n_candidates=nb, agg=agg, per_state=per_state),
              open(out / f"{a.env}_p4.json", "w"), indent=1)
    print("AGG", json.dumps(agg))


if __name__ == "__main__":
    main()
