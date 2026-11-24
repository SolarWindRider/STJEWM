"""Training specs of the v4 redo (2026-11-25): the ten oodc_5m splits with every environment capped at
100,000 windows per epoch instead of 2,000 (oodc_*) / 10,000 (cross_benchmark_*, generalist).

Why: the checkpoints audited on 2026-11-24 saw each window of these small sets dozens of times
(5,000 steps x batch 32 over 10k-160k windows) while still being under-trained in optimizer steps.
The v4 budget is counted in optimizer steps at batch 128, so each environment needs a window pool
large enough not to be memorised, and equal across environments so no environment dominates.

Two variants that differ only in the supervised context:
    configs/v4     history_size 1   (the protocol of the previous generation)
    configs/v4_h3  history_size 3   (three frames of context per window; meaningful only since the
                                    2026-11-24 fix of the prediction-target alignment)
Environment lists and goal_offset are unchanged. Usage:
    python -m code.scripts.make_v4_configs
"""
import json
from pathlib import Path

SRC, CAP = Path("configs/oodc_5m"), 100_000
VARIANTS = {"v4": 1, "v4_h3": 3}


def main():
    for name, history in VARIANTS.items():
        dst = Path("configs") / name
        dst.mkdir(parents=True, exist_ok=True)
        for src in sorted(SRC.glob("*.json")):
            raw = json.loads(src.read_text())
            specs = raw["specs"] if isinstance(raw, dict) else raw
            for entry in specs:
                entry["max_windows"] = CAP
                entry["history_size"] = history
            if isinstance(raw, dict):
                raw["_window_cap"], raw["_history_size"] = CAP, history
            (dst / src.name).write_text(json.dumps(raw, indent=1) + "\n")
        print(f"{name}: {len(list(SRC.glob('*.json')))} splits, max_windows={CAP}, history_size={history}")


if __name__ == "__main__":
    main()
