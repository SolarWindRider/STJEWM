"""Regressions for code.checkpoint_io: input-dim inference and the strict weight loader.

`event_align.build_model(..., state_dict=...)` only reads a state dict to infer the architecture;
two published incidents (M4 transient 2026-10-02, latent QA 2026-11-25) scored random networks by
skipping the load. These tests pin the loader: loaded weights must equal the checkpoint's, and a
freshly initialised model must differ from them.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, "/home/lx/snn")

from code.checkpoint_io import infer_io_dims, load_trained_model
from code.scripts.event_align import build_model


class LoadTrainedModelTests(unittest.TestCase):
    def _ckpt(self, d, model_kind="gru_baseline", state_dim=6, action_dim=2):
        args = {"model": model_kind, "hidden_dim": 32, "gru_layers": 1}
        model = build_model(model_kind, state_dim, action_dim, args)
        ck = {"model": {f"_orig_mod.{k}": v for k, v in model.state_dict().items()}, "args": args}
        path = Path(d) / "final.pt"
        torch.save(ck, path)
        return path, model

    def test_loaded_weights_equal_the_checkpoint_and_differ_from_a_fresh_init(self):
        with tempfile.TemporaryDirectory() as d:
            path, src = self._ckpt(d)
            model, args, _ = load_trained_model(torch.load(path, weights_only=False))
            fresh = build_model(args["model"], 6, 2, args)          # never given the checkpoint
            saved = dict(src.named_parameters())
            self.assertEqual(set(saved), {n for n, _ in model.named_parameters()})
            fresh_p = dict(fresh.named_parameters())
            n_same_as_fresh = sum(torch.equal(p, fresh_p[n]) for n, p in model.named_parameters())
            self.assertLess(n_same_as_fresh, len(saved), "the loader returned a freshly initialised model")
            for name, p in model.named_parameters():
                self.assertTrue(torch.equal(saved[name], p), f"{name} was not loaded strictly")

    def test_compile_prefixes_and_architecture_are_inferred_from_the_state_dict(self):
        with tempfile.TemporaryDirectory() as d:
            path, _ = self._ckpt(d, state_dim=9, action_dim=3)
            ck = torch.load(path, weights_only=False)
            sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
            self.assertEqual(infer_io_dims(sd, ck["args"]), (9, 3))
            model, _, _ = load_trained_model(ck)
            self.assertEqual(next(model.parameters()).shape,
                             next(iter(ck["model"].values())).shape)

    def test_lewm_action_block_gives_the_raw_action_dim(self):
        args = {"model": "lewm_baseline", "lewm_stride": 5, "pad_obs_to": 128}
        self.assertEqual(infer_io_dims({"action_encoder.embed.0.weight": torch.zeros(16, 10)}, args), (128, 2))
        sd = {"action_encoder.embed.0.weight": torch.zeros(16, 10), "state_encoder.0.weight": torch.zeros(16, 128)}
        self.assertEqual(infer_io_dims(sd, {"model": "lewm_baseline", "lewm_stride": 5}), (128, 2))
        with self.assertRaises(ValueError):                     # LeWM without a block key is not inferable
            infer_io_dims({"state_encoder.0.weight": torch.zeros(16, 128)}, args)


if __name__ == "__main__":
    unittest.main()
