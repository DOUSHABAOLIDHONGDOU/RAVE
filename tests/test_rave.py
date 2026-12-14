"""Paper equations and post-tool scheduling, without loading a checkpoint."""
import sys
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("RAVE controller tests require PyTorch") from exc

from rave import attention_backend, server


class TestRave(unittest.TestCase):
    def setUp(self):
        self.positions = {"I0": [0], "V1": [1, 2], "V2": [3, 4, 5]}
        self.features = {
            "I0": torch.tensor([[0., 1.]]),
            "V1": torch.tensor([[-1., 0.], [-0.8, 0.6]]),
            "V2": torch.eye(3, 2),
        }
        self.attention = torch.tensor([
            [0.01, 0.09, 0.10, 0.55, 0.05, 0.04, 0.16],
            [0.09, 0.11, 0.05, 0.05, 0.15, 0.00, 0.55],
        ])

    def test_mean_update_matches_equations(self):
        out, info, _ = server.redistribute_attention(
            self.attention, self.features, self.positions, "V2", None
        )
        # Latest mean = (.30, .10, .02); the sole interior rank sets tau=.10.
        # FPS picks (-1,0) first, reducing the third distance from 1.8 to .2.
        d = torch.tensor([1., 2., 0.2])
        s = torch.tensor([0.95, 0.90, 0.925])
        w = (s * (d.mean() / s.mean()) + d) / torch.tensor([1., 2., 2.])
        expected = self.attention.mean(0)
        expected[3] = 0.10
        expected[:3] += 0.20 * w / w.sum()
        torch.testing.assert_close(out.mean(0), expected)
        torch.testing.assert_close(out[:, 4:], self.attention[:, 4:])
        torch.testing.assert_close(out[:, :6].sum(1), self.attention[:, :6].sum(1))
        self.assertTrue((out >= 0).all())
        self.assertAlmostEqual(info["adaptive_gamma"], (3.2 / 2.775), places=6)
        self.assertEqual(info["selected_latest_tokens"], 1)

    def test_smoothed_knee_uses_original_value(self):
        # Without smoothing the peak is at rank 4 or 5, not 6.
        values = torch.tensor([.75, .13, .38, .37, .56, 1., 0., .03, .17, .19])
        status, plan = server._curvature_plan(values)
        self.assertEqual(status, "planned")
        self.assertEqual(plan["knee_rank_one_indexed"], 6)
        self.assertAlmostEqual(plan["tau"].item(), .19)
        self.assertEqual(plan["selected_key"], (0, 2, 3, 4, 5))

    def test_constant_mean_does_not_trigger_independent_caps(self):
        self.attention[:, 3:6] = torch.tensor([[.25, .125, 0.], [0., .125, .25]])
        out, info, _ = server.redistribute_attention(
            self.attention, self.features, self.positions, "V2", None
        )
        self.assertTrue(torch.equal(out, self.attention))
        self.assertFalse(info["applied"])

    def test_full_fps_and_capped_ablation(self):
        gen = torch.Generator().manual_seed(4)
        features = {"I0": torch.randn(109, 8, generator=gen), "V1": torch.eye(8)}
        geometry = server.GreedyGeometry(features, ["I0"], "V1", None)
        full = geometry.resolve((1, 3))
        self.assertEqual(full.selections, 109)
        self.assertIs(full, geometry.resolve((1, 3)))
        nearest = 1 - (geometry.historical @ features["V1"][[1, 3]].T).amax(1)
        expected = torch.empty_like(nearest)
        for _ in range(109):
            j = int(nearest.argmax())
            expected[j] = nearest[j]
            nearest[j] = -1
            nearest = torch.minimum(nearest, 1 - geometry.historical @ geometry.historical[j])
        torch.testing.assert_close(full.distances, expected)
        partial = server.GreedyGeometry(features, ["I0"], "V1", 3).resolve((1, 3))
        self.assertEqual(partial.selections, 3)
        self.assertFalse(torch.allclose(full.distances, partial.distances))

    def test_defaults_and_window_reset(self):
        with patch.object(sys, "argv", ["server.py", "--self-test"]):
            args, _ = server.parse_wrapper_args()
            self.assertIsNone(args.greedy_budget)
            self.assertEqual(attention_backend.parse_args().controlled_tokens, 32)
        controller = server.RaveController()
        self.assertEqual(controller.layer_number, 14)
        layout = attention_backend.VisualLayout(self.positions, "V2", True, 3)
        controller.arm(7, layout, 28)
        controller.visual_features = self.features
        logits = self.attention.log()[None, :, None, :]
        for i in range(33):
            out = controller.maybe_adjust(layer_index=13, raw_scores=logits,
                                          attention_mask=None, is_generation_start=i == 0)
            self.assertEqual(out is not None, i < 32)
        self.assertEqual(controller.steps_adjusted, 32)
        controller.arm(7, layout, 28)
        self.assertEqual(controller.steps_seen, 0)
        self.assertIsNone(controller.greedy_geometry)
