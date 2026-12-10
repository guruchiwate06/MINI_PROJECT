"""Synthetic controls for the Rail-VIVID V2 ladder."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from run_track_ot_v2 import BASELINE, evaluate, np, pd, paired_primary, spatial_scores
from v2_models import fit_stack, fit_tcn, inner_partitions, predict_tcn, spatial_pairs


def cohort():
    sites = pd.DataFrame({"id": [1, 2, 3, 4], "chainage_m": [100, 200, 300, 400]})
    frame = pd.DataFrame([
        dict(run_id=run, chainage_m=site + offset, support_min_m=site + offset - 3,
             support_max_m=site + offset + 3, label=label, site_id=i,
             partition="train", eligible_supervised=label >= 0)
        for run in ("a", "b", "c", "d")
        for i, site in zip(sites.id, sites.chainage_m)
        for offset, label in ((-24, 0), (-8, -1), (-4, 1), (4, 1), (8, -1), (24, 0))
    ])
    return frame, sites


class V2Controls(unittest.TestCase):
    def test_inner_runs_and_sites_are_disjoint_and_stack_excludes_missing(self):
        frame, sites = cohort()
        all_pred = []
        for fit, pred in inner_partitions(frame, sites):
            self.assertFalse(set(frame.run_id.iloc[fit]) & set(frame.run_id.iloc[pred]))
            self.assertFalse(set(frame.site_id.iloc[fit]) & set(frame.site_id.iloc[pred]))
            all_pred.extend(pred)
        self.assertEqual(len(all_pred), len(set(all_pred)))
        scores = np.random.default_rng(7).random((len(frame), 2))
        scores[0] = np.nan
        model, count = fit_stack(frame, scores)
        self.assertEqual(count, int(frame.eligible_supervised.sum()) - 1)
        self.assertEqual(model.predict_proba(scores[1:2]).shape, (1, 2))
        with self.assertRaises(ValueError):
            list(inner_partitions(frame.assign(partition="validation"), sites))
        with self.assertRaises(ValueError):
            fit_stack(frame.assign(partition="validation"), scores)

    def test_operational_pairs_and_checkpoint_resume(self):
        import torch

        torch.set_num_threads(1)
        frame, sites = cohort()
        near, far = spatial_pairs(frame, sites, 7)
        self.assertEqual(len(near), 16)
        self.assertTrue(frame.label.loc[near].eq(1).all())
        self.assertTrue(frame.label.loc[far].eq(-1).all())
        self.assertEqual(frame.run_id.loc[near].tolist(), frame.run_id.loc[far].tolist())
        wave = np.random.default_rng(10).normal(size=(len(frame), 2, 32)).astype("float32")
        settings = dict(epochs=1, learning_rate=.001, batch_size=16, margin=.5, ranking_weight=.25)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "checkpoint.pt"
            args = (frame, wave, sites, 42, "local_rank", settings, "cpu", path, {"tag": "synthetic"})
            model, mean, scale, metadata = fit_tcn(*args)
            resumed, resumed_mean, resumed_scale, _ = fit_tcn(*args)
            original, _ = predict_tcn(model, mean, scale, wave, "cpu")
            replay, _ = predict_tcn(resumed, resumed_mean, resumed_scale, wave, "cpu")
            np.testing.assert_array_equal(original, replay)
            self.assertGreater(metadata["parameters"], 0)
            with self.assertRaises(ValueError):
                fit_tcn(*args[:-1], {"tag": "changed"})

    def test_processors_ignore_labels_and_do_not_cross_gaps(self):
        chainage = np.asarray([2.5, 7.5, 12.5, 102.5, 107.5, 112.5])
        frame = pd.DataFrame(dict(run_id="a", segment=[0, 1, 2, 20, 21, 22], chainage_m=chainage,
                                  support_min_m=chainage - 2.5, support_max_m=chainage + 2.5,
                                  probability=[0., 0., 0., 1., 1., 1.], label=0, site_id=1))
        for arm in ("local_mean", "moving_average", "smooth_then_local", "local_then_smooth",
                    "contrast_only", "parallel", "multiscale", "prominence"):
            base = spatial_scores(frame, ["a"], arm).probability
            changed = spatial_scores(frame.assign(label=1, site_id=2), ["a"], arm).probability
            np.testing.assert_array_equal(base, changed)
            self.assertTrue(base.iloc[:3].eq(0).all())

    def test_end_to_end_matched_referrals_prefer_same_sites_for_both_selectors(self):
        points = np.arange(2.5, 90, 5)
        frame = pd.DataFrame(dict(run_id="a", chainage_m=points, support_min_m=points - 2.5,
                                  support_max_m=points + 2.5, label=np.where(points == 32.5, 1, 0)))
        sites = pd.DataFrame(dict(id=[1], chainage_m=[32.5]))
        probability = np.where(points == 32.5, 1., 0.)
        arms = {BASELINE: (probability, "mean"), "other": (probability.copy(), "mean")}
        rows, hits, windows, _ = evaluate(1, 42, "validation", frame, sites, arms, {})
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["matches"] == 1 and row["referrals"] == 3 for row in rows))
        self.assertTrue(all(row["average_precision"] == 1 for row in windows))
        pair = paired_primary(pd.DataFrame(hits), BASELINE)
        self.assertEqual(int(pair.both.sum()), 4)


if __name__ == "__main__":
    unittest.main()
