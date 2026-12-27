import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analysis import compare, frame_metrics, read, reduce_sweeps, sensitivity
from explore import build

DATA = Path(__file__).resolve().parents[1] / "data"


def toy():
    return [dict(mode=i, score=int(i == 3), chosen=int(i == 2),
                 **{f"err_{k}": i*k for k in range(1, 7)}) for i in range(6)]


class Metrics(unittest.TestCase):
    def test_cumulative_horizons_and_ranking(self):
        row = frame_metrics(toy()[::-1])
        self.assertEqual(row["top_score"], 3)
        self.assertEqual((row["selected"], row["best"]), (2, 0))
        self.assertEqual([row[k] for k in ("l2_1s", "l2_2s", "ade", "fde", "avg_l2", "gap")],
                         [3, 5, 7, 12, 5, 7])

    def test_incomplete_and_corrupt_modes(self):
        for change in (dict(mode=2), dict(chosen=1), dict(err_3=-1), dict(score=np.nan)):
            block = toy()
            block[0].update(change)
            with self.assertRaises(ValueError):
                frame_metrics(block)
        with self.assertRaises(ValueError):
            frame_metrics(toy()[:-1])

    def test_missing_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "Both checkpoints"):
            compare([dict(scene="s", frame=1, model="official", **r) for r in toy()])

    def test_bad_sweep(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.jsonl"
            path.write_text(json.dumps(dict(frame=1, seed=2, branches={})))
            with self.assertRaisesRegex(ValueError, "Missing paired control"):
                reduce_sweeps([path], [dict(frame=i, scene="s") for i in (0, 1)])


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames, cls.stats = compare(read(DATA / "candidates.csv"))
        cls.speed = read(DATA / "speed.csv")

    def test_selection_gap(self):
        self.assertEqual(len(self.frames), 138)
        self.assertTrue(all(r["selected"] == r["top_score"] for r in self.frames))
        for model, selected, best, hits in (("official", .96198946, .48396765, 42),
                                            ("finetuned", .97551521, .47585177, 40)):
            r, = [r for r in self.stats if r["scene"] == "all" and r["model"] == model]
            self.assertAlmostEqual(r["ade"], selected)
            self.assertAlmostEqual(r["min_ade"], best)
            self.assertAlmostEqual(r["gap"], r["ade"]-r["min_ade"])
            self.assertEqual(r["best_selected"], hits)

    def test_two_seeds_same_frames(self):
        summary = sensitivity(self.speed, self.frames)
        sets = []
        for seed, switches in [("20261102", 20), ("42", 18)]:
            block = {r["case"]: r for r in summary if r["scene"] == "all" and r["seed"] == seed}
            row = block["cache+2"]
            self.assertEqual((row["n"], row["over_1m"], row["switches"], row["both"]),
                             (67, 30, switches, switches))
            for control in ("repeat", "label+2"):
                self.assertLess(block[control]["max_m"], .018)
                self.assertEqual(block[control]["switches"], 0)
            sets.append({r["frame"] for r in self.speed if r["seed"] == seed
                         and r["case"] == "cache+2" and float(r["end_m"]) > 1})
        self.assertEqual(len(sets[0] & sets[1]), 24)

    def test_reject_unpaired_or_corrupt_observations(self):
        for diff in (dict(frame=0), dict(base_mode=7), dict(anchor_mps=123),
                     dict(mean_m="nan"), dict(end_m=999)):
            with self.assertRaises(ValueError):
                sensitivity([{**self.speed[0], **diff}, *self.speed[1:]], self.frames)
        with self.assertRaises(ValueError):
            sensitivity(self.speed[1:], self.frames)

    def test_training_log(self):
        rows = read(DATA / "training.csv")
        self.assertEqual([int(r["step"]) for r in rows], list(range(1, 970)))
        self.assertTrue(all(r["updated"] == "True" for r in rows))
        means = [np.mean([float(r["loss"]) for r in rows if int(r["epoch"]) == i]) for i in (1, 2, 3)]
        np.testing.assert_allclose(means, [2.136066, 1.992947, 1.924791], atol=1e-6)

    def test_viewer(self):
        with tempfile.TemporaryDirectory() as tmp:
            build(DATA, Path(tmp))
            page = (Path(tmp) / "explorer.html").read_text(encoding="utf8")
            data = json.loads(page.split("const data=")[1].splitlines()[0])
            self.assertEqual(len(data), 69)
            self.assertFalse(data["40"]["probes"])
            self.assertEqual(data["10"]["finetuned"]["best"], 1)
            self.assertEqual(data["21"]["probes"]["42"]["cache+2"][-2:], [1, 4])
