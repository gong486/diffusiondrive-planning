"""Reduce the two archived validation runs to per-candidate errors and scores."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_predictions(path):
    import torch
    from numpy.lib import NumpyVersion
    if NumpyVersion(np.__version__) >= "2.0.0":
        from numpy._core.multiarray import _reconstruct
    else:
        from numpy.core.multiarray import _reconstruct
    types = [type(np.dtype(t)) for t in (np.float32, np.int64, np.int32, np.bool_, np.float64, np.float16)]
    allowed = [np.ndarray, np.dtype, _reconstruct,
               (_reconstruct, "numpy.core.multiarray._reconstruct"), *types]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def candidates(frame, result, name, scene):
    item = result["img_bbox"]
    cmd = frame["command"]
    tracks = item["planning"][cmd].numpy().astype(float)
    scores = item["planning_score"][cmd].numpy().astype(float)
    final = item["final_planning"].numpy()
    if tracks.shape != (6, 6, 2) or scores.shape != (6,):
        raise ValueError("Expected six trajectories with six time steps each")
    np.testing.assert_allclose(final, frame["trajectory"], atol=1e-6)
    # The collision re-scoring step may change the decoder's choice.
    matches = np.all(np.isclose(tracks, final, rtol=0, atol=1e-6), axis=(1, 2))
    if matches.sum() != 1:
        raise ValueError("Cannot uniquely identify the final trajectory")
    selected = int(matches.argmax())
    errors = np.linalg.norm(tracks - np.asarray(frame["gt"]), axis=-1)
    np.testing.assert_allclose(errors[selected].mean(), frame["ade"], atol=1e-5)
    for j in range(6):
        yield dict(model=name, scene=scene, frame=frame["index"], mode=j,
                   score=round(float(scores[j]), 9), chosen=int(j == selected),
                   end_dx=round(float(tracks[j, -1, 0] - frame["gt"][-1][0]), 8),
                   end_dy=round(float(tracks[j, -1, 1] - frame["gt"][-1][1]), 8),
                   **{f"err_{i+1}": round(float(e), 8) for i, e in enumerate(errors[j])})


def extract(root, out, predictions_only=False, scene_file=None):
    out.mkdir(parents=True, exist_ok=True)
    scenes = {r["token"]: r["name"] for r in read(scene_file or root / "scenes.json")}
    rows, expected = [], []
    for name in ("official", "finetuned"):
        pred = load_predictions(root / f"{name}_predictions.pt")
        frames = read(root / f"{name}_trajectories.json")
        meta = read(root / f"{name}_metrics.json")
        if (len(pred) != len(frames) or len(frames) != meta["frames"]
                or (name == "finetuned" and len(frames) != len(expected))):
            raise ValueError("Frame count mismatch")
        errors = []
        for i, (frame, result) in enumerate(zip(frames, pred)):
            key = [frame[k] for k in ("index", "token", "scene_token", "mask", "gt", "command")]
            if name == "official":
                expected.append(key)
            if i != frame["index"] or key != expected[i]:
                raise ValueError(f"Unpaired validation data at frame {i}")
            if bool(all(frame["mask"])) != frame["complete_future"]:
                raise ValueError("Incorrect future mask")
            if frame["complete_future"]:
                errors.append(np.linalg.norm(np.subtract(frame["trajectory"], frame["gt"]), axis=1))
                rows.extend(candidates(frame, result, name, scenes[frame["scene_token"]]))
        if len(errors) != meta["complete_future_frames"]:
            raise ValueError("Incomplete validation")
        np.testing.assert_allclose(np.mean(errors, axis=0), meta["raw_timestep_metrics"]["L2"], atol=1e-5)
    write(out / "candidates.csv", rows)
    if predictions_only:
        print(f"Exported {len(rows)} candidate records")
        return
    logs = [json.loads(line) for line in (root / "training_log.jsonl").read_text().splitlines()]
    if sum(r["updated"] for r in logs) != read(root / "training_summary.json")["optimizer_updates"]:
        raise ValueError("Optimizer update count mismatch")
    write(out / "training.csv", [{k: r[k] for k in ("step", "epoch", "loss", "lr", "grad_norm", "updated")}
                                 for r in logs])
    example = read(root / "ego_perturbation.json")
    ref = example["cases"]["baseline"]["trajectory"]
    cases = []
    for key, row in example["cases"].items():
        dist = np.linalg.norm(np.subtract(row["trajectory"], ref), axis=1)
        np.testing.assert_allclose(dist[-1], row["endpoint_displacement_m"], atol=1e-5)
        cases.append(dict(frame=example["index"], case=key, mode=row["selected_mode"],
                          anchor_mps=row["used_ego_anchor_vy_mps"], mean_m=dist.mean(), end_m=dist[-1]))
    write(out / "official_example.csv", cases)
    print(f"Exported {len(rows)} candidate records, {len(logs)} steps and {len(cases)} reference cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/data"))
    parser.add_argument("--predictions-only", action="store_true")
    parser.add_argument("--scenes", type=Path, help="Path to the mini split's scene.json")
    args = parser.parse_args()
    extract(args.results, args.out, args.predictions_only, args.scenes)
