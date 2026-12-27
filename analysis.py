"""Reconstruct the planning metrics and the paired speed interventions on CPU."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from extract import write

CONDITIONS = {"repeat": 0, "label+2": 0, "cache-2": -2, "cache-1": -1,
              "cache+1": 1, "cache+2": 2}


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def groups(rows, *fields):
    blocks = defaultdict(list)
    for row in rows:
        blocks[tuple(row[k] for k in fields)].append(row)
    return blocks


def frame_metrics(block):
    ordered = sorted(block, key=lambda r: int(r["mode"]))
    if [int(r["mode"]) for r in ordered] != list(range(6)):
        raise ValueError("Missing or duplicate trajectory mode")
    errors = np.array([[r[f"err_{t}"] for t in range(1, 7)] for r in ordered], float)
    scores = np.array([r["score"] for r in ordered], float)
    if not np.isfinite(scores).all() or not np.isfinite(errors).all() or errors.min() < 0:
        raise ValueError("Invalid trajectory data")
    chosen = [int(r["chosen"]) for r in ordered]
    if sorted(chosen) != [0, 0, 0, 0, 0, 1]:
        raise ValueError("Expected one selected trajectory")
    selected = chosen.index(1)
    ade = errors.mean(axis=1)
    best = int(ade.argmin())
    horizons = np.cumsum(errors[selected])[[1, 3, 5]] / [2, 4, 6]
    return dict(selected=selected, top_score=int(scores.argmax()), best=best,
                ade=ade[selected], min_ade=ade[best],
                gap=ade[selected]-ade[best], fde=errors[selected, -1],
                l2_1s=horizons[0], l2_2s=horizons[1], avg_l2=horizons.mean())


def compare(rows):
    if not rows:
        raise ValueError("No candidate records")
    records = []
    for (scene, frame), block in groups(rows, "scene", "frame").items():
        by_model = groups(block, "model")
        if set(by_model) != {("official",), ("finetuned",)}:
            raise ValueError("Both checkpoints are required on every frame")
        for (model,), candidates in by_model.items():
            records.append(dict(scene=scene, frame=int(frame), model=model, **frame_metrics(candidates)))
    summaries = []
    for label in ["all", *sorted({r["scene"] for r in records})]:
        subset = [r for r in records if label == "all" or label == r["scene"]]
        for (name,), group in groups(subset, "model").items():
            stats = {k: np.mean([r[k] for r in group])
                     for k in ("ade", "min_ade", "gap", "fde", "l2_1s", "l2_2s", "avg_l2")}
            summaries.append(dict(scene=label, model=name, n=len(group),
                                  best_selected=sum(r["gap"] < 1e-7 for r in group), **stats))
    return records, summaries


def trajectory(row):
    xy = np.asarray(row["trajectory"], float)
    if xy.shape != (6, 2) or not np.isfinite(xy).all() or row["mode"] not in range(6):
        raise ValueError("Bad trajectory or mode")
    return xy


def reduce_sweeps(paths, frames):
    scene_for = {r["frame"]: r["scene"] for r in frames}
    first = {min(i for i in scene_for if scene_for[i] == s) for s in set(scene_for.values())}
    expected = set(scene_for) - first
    seen = set()
    rows = []
    for path in paths:
        run = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        seeds = {x["seed"]-x["frame"] for x in run}
        if len(seeds) != 1 or seeds & seen:
            raise ValueError("Expected one distinct seed per file")
        seen.update(seeds)
        if [x["frame"] for x in run] != sorted(expected):
            raise ValueError("Incomplete or misaligned sweep")
        for x in run:
            frame, branches = x["frame"], x["branches"]
            if set(branches) != {"base", *CONDITIONS}:
                raise ValueError("Missing paired control")
            base = branches["base"]
            for case, offset in {"base": 0, **CONDITIONS}.items():
                b = branches[case]
                if not np.isclose(b["anchor"], x["cached"] + offset, atol=.005, rtol=0):
                    raise ValueError("Anchor did not receive expected speed")
                if case == "base":
                    continue
                delta = trajectory(b) - trajectory(base)
                dist = np.linalg.norm(delta, axis=1)
                rows.append(dict(seed=x["seed"]-frame, scene=scene_for[frame], frame=frame,
                                 case=case, cached_mps=x["cached"], anchor_mps=b["anchor"],
                                 base_mode=base["mode"], mode=b["mode"], mean_m=dist.mean(),
                                 end_m=dist[-1], dx_m=delta[-1, 0], dy_m=delta[-1, 1]))
    return rows


def sensitivity(rows, frames):
    if not rows:
        raise ValueError("No paired interventions")
    expected = {(r["scene"], r["frame"]) for r in frames}
    for scene in {s for s, _ in expected}:
        expected.remove(min(pair for pair in expected if pair[0] == scene))
    for (seed,), run in groups(rows, "seed").items():
        cases = groups(run, "case")
        if {k for k, in cases} != set(CONDITIONS):
            raise ValueError("Missing sweep arm")
        for (case,), block in cases.items():
            if len(block) != len(expected) or {(r["scene"], int(r["frame"])) for r in block} != expected:
                raise ValueError(f"Unpaired rows for {seed}/{case}")
        for (_, frame), block in groups(run, "scene", "frame").items():
            if len({(r["base_mode"], r["cached_mps"]) for r in block}) != 1:
                raise ValueError(f"Mixed baselines at {frame}")
            for r in block:
                target = float(r["cached_mps"]) + CONDITIONS[r["case"]]
                if not np.isfinite(target) or not np.isclose(target, float(r["anchor_mps"]), rtol=0, atol=.005):
                    raise ValueError("Invalid anchor speed")
                if any(int(r[k]) not in range(6) for k in ("mode", "base_mode")):
                    raise ValueError("Invalid mode index")
                if not np.isfinite(float(r["mean_m"])) or float(r["mean_m"]) < 0:
                    raise ValueError("Invalid mean displacement")
                distance = np.hypot(float(r["dx_m"]), float(r["dy_m"]))
                if not np.isfinite(distance) or not np.isclose(distance, float(r["end_m"]), atol=1e-6):
                    raise ValueError("Inconsistent displacement")
    summary = []
    for label in ["all", *sorted({r["scene"] for r in rows})]:
        part = [r for r in rows if label == "all" or r["scene"] == label]
        for (seed, case), block in groups(part, "seed", "case").items():
            x = np.asarray([r["end_m"] for r in block], float)
            switched = np.array([r["base_mode"] != r["mode"] for r in block])
            summary.append(dict(seed=seed, scene=label, case=case, n=len(x),
                                median_m=np.median(x), p90_m=np.percentile(x, 90), max_m=x.max(),
                                over_1m=int((x > 1).sum()), switches=int(switched.sum()),
                                both=int(((x > 1) & switched).sum()),
                                negative_speed=sum(float(r["anchor_mps"]) < 0 for r in block)))
    return summary


def run(data, out, sweeps=None):
    frames, metrics = compare(read(data / "candidates.csv"))
    speed = reduce_sweeps(sweeps, frames) if sweeps else read(data / "speed.csv")
    summary = sensitivity(speed, frames)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "frames.csv", frames)
    write(out / "metrics.csv", metrics)
    write(out / "sensitivity.csv", summary)
    if sweeps:
        write(out / "speed.csv", speed)
    return frames, metrics, speed, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--sweeps", nargs="+", type=Path)
    args = parser.parse_args()
    run(args.data, args.out, args.sweeps)
    print(f"Tables saved to {args.out}")
