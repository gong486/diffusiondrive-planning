"""Replay a validation scene once. Only the unmodified branch advances history."""
import argparse
import json
import os
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=20261102)
    args = parser.parse_args()
    os.environ["DIFFUSIONDRIVE_ROOT"] = str(args.repo.resolve())
    checkpoint, out = args.checkpoint.resolve(), args.out.resolve()
    out.parent.mkdir(exist_ok=True, parents=True)
    from runtime import (capture_history, restore_history, seed_all, reset_history,
                         torch, build_dataset, make_model, get_batch)

    seed_all(args.seed)
    model, cfg = make_model(checkpoint)
    dataset = build_dataset(cfg.data.val)
    queue = model.head.motion_plan_head.instance_queue

    @torch.no_grad()
    def forward(i, delta=0., label=False):
        batch = get_batch(dataset, i)
        if label:
            batch["ego_status"] = batch["ego_status"].clone()
            batch["ego_status"][0, 6] += delta
        elif delta:
            queue.prev_ego_status = queue.prev_ego_status.clone()
            queue.prev_ego_status[0, 0, 6] += delta
        seed_all(args.seed + i)
        pred = model(**batch)[0]["img_bbox"]
        command = int(np.argmax(dataset.data_infos[i]["gt_ego_fut_cmd"]))
        candidates = pred["planning"][command].cpu().numpy()
        xy = pred["final_planning"].cpu().numpy()
        distances = np.square(candidates - xy).sum(axis=(1, 2))
        if distances.min() > 1e-6 or not np.isfinite(distances).all():
            raise ValueError(f"Cannot identify selected trajectory in frame {i}")
        return dict(mode=int(distances.argmin()), trajectory=xy.tolist(),
                    anchor=float(queue.ego_anchor_queue[-1][0, 0, 9]))

    previous = None
    cases = [("repeat", 0.), ("label+2", 2.), ("cache-2", -2.), ("cache-1", -1.),
             ("cache+1", 1.), ("cache+2", 2.)]
    count = 0
    with out.open("x", encoding="utf8") as f:
        for i in range(min(args.limit or len(dataset), len(dataset))):
            info = dataset.data_infos[i]
            if previous != info["scene_token"]:
                reset_history(model)
            previous = info["scene_token"]
            if queue.prev_ego_status is None or not np.all(info["gt_ego_fut_masks"]):
                forward(i)
                continue

            speed = float(queue.prev_ego_status[0, 0, 6])
            history = capture_history(model)
            base = forward(i)
            continuation = capture_history(model)
            if abs(base["anchor"] - speed) > 1e-4:
                raise ValueError(f"History masked in frame {i}")
            branches = {"base": base}
            for key, delta in cases:
                restore_history(model, history)
                label = key.startswith("label")
                row = forward(i, delta, label)
                expected = speed if label else speed + delta
                if abs(row["anchor"] - expected) > .005:
                    raise ValueError(f"Speed not applied: {i} / {key}")
                branches[key] = row
            restore_history(model, continuation)
            record = dict(frame=i, seed=args.seed+i, cached=speed, branches=branches)
            f.write(json.dumps(record, allow_nan=False) + "\n")
            f.flush()
            count += 1
            print(f"frame {i}: {count} paired cases", flush=True)


if __name__ == "__main__":
    main()
