"""Export trajectories, all planning candidates and upstream metrics."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', choices=['official', 'finetuned'], required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit must be non-negative")
    os.environ["DIFFUSIONDRIVE_ROOT"] = str(args.repo.resolve())
    args.checkpoint = args.checkpoint.resolve()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    from runtime import build_dataset, cpu_tree, get_batch, make_model, reset_history, seed_all, torch
    seed_all(20261102)
    model, cfg = make_model(args.checkpoint)
    dataset = build_dataset(cfg.data.val)
    from projects.mmdet3d_plugin.datasets.evaluation.planning.planning_eval import PlanningMetric
    metric = PlanningMetric()
    results = []
    rows = []
    scene_previous = None
    start = time.monotonic()
    for index in range(min(args.limit, len(dataset)) if args.limit else len(dataset)):
        info = dataset.data_infos[index]
        if info['scene_token'] != scene_previous:
            reset_history(model)
        scene_previous = info['scene_token']
        seed_all(20261102 + index)
        batch = get_batch(dataset, index)
        with torch.no_grad():
            result = model(**batch)[0]
        result = cpu_tree(result)
        results.append(result)
        pred = result['img_bbox']['final_planning']
        gt = np.asarray(info['gt_ego_fut_trajs']).cumsum(axis=0)
        mask = np.asarray(info['gt_ego_fut_masks'])
        command = int(np.argmax(info['gt_ego_fut_cmd']))
        modes = result['img_bbox']['planning'][command].numpy()
        pairwise = np.linalg.norm(modes[:, None] - modes[None, :], axis=-1).mean(axis=-1)
        diversity = float(pairwise[np.triu_indices(len(modes), 1)].mean())
        row = {'index': index, 'token': info['token'], 'scene_token': info['scene_token'],
               'complete_future': bool(mask.all()), 'command': command,
               'trajectory': pred.numpy().tolist(), 'gt': gt.tolist(), 'mask': mask.tolist(),
               'ade': float(np.linalg.norm(pred.numpy() - gt, axis=-1)[mask.astype(bool)].mean()) if mask.any() else None,
               'mode_diversity_mean_pair_distance_m': diversity}
        if mask.all():
            ann = dataset.get_ann_info(index)
            boxes = [torch.as_tensor(value, dtype=torch.float32)[None] for value in ann['fut_boxes']]
            gt_tensor = torch.tensor(gt, dtype=torch.float32)[None]
            mask_tensor = torch.ones((1, 6, 2), dtype=torch.float32)
            metric.update(pred.clone()[None], gt_tensor.clone(), mask_tensor, boxes)
        rows.append(row)
        if index == 0 or (index + 1) % 10 == 0:
            print(args.name, index + 1, '/', len(dataset), 'seconds', round(time.monotonic() - start, 1), flush=True)
    if not any(r["complete_future"] for r in rows):
        raise ValueError("No complete future horizon")
    values = metric.compute()
    summary = {'name': args.name, 'frames': len(results), 'complete_future_frames': int(metric.total),
               'elapsed_seconds': time.monotonic() - start, 'gpu_peak_MiB': torch.cuda.max_memory_allocated() / 1024**2,
               'raw_timestep_metrics': {key: value.tolist() for key, value in values.items()},
               'aggregation': 'upstream cumulative mean over 0.5s steps; report 1/2/3s and their mean',
               'mode_diversity_mean_m': float(np.mean([row['mode_diversity_mean_pair_distance_m'] for row in rows if row['complete_future']]))}
    summary['reported_metrics'] = {}
    for key, value in values.items():
        cumulative = value.cumsum(0) / torch.arange(1, 7)
        selected = cumulative[[1, 3, 5]]
        summary['reported_metrics'][key] = {'1s': float(selected[0]), '2s': float(selected[1]), '3s': float(selected[2]), 'avg': float(selected.mean())}
    (output / f'{args.name}_metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (output / f'{args.name}_trajectories.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    torch.save(results, output / f'{args.name}_predictions.pt')
    print('PREDICTION_COMPLETE', json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
