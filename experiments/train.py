"""Fine-tune the joint motion and planning head in temporal order."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0:
        parser.error("epochs and learning rate must be positive")
    if args.limit < 0:
        parser.error("limit must be non-negative")
    os.environ["DIFFUSIONDRIVE_ROOT"] = str(args.repo.resolve())
    args.checkpoint = args.checkpoint.resolve()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    from runtime import build_dataset, get_batch, make_model, reset_history, seed_all, torch
    seed_all(20261102)
    model, cfg = make_model(args.checkpoint)
    dataset = build_dataset(cfg.data.train)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for name, parameter in model.head.motion_plan_head.named_parameters():
        if name not in ('motion_anchor', 'plan_anchor') and name != 'instance_queue.ego_anchor':
            parameter.requires_grad_(True)
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.001)
    scaler = torch.amp.GradScaler('cuda')
    steps_per_epoch = min(len(dataset), args.limit) if args.limit else len(dataset)
    total_steps = args.epochs * steps_per_epoch
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    config = {'seed': 20261102, 'epochs': args.epochs, 'steps_per_epoch': steps_per_epoch,
              'total_steps': total_steps, 'batch_size': 1, 'learning_rate': args.lr,
              'weight_decay': 0.001, 'gradient_clip': 25.0, 'amp': 'torch_float16',
              'warmup_steps': 20, 'minimum_lr_ratio': 0.1,
              'initialization': args.checkpoint.name,
              'trainable_module': 'head.motion_plan_head (fixed anchors excluded)',
              'frozen_modules': ['img_backbone', 'img_neck', 'depth_branch', 'head.det_head', 'head.map_head'],
              'trainable_parameters': sum(parameter.numel() for parameter in params),
              'total_parameters': sum(parameter.numel() for parameter in model.parameters()),
              'train_frames': len(dataset), 'augmentation': dict(cfg.data.train.data_aug_conf),
              'temporal_order': 'timestamp order; history cleared at each epoch and scene boundary',
              'checkpoint_source_sha256': digest.hexdigest()}
    (output / 'training_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    cfg.num_epochs = args.epochs
    cfg.runner.max_iters = total_steps
    cfg.optimizer.lr = args.lr
    cfg.lr_config = dict(policy='CosineAnnealing', warmup='linear', warmup_iters=20,
                         warmup_ratio=0.1, min_lr_ratio=0.1, by_epoch=False)
    cfg.fp16 = dict(loss_scale='dynamic')
    cfg.training_record = config
    cfg.dump(str(output / 'effective_model_config.py'))
    print('CONFIG', json.dumps(config), flush=True)
    start = time.monotonic()
    step = 0
    updates = 0
    initial_probe = params[0].detach().cpu().clone()
    with (output / 'training_log.jsonl').open('w', encoding='utf-8') as log:
        for epoch in range(args.epochs):
            model.train()
            for module in [model.img_backbone, model.img_neck, model.head.det_head, model.head.map_head]:
                module.eval()
            reset_history(model)
            previous_scene = None
            for index in range(steps_per_epoch):
                scene = dataset.data_infos[index]['scene_token']
                if scene != previous_scene:
                    reset_history(model)
                previous_scene = scene
                fraction = step / max(total_steps - 1, 1)
                learning_rate = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * fraction)))
                if step < 20:
                    learning_rate *= 0.1 + 0.9 * (step + 1) / 20
                for group in optimizer.param_groups:
                    group['lr'] = learning_rate
                optimizer.zero_grad(set_to_none=True)
                batch = get_batch(dataset, index)
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    losses = model(**batch)
                    terms = {key: (sum(value) if isinstance(value, list) else value).mean() for key, value in losses.items()}
                    loss = sum(value for key, value in terms.items() if 'loss' in key and value.requires_grad)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Nonfinite loss at epoch {epoch}, frame {index}')
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(params, 25.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                did_update = scaler.get_scale() >= scale_before
                updates += int(did_update)
                record = {'step': step + 1, 'epoch': epoch + 1, 'frame': index,
                          'loss': float(loss.detach()), 'lr': learning_rate,
                          'grad_norm': float(grad_norm), 'updated': did_update,
                          'elapsed_seconds': time.monotonic() - start,
                          'gpu_peak_MiB': torch.cuda.max_memory_allocated() / 1024**2,
                          'loss_terms': {key: float(value.detach()) for key, value in terms.items()}}
                log.write(json.dumps(record) + '\n')
                log.flush()
                if step == 0 or (step + 1) % 20 == 0:
                    print(json.dumps({key: value for key, value in record.items() if key != 'loss_terms'}), flush=True)
                step += 1
                del batch, losses, terms, loss
            checkpoint = {'state_dict': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                          'meta': {'training_config': config, 'completed_epochs': epoch + 1, 'optimizer_updates': updates}}
            temporary = output / "checkpoint.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(output / "finetuned_model.pth")
            print('SAVED_EPOCH', epoch + 1, flush=True)
            del checkpoint
    change = float((params[0].detach().cpu() - initial_probe).abs().max())
    summary = {'completed_steps': step, 'optimizer_updates': updates, 'elapsed_seconds': time.monotonic() - start,
               'gpu_peak_MiB': torch.cuda.max_memory_allocated() / 1024**2, 'first_parameter_max_change': change,
               'checkpoint': 'finetuned_model.pth'}
    assert updates > 0 and change > 0, 'No parameter update was observed'
    (output / 'training_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('TRAINING_COMPLETE', json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
