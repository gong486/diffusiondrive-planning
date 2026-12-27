import os
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


ops = Path(os.environ["DIFFUSIONDRIVE_ROOT"]) / "projects/mmdet3d_plugin/ops"
sys.path.insert(0, str(ops))
from deformable_aggregation import DeformableAggregationFunction
torch.manual_seed(20261102)
batch, cams, channels, groups, anchors, points = 1, 2, 8, 2, 3, 2
features = [torch.randn(batch, cams, channels, h, w, device='cuda') for h, w in [(5, 6), (3, 4)]]
shapes = torch.tensor([[[5, 6], [3, 4]]] * cams, dtype=torch.int32, device='cuda')
starts = torch.tensor([[0, 30], [42, 72]], dtype=torch.int32, device='cuda')
flat = torch.cat([value.flatten(3) for value in features], dim=-1).permute(0, 1, 3, 2).flatten(1, 2)
flat = flat.detach().requires_grad_()
locations = (torch.rand(batch, anchors, points, cams, 2, device='cuda') * .6 + .2).requires_grad_()
weights = torch.rand(batch, anchors, points, cams, 2, groups, device='cuda', requires_grad=True)
native = DeformableAggregationFunction.apply(flat, shapes, starts, locations, weights)
native.square().sum().backward()
native_grads = [value.grad.clone() for value in (flat, locations, weights)]
flat2, loc2, weight2 = [value.detach().clone().requires_grad_() for value in (flat, locations, weights)]
reference = torch.zeros(batch, anchors, groups, channels // groups, device='cuda')
for cam in range(cams):
    for level, (h, w) in enumerate([(5, 6), (3, 4)]):
        start = int(starts[cam, level])
        fm = flat2[:, start:start + h*w].transpose(1, 2).reshape(batch, channels, h, w)
        sample = F.grid_sample(fm, loc2[:, :, :, cam] * 2 - 1, align_corners=False)
        sample = sample.permute(0, 2, 3, 1).reshape(batch, anchors, points, groups, channels // groups)
        reference = reference + (sample * weight2[:, :, :, cam, level, :, None]).sum(2)
reference = reference.flatten(2)
reference.square().sum().backward()
errors = {'forward_max_abs': float((native - reference).abs().max()),
          'gradient_max_abs': [float((a - b.grad).abs().max()) for a, b in zip(native_grads, (flat2, loc2, weight2))]}
assert errors['forward_max_abs'] < 1e-4 and max(errors['gradient_max_abs']) < 1e-3, errors
from mmcv.ops import sigmoid_focal_loss
pred = torch.randn(4, 3, device='cuda', requires_grad=True)
target = torch.tensor([0, 1, 2, 3], device='cuda')
loss = sigmoid_focal_loss(pred, target, 2.0, 0.25, None, 'mean')
loss.backward()
assert torch.isfinite(pred.grad).all()
errors['mmcv_focal_loss'] = float(loss)
errors['torch'] = torch.__version__
errors['cuda'] = torch.version.cuda
print(json.dumps(errors), flush=True)
