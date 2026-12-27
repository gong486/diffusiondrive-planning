import json
import math
from runtime import seed_all, torch
from projects.mmdet3d_plugin.models.attention import FlashAttention

seed_all(20261102)
errors = []
for masked in (False, True):
    q = torch.randn(2, 5, 2, 32, device='cuda', dtype=torch.float16, requires_grad=True)
    kv = torch.randn(2, 7, 2, 2, 32, device='cuda', dtype=torch.float16, requires_grad=True)
    keep = torch.tensor([[1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0]], device='cuda', dtype=torch.bool) if masked else None
    layer = FlashAttention(attention_dropout=0.0).eval()
    result, _ = layer(q, kv, key_padding_mask=keep)
    result.square().mean().backward()
    grads = [q.grad.clone(), kv.grad.clone()]
    q2, kv2 = [value.detach().clone().requires_grad_() for value in (q, kv)]
    query = q2.float().permute(0, 2, 1, 3)
    key = kv2[:, :, 0].float().permute(0, 2, 1, 3)
    value = kv2[:, :, 1].float().permute(0, 2, 1, 3)
    logits = query @ key.transpose(-1, -2) / math.sqrt(32)
    if keep is not None:
        logits = logits.masked_fill(~keep[:, None, None, :], -torch.inf)
    expected = (logits.softmax(-1) @ value).permute(0, 2, 1, 3)
    expected.square().mean().backward()
    row = {'masked': masked, 'forward_max_abs': float((result - expected).abs().max()),
           'gradient_max_abs': [float((a - b.grad).abs().max()) for a, b in zip(grads, (q2, kv2))]}
    assert row['forward_max_abs'] < 0.003 and max(row['gradient_max_abs']) < 0.003, row
    errors.append(row)
print(json.dumps(errors), flush=True)
