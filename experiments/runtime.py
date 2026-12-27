"""Shared model, mini-split configuration and temporal state for GPU experiments."""
import copy
import hashlib
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch

CONFIG = Path(__file__).resolve().with_name("mini.py")
REPO = Path(os.environ["DIFFUSIONDRIVE_ROOT"]).resolve()
if not (REPO / "projects/mmdet3d_plugin").is_dir():
    raise FileNotFoundError("Set DIFFUSIONDRIVE_ROOT to the built nuScenes checkout")
sys.path.insert(0, str(REPO))
os.chdir(REPO)
from mmcv import Config
from mmcv.parallel import DataContainer, collate
from mmcv.runner import wrap_fp16_model
from mmdet.datasets import build_dataset
from mmdet.models import build_detector
import projects.mmdet3d_plugin


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)


def get_config():
    cfg = Config.fromfile(str(CONFIG))
    cfg.model.img_backbone.pretrained = None
    cfg.data.train.sequences_split_num = 1
    # Use fixed camera augmentation within each temporal training sequence.
    aug = cfg.data.train.data_aug_conf
    aug.resize_lim = (max(256 / aug.H, 704 / aug.W),) * 2
    aug.rot_lim = (0.0, 0.0)
    aug.rot3d_range = (0.0, 0.0)
    aug.rand_flip = False
    aug.bot_pct_lim = (float(np.mean(aug.bot_pct_lim)),) * 2
    return cfg


def make_model(checkpoint):
    cfg = get_config()
    model = build_detector(cfg.model)
    path = Path(checkpoint)
    # The upstream file also contains optimizer and training metadata.
    # Only the exact recorded official release may use its legacy loader.
    official = "632eb413f24548373f083ef99144467e03aef1d56bf618e90154887d8871f203"
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
        stream.seek(0)
        obj = torch.load(stream, map_location="cpu", weights_only=digest.hexdigest() != official)
    state = obj.get('state_dict', obj)
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    del obj, state
    model.cuda()
    wrap_fp16_model(model)
    model.eval()
    return model, cfg


def unwrap(value):
    if isinstance(value, DataContainer):
        return value.data[0] if value.cpu_only else unwrap(value.data[0])
    if isinstance(value, torch.Tensor):
        return value.cuda(non_blocking=False)
    if isinstance(value, dict):
        return {key: unwrap(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(unwrap(item) for item in value)
    return value


def get_batch(dataset, index):
    return unwrap(collate([dataset[index]], samples_per_gpu=1))


def reset_history(model):
    model.head.det_head.instance_bank.reset()
    model.head.map_head.instance_bank.reset()
    model.head.motion_plan_head.instance_queue.reset()
    if hasattr(model.head.det_head.sampler, 'dn_metas'):
        model.head.det_head.sampler.dn_metas = None


def capture_history(model):
    banks = [model.head.det_head.instance_bank, model.head.map_head.instance_bank]
    bank_keys = ('cached_feature', 'cached_anchor', 'metas', 'mask', 'confidence',
                 'temp_confidence', 'instance_id', 'prev_id')
    queue = model.head.motion_plan_head.instance_queue
    queue_keys = ('metas', 'prev_instance_id', 'prev_confidence', 'period', 'instance_feature_queue',
                  'anchor_queue', 'prev_ego_status', 'ego_period', 'ego_feature_queue', 'ego_anchor_queue')
    return {'banks': [{key: copy.deepcopy(getattr(bank, key)) for key in bank_keys} for bank in banks],
            'queue': {key: copy.deepcopy(getattr(queue, key)) for key in queue_keys}}


def restore_history(model, snapshot):
    for bank, values in zip([model.head.det_head.instance_bank, model.head.map_head.instance_bank], snapshot['banks']):
        for key, value in values.items():
            setattr(bank, key, copy.deepcopy(value))
    queue = model.head.motion_plan_head.instance_queue
    for key, value in snapshot['queue'].items():
        setattr(queue, key, copy.deepcopy(value))


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value
