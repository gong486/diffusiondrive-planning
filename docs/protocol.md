# 实验记录与复现说明

[返回项目主页](../README.md)

## 结果来源

| 文件 | 内容和取得方式 |
|:---|:---|
| [训练配置](../data/training_config.json) · [逐步日志](../data/training.csv) · [训练摘要](../data/training_summary.json) | 原始 Stage 2 权重起跑，323 帧 × 3 轮，969 次优化器更新 |
| [权重核对](../data/checkpoint_audit.json) | 存档中的训练前后对比，1,434 个状态张量中 252 个发生变化，均在 `head.motion_plan_head` 内。计数含缓冲区，固定锚点未变 |
| [候选记录](../data/candidates.csv) | 从原始权重和微调权重的两份预测中重新提取，每组 69 帧 × 6 条。只保留得分、选择标记和相对参考轨迹的误差 |
| [单帧对照](../data/official_example.csv) | 原始权重第 21 帧的历史记录，包含 +0.5 m/s 分支 |
| [多帧干预](../data/speed.csv) | 用存档微调权重独立重跑，2 个种子 × 67 帧 × 6 个对照或干预分支，共 804 条配对记录，各自与未改动的基线比较 |

本次整理时没有可用的原始 Stage 2 权重副本。完整训练、双权重预测和原始单帧实验使用留存结果。新增的两轮多帧实验均已跑完。另用存档微调权重验证了 2 步训练、3 帧推理及两个算子测试，短跑产物未混入表格。仓库不附带 nuScenes 文件、模型参数、完整预测或原始报告。

## 评估口径

- 帧号是验证集全局索引，从 0 开始。`scene-0103` 保留 0–33，`scene-0916` 保留 40–74。两个场景末尾各有 6 帧未来信息不足，推理仍按顺序运行，评估时跳过。干预另跳过 0 和 40。
- 导航指令取自数据集标注。每个候选有六个未来位置，从 0.5 秒到 3 秒。`err_1` 到 `err_6` 是各时刻相对记录位置的欧氏距离，`end_dx` 和 `end_dy` 是末端的横向和纵向有符号偏差，单位均为米。
- 上游 `HierarchicalPlanningDecoder` 启用碰撞重打分。`score` 是导出的 `planning_score`，各候选的 sigmoid 分数不要求和为 1。`chosen` 由 `final_planning` 反查，本次 138 组都与导出分数最高的编号一致。编号 M0–M5 只是数组索引，不能当成跨帧固定的驾驶意图。
- ADE 是六个距离的平均，FDE 是第六个距离。上游 L2@1s、2s、3s 分别对前 2、4、6 个距离求平均，Avg. L2 再取三者平均。minADE@6 需要先算每条完整轨迹的 ADE，再对六条取最小值，不能在每个时刻切换候选。
- `speed.csv` 中的 `mean_m`、`end_m`、`dx_m`、`dy_m` 全部相对于同次实验的未干预输出。`switches` 统计编号改变，`over_1m` 统计严格大于 1 米，`both` 统计两者交集。1 米只用来浏览较大的偏移。
- `cache-2` 有意保留有符号速度，每组种子各有 3 帧变为负值，不能把这一分支解读为现实中的刹车操作。即使控制随机种子，GPU 重复计算仍有微小差异，因此保留原样重跑作为噪声参照。

## 在 CPU 上核验

从仓库根目录执行。默认写入 `outputs/`，不会覆盖 `docs/` 里的历史结果。

```bash
python -m pip install -r requirements.txt
python analysis.py
python figure.py
python explore.py
python -m unittest discover -s tests -v
```

可以逐行对照 [frames.csv](frames.csv)、[metrics.csv](metrics.csv) 和 [sensitivity.csv](sensitivity.csv)。只复算这三张表不需要 PyTorch。重新提取 `.pt` 预测时另需 PyTorch，使用 `weights_only=True` 加载本地可信文件。

## 在 GPU 上重新运行

以下为 Linux / WSL2 的复现路径。我的运行环境是 Ubuntu 22.04、Python 3.10、RTX 5060 Laptop GPU、CUDA 12.8、PyTorch 2.7.1+cu128、MMCV 1.7.2、MMDetection 2.28.2。这里沿用旧版 OpenMMLab 栈，建议与 CPU 分析环境分开。实际重跑使用已有的编译环境，未重新从空环境构建整个依赖栈。

### 上游源码与算子

在本仓库根目录下激活独立的 GPU 环境。以下示例将上游项目放在同级目录。`TORCH_CUDA_ARCH_LIST` 按实际显卡调整。

```bash
git clone --branch nusc https://github.com/hustvl/DiffusionDrive.git ../DiffusionDrive
export DIFFUSIONDRIVE_ROOT="$(cd ../DiffusionDrive && pwd)"
repo="$DIFFUSIONDRIVE_ROOT"
git -C "$repo" checkout ae54fd87b32b3762f20e63ffd0af91d343cade85
git -C "$repo" apply --check "$PWD/experiments/compat.patch"
git -C "$repo" apply "$PWD/experiments/compat.patch"

python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r experiments/requirements-wsl.txt
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2 FORCE_CUDA=1 MMCV_WITH_OPS=1
includes=$(python -c 'import pathlib,site; print(":".join(str(p) for base in site.getsitepackages() for p in pathlib.Path(base).glob("nvidia/*/include")))')
export CPLUS_INCLUDE_PATH="$includes:$CUDA_HOME/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
python -m pip install --no-build-isolation --no-deps --no-binary mmcv mmcv==1.7.2
(cd "$repo/projects/mmdet3d_plugin/ops" && python setup.py build_ext --inplace)
python experiments/verify_attention.py
python experiments/verify_native_ops.py
```

MMCV 需要带 `mmcv._ext` 的本地构建。若已有同版本纯 Python 包，请使用新的虚拟环境构建。注意力测试分别检查有、无掩码的 FP16 输出和梯度，参照 FP32 显式矩阵乘法。聚合算子测试对照 `grid_sample` 并检查 focal loss 反向传播。补丁只涉及注意力实现与 V11 模块注册。

### 数据与权重

根据 [nuScenes 下载页](https://www.nuscenes.org/download) 获取 v1.0-mini、CAN bus 和地图扩展。让 `$repo/data/nuscenes/` 下直接包含 `v1.0-mini/`、`samples/`、`sweeps/`、`can_bus/` 和 `maps/expansion/`。保留上游 `data/kmeans/` 中检测、地图、运动与规划的四个锚点文件。若已有对应 mini 索引，跳过转换。

```bash
python experiments/convert.py
```

从[上游权重页](https://huggingface.co/hustvl/DiffusionDrive) 获取 `diffusiondrive_nusc_stage2.pth`。原始权重 SHA-256 记录在训练配置里，仅该摘要匹配的官方文件使用旧版加载方式。不要加载来源不明的权重或数据索引。

### 训练、双权重预测与干预

将 `initial` 改成实际路径。训练和预测要求全新的输出子目录，干预要求输出文件尚不存在。训练使用 AdamW、批量 1、基础学习率 1e-5、权重衰减 0.001、梯度裁剪 25，前 20 步线性预热并配合余弦衰减。按时序读取，切换场景或进入新一轮时清空历史。

```bash
initial=/path/to/diffusiondrive_nusc_stage2.pth
run="$PWD/outputs/gpu"
python experiments/train.py --repo "$repo" --checkpoint "$initial" --out "$run/train" --epochs 3
tuned="$run/train/finetuned_model.pth"
python experiments/predict.py --repo "$repo" --name official --checkpoint "$initial" --out "$run/official"
python experiments/predict.py --repo "$repo" --name finetuned --checkpoint "$tuned" --out "$run/finetuned"
for seed in 20261102 42; do
  python experiments/sweep.py --repo "$repo" --checkpoint "$tuned" --seed "$seed" --out "$run/$seed.jsonl"
done
```

每帧使用基础种子加帧号。所有分支从同一份检测与地图实例库、运动和规划队列出发。`label+2` 只改批次中的标签，`cache±1/2` 改 `prev_ego_status[0, 0, 6]`，并读回 `ego_anchor_queue[-1][0, 0, 9]`。记录完各组后恢复未干预分支产生的历史。不同种子会改变之前的基线历史和当前采样，两者的影响在这里没有分离。

### 从新预测重建统计

回到带有 NumPy 和 PyTorch 的分析环境，在同一仓库根目录运行。若更换了终端，请重新设置 `repo` 和 `run`。

```bash
mkdir -p "$run/paired"
cp "$run/official"/official_* "$run/finetuned"/finetuned_* "$run/paired/"
python extract.py "$run/paired" --predictions-only --scenes "$repo/data/nuscenes/v1.0-mini/scene.json" --out "$run/tables"
python analysis.py --data "$run/tables" --sweeps "$run/20261102.jsonl" "$run/42.jsonl" --out "$run/tables"
```

`extract.py` 默认的完整存档模式还会读取 `scenes.json`、`training_log.jsonl`、`training_summary.json` 和 `ego_perturbation.json`。新预测使用 `--predictions-only` 即可。跨硬件或重新训练的数值可能不完全一致，仓库测试中的固定数值仅针对随附 CSV。
