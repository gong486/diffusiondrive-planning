# DiffusionDrive | Trajectory Ranking and Ego-State Sensitivity

A frame-by-frame analysis of an autonomous driving planner on nuScenes mini. The project follows six candidate trajectories from prediction to selection and tests how the planner responds to a change in its memory of vehicle speed.

**On frame 10, the planner generated a trajectory within 0.53 m of the recorded path on average. It selected one that missed by 6.23 m.** Both trajectories looked plausible from above. The difference was how far the car traveled in three seconds.

[Frame data](docs/frames.csv) · [Scene metrics](docs/metrics.csv) · [Speed interventions](docs/sensitivity.csv) · [Offline replay](#offline-replay) · [Training protocol](docs/protocol.md)

![Selected trajectory error versus best available error, with all six candidates for frame 10](docs/ranking.png)

## Where the error comes from

In `scene-0103`, the recorded vehicle advanced 13.58 m in three seconds. The fine-tuned planner predicted 27.35 m of forward travel with only 18 cm of lateral error. A plot of the road geometry alone makes this easy to overlook.

Both checkpoints selected M2. Meanwhile, M1 improved from 0.78 m to 0.53 m in average displacement error (ADE), even as its score fell from 0.019 to 0.014. That prompted a closer look at the other five candidates on every frame.

The analysis covers **828 candidate trajectories** across two checkpoints and 69 frames with a complete three-second future. Each candidate contains six positions at half-second intervals. For each frame, the lowest candidate error is `minADE@6`. The excess error of the chosen trajectory is the **selection gap**.

| Validation metric | Original | Fine-tuned |
| --- | ---: | ---: |
| Selected ADE | 0.9620 m | 0.9755 m |
| Best available ADE · minADE@6 | 0.4840 m | **0.4759 m** |
| Selection gap | 0.4780 m | 0.4997 m |
| Frames selecting the lowest-error candidate | 42 / 69 | 40 / 69 |
| Final displacement error at 3 s | 2.0387 m | 2.0520 m |
| Upstream Avg. L2 | 0.5868 m | 0.6015 m |

Fine-tuning reduced the average best-candidate error by 0.81 cm. The selection gap grew by about 2.16 cm, leaving the chosen path slightly worse overall. The gap grew in `scene-0103` and narrowed in `scene-0916`. With two scenes, individual frames can move the average considerably.

## Tracing the speed signal through the planner

On frame 21, a lead vehicle was about 20 m ahead. Adding 2 m/s to the current `ego_status` label moved the original model's endpoint by **0.34 mm**. An unchanged replay moved it by 0.23 mm.

Tracing inference through the instance queue explained why. The current label supplies training supervision. At inference, the ego anchor receives its speed from `prev_ego_status[..., 6]`, a prediction cached from the previous frame. Changing that value switched the selected candidate from M1 to M4 and shifted the endpoint by **4.50 m**. The [single-frame trace](data/official_example.csv) records both controls.

The follow-up sweep uses the fine-tuned checkpoint. Each branch restores the same temporal state before changing the speed by ±1 or ±2 m/s. Only the unmodified branch carries history into the next frame. Excluding the first frame of each scene leaves 67 frames with a prior state.

![Endpoint shifts under a 2 m/s increase in cached speed, with candidate switches marked for both seeds](docs/speed.png)

| Seed | Median shift | 90th percentile | Shift above 1 m | Candidate switches |
| --- | ---: | ---: | ---: | ---: |
| 20261102 | 0.974 m | 2.893 m | 30 / 67 | 20 / 67 |
| 42 | 0.949 m | 2.865 m | 30 / 67 | 18 / 67 |

These shifts compare the three-second endpoint with the same seed's unmodified output after a **+2 m/s** intervention. Both seeds crossed one meter on 30 frames, but only 24 frames overlapped. Every switch exceeded one meter. Some trajectories also moved that far while keeping the same candidate ID. Unchanged replays and label-only controls stayed below 1.8 cm with no switches.

Frame 21 illustrates the seed dependence. Both runs ended on M4 after the intervention. One started on M4 and moved 0.54 m. The other started on M1 and moved 4.78 m. Changing the seed also changed earlier history, so isolating the effect of current-frame diffusion noise would require a fixed cache.

## Implementation

Based on [HUST Vision Lab's DiffusionDrive](https://github.com/hustvl/DiffusionDrive/tree/nusc), its original checkpoint, and its evaluator. The upstream [MIT license](UPSTREAM-LICENSE) is included. My work covers the single-GPU port, data preparation, partial fine-tuning, candidate matching, and temporal interventions.

- **8 GB GPU setup.** The WSL build uses an RTX 5060, recompiled MMCV and feature aggregation operators, and PyTorch scaled dot-product attention. The port preserves projection weights and checkpoint keys. A [reference test](experiments/verify_attention.py) checks masked and unmasked outputs and gradients against explicit matrix multiplication and softmax.
- **Partial fine-tuning.** With 323 training frames, the image backbone, feature pyramid, depth branch, detection and map heads stayed frozen. Updating the motion and planning heads while keeping the anchors fixed trained about 17.8% of the parameters. Mean loss fell from 2.136 to 1.993 to 1.925 over three epochs.

| Entry points | Purpose |
| --- | --- |
| [Compatibility patch](experiments/compat.patch) · [Conversion](experiments/convert.py) | Register model components, adapt attention, and prepare mini splits. |
| [Training](experiments/train.py) · [Prediction](experiments/predict.py) | Configure frozen parameters and export chronological predictions. |
| [Runtime](experiments/runtime.py) · [Sweep](experiments/sweep.py) | Restore temporal queues and verify the modified anchor values. |
| [Extraction](extract.py) · [Metrics](analysis.py) | Align timestamps, masks, commands, and ground truth, then recover selected candidate IDs. |
| [Figures](figure.py) · [Explorer](explore.py) | Compare checkpoints, frames, and seeds offline. |

## Offline replay

Python 3.10+ is sufficient for the saved predictions. The replay needs no GPU, checkpoint, or nuScenes download.

```bash
python -m pip install -r requirements.txt
python analysis.py
python figure.py
python explore.py
python -m unittest discover -s tests -v
```

Open `outputs/explorer.html`. Select **F10** to inspect all six trajectories or **F21** to compare the speed interventions. The left panel switches between checkpoints. The right panel always uses the fine-tuned sweep.

The [full protocol](docs/protocol.md) covers CUDA setup, upstream dependencies, and data access. The stored scores are post-rescoring, so they cannot isolate the effect of collision rescoring on M2. The surrounding traffic follows the recorded scene throughout replay. Closed-loop safety remains outside the scope of this experiment.
