# Supervised gimbal pretraining

The teacher is the 4 kg chassis-matched PD controller with SLSQP allocation used in the Unity PhysX transition study. The frozen teacher and geometry are in `teacher/`. The student is a small PyTorch MLP that predicts rear and front gimbal angles in radians at 100 Hz. Thrust is fixed at 24.525 N per propeller. The learner uses supervised angle labels only.

## Use the saved policy

Run this example from `pretraining/` with PyTorch installed. At reset the simulator separately initializes the gimbals from a noiseless state. During control, feed the previous issued angles back into the network.

```python
import math
import torch
from policy import GimbalPolicy

policy = GimbalPolicy().eval()
policy.load_state_dict(torch.load("gimbal_policy.pt", map_location="cpu", weights_only=True))
with torch.inference_mode():
    state = torch.tensor([math.radians(5), 0.0])
    alpha = policy(torch.cat([state, torch.zeros(3)]))  # no previous command
    # At the next control tick, replace state with the new [pitch, pitch rate].
    alpha = policy(torch.cat([state, alpha, torch.ones(1)]))
    rear_rad, front_rad = alpha.tolist()
```

Positive pitch is nose-up. Positive gimbal angle points upward from the chassis forward axis. Inputs are measured pitch (rad), measured pitch rate (rad/s), previous commanded rear and front angles (rad), and a 0/1 previous-command flag. Outputs enforce the configured geometric angle bounds for the training domain. A neural output carries no SLSQP feasibility certificate.

## Reproduce

Use a compute allocation with NumPy, SciPy and PyTorch. From the repository root:

```bash
python pretraining/make_labels.py outputs/imitation-data --workers 6
python pretraining/train.py outputs/imitation-data outputs/imitation-model
```

The four compact traces in `traces/` store controller measurements and accepted commands from the chassis-matched PhysX trials. They are sufficient to regenerate the labels. To extract them again from the original study, pass `--extract /path/to/chassis-matched` to the label generator.

Training states come from perturbed 30-tick histories anchored to the ideal 1,000 Hz and 500 Hz runs. Training and validation have disjoint random episode seeds and share these two source trajectories. The fit also includes their unperturbed commands and the reset command. Model selection uses the lowest validation mean absolute angle error. Two complete source runs are held out from fitting and model selection: the actuator-limited transition and the 2,000 Hz ideal transition. “Teacher history” supplies the logged previous expert command on each tick. “Student history” feeds back the network’s own output on the same logged state sequence. “Repeat previous” measures the benefit of learning relative to simply holding the expert’s last command. The force metric counts ticks at which either analytically predicted normal force falls below 2 N. The experiment measures imitation on recorded states. Closed-loop motion under the student requires a separate simulation run.

## Interface with the teammate project

The upstream Isaac Lab environment expects four normalized force-vector components in **front, rear** order for a 2 kg model with a 15.7 N thrust cap. This checkpoint targets **rear, front** gimbal angles on the 4 kg chassis with 24.525 N per motor. Loading this two-output policy directly into the upstream PPO actor would change the meaning of its actions. The environment and RL training configuration retain their upstream settings.

## Measured performance

Mean absolute commanded-angle error in degrees for the saved checkpoint:

| Held-out PhysX state sequence | Ticks | Rear / front using the teacher's previous command | Rear / front feeding back the student's command |
|---|---:|---:|---:|
| Actuator-limited | 94 | 0.78 / 0.73 | 3.74 / 2.16 |
| Ideal, 2,000 Hz physics | 127 | 0.04 / 0.41 | 0.27 / 2.10 |

Both experiments used a 100 Hz controller. With student history, the analytical normal-load minimum was missed on 22 of 94 and 8 of 127 ticks respectively. The teacher passed on all 221 ticks. Outliers matter: the largest front-angle discrepancy with student history was 23.77°. Validation MAE across both angles was 0.52° on 1,800 accepted perturbed states. All 18,000 synthetic training labels were accepted by the teacher. Per-axis percentiles, maxima and hold-last comparisons are in [metrics.json](metrics.json).
