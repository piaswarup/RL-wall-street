# Measured contact performance

All pairs start at 5° and use the same PhysX scene, seed and 100 Hz control loop. The compliance percentage counts 1 ms physics steps where the rear wheels carry at least 5 N on the floor and the front wheels carry at least 10 N on the wall simultaneously. Held-out percentages and completion times below are means of individual rollouts.

| Evaluation | Policy | Flips reached | Both thresholds | Floor threshold | Wall threshold | Mean duration |
|---|---|---:|---:|---:|---:|---:|
| Limited specialist, held-out limited | original | 3/3 | 12.6% | 86.7% | 14.5% | 0.91 s |
| Limited specialist, held-out limited | rl | 3/3 | 43.9% | 98.3% | 44.8% | 1.43 s |
| Limited specialist, ideal | original | 1/1 | 63.2% | 99.2% | 63.8% | 1.24 s |
| Limited specialist, ideal | rl | 0/1 | 65.0% | 100.0% | 65.0% | 5.00 s |
| Cross-profile check, held-out limited | original | 3/3 | 12.8% | 86.6% | 14.9% | 0.91 s |
| Cross-profile check, held-out limited | selected original | 3/3 | 12.8% | 86.6% | 14.9% | 0.91 s |
| Cross-profile check, ideal | original | 1/1 | 63.2% | 99.2% | 63.8% | 1.24 s |
| Cross-profile check, ideal | selected original | 1/1 | 63.2% | 99.2% | 63.8% | 1.24 s |

Ideal-actuator trials use perfect measurements and run once per policy. The limited specialist uses held-out seeds 41, 73 and 101. The cross-profile comparison uses 53, 79 and 113. The limited specialist timed out after 5 s under ideal actuation. Full per-trial results include the minimum forces, longest uninterrupted time meeting both thresholds, and body collision flags.

[Cross-profile selection and metrics](cross_profile_check/) · [Limited specialist and metrics](actuator_limited/) · [Original supervised checkpoint](../pretraining/gimbal_policy.pt)
