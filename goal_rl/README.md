# Floor travel, wall height and stationary holds

[Watch the 8-second Isaac Sim wall hold (MP4)](results/wall-hold.mp4) · [Wall-hold measurements](wall_hold_results.json) · [Earlier floor and wall navigation results](results/navigation.json)


The shared policy sees goal displacement, center-of-mass velocity, pitch, pitch rate, accumulated along-surface error and its previous gimbal commands. It controls both gimbal angles and both thrust magnitudes. The simulator runs the 4 kg chassis, passive wheels and physical actuator model. Navigation episodes begin in the requested starting pose with motors prepositioned and producing trim thrust.

A floor goal specifies signed travel from the starting position in metres. A wall goal specifies the absolute world height of the center of mass. For a stationary wall hold, the policy captures the measured center-of-mass height at reset as its goal. The policy then receives fresh position and velocity measurements. Thrust stays active throughout the episode.

To run a hold in a Unity GPU desktop terminal:

```bash
cd ~/wall_street_lab/vertigo
./run.sh --python-script ~/RL-wall-street/goal_rl/play.py \
  --surface wall --hold --seconds 8 --clearance 1.65 --gui \
  --checkpoint /work/pi_ml_olin_edu/prem/vertigo_runs/goal-rl-2855107/goal_policy.pt
```

The clearance argument is the rear-wheel starting clearance above the floor. The script reports the actual target height. Replace `--hold` with `--goal 1.30` to command a climb to an absolute height of 1.30 m.

## Stationary-hold training

The warm start is the original navigation checkpoint. Episodic policy search adjusts the navigation head's vertical thrust trim. Training scores the whole stationary episode, including peak and mean height error, fraction of steps meeting all hold tolerances, collisions and leaving the surface. Selection includes a separate hold, a climb and a floor move. Testing compares both policies on eight-second holds at two new heights, a 3 m floor move and a 1.30 m climb. Training and selection use 500 physics steps/s. Evaluation uses 1,000 physics steps/s, a 100 Hz controller and perfect state measurements.

A stationary pass requires every logged physics step to stay within 5 cm vertically and laterally, below 0.08 m/s COM speed and 0.15 rad/s body angular speed, within 10° of the intended orientation, and within 5 mm of the wall at a tire. Any body collision or early termination fails the test. Travel episodes use the last 0.75 s for the hold criterion. This test does not impose a minimum wall force.

```bash
cd ~/RL-wall-street
sbatch -o logs/wall-hold-%j.log goal_rl/train.sbatch \
  --wall-hold-from /work/pi_ml_olin_edu/prem/vertigo_runs/goal-rl-2842462/goal_policy.pt
```

The selected policy held stationary for all 8,000 physics steps at each test height.

| Start and target COM height | Peak height error before training | Peak height error after training |
|---|---:|---:|
| 0.762 m | 27.81 mm | 0.73 mm |
| 1.962 m | 28.32 mm | 0.82 mm |

These runs used a steady vertical start with pre-spun motors, perfect state measurements and no disturbance. The updated policy also passed the 1.30 m climb. On the 3 m floor move it ended 2.54 cm short and missed the continuous settling criterion. [Raw evaluation metrics](wall_hold_results.json) · [Wall-hold checkpoint](checkpoints/wall_hold.pt) · [Prior navigation checkpoint](checkpoints/navigation.pt).

![Height error over eight seconds at 0.762 m and 1.962 m, comparing the prior navigation policy with the wall-hold policy](results/stationary-holds.png)
