# Wall Street robot · Isaac Sim demonstrations

These native Isaac Sim recordings use the 4 kg CAD-scaled PhysX chassis with passive wheels and two gimballed propellers, except the PPO drive to the wall, which uses the measured 2.63 kg robot. All tests are in simulation. The team's newer measured reference robot weighs 2.63 kg.

![RL flip-up in Isaac Sim](videos/contact-rl-flip.gif)

![Climb to the commanded wall height](videos/wall-climb.gif)

![Stationary wall hold](videos/stationary-wall-hold.gif)

| Video | Starting condition and result |
|---|---|
| [Analytical controller flip-up](videos/analytical-flip.mp4) | Starts at 5° with the front wheels at the wall and rear wheels on the floor. Reaches vertical with actuator limits in 0.93 s. |
| [Imitation network flip-up](videos/imitation-flip.mp4) | Same start. The neural network drives both gimbals in closed loop and reaches vertical in 0.91 s. |
| [Contact-reward RL flip-up](videos/contact-rl-flip.mp4) | Actuator-limited specialist, held-out seed 41. Across three held-out runs it reaches vertical 3/3 times and meets both force thresholds for 43.9% of the transition. |
| [Eight-second stationary wall hold](videos/stationary-wall-hold.mp4) | Starts upright at 1.962 m with motors at trim. Maximum height drift is 0.82 mm. The onscreen clock shows simulated time. |
| [3 m floor navigation](videos/floor-3m.mp4) | Drives forward and brakes near the goal. |
| [PPO drive to the wall](videos/drive-to-wall.mp4) | Final PPO policy on the 2.63 kg robot, from 1.29, 0.99 and 0.67 m away. Both front wheels reached the wall in 100 of 100 starts. Simulated in Isaac Lab, then played back in Isaac Sim at quarter speed. Each clip ends just after contact. The policy does not complete the flip from here yet, and most runs crash after contact. |
| [1.30 m wall climb](videos/wall-climb.mp4) | Climbs from 0.712 m to 1.293 m and passes the settling check. |

The flip-up clips play at quarter speed. The stationary hold plays at real time. Flip-up trials end at the angle and speed target. The hold starts as a separate experiment. [Flip training and evaluation](https://github.com/PremSeth/RL-wall-street/tree/contact-force-rl/contact_rl) · [Navigation results, drift plot and checkpoints](https://github.com/PremSeth/RL-wall-street/tree/surface-goal-rl/goal_rl)
