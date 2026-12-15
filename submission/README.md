# Wall Street robot · Isaac Sim demonstrations

These videos all use the measured 2.63 kg robot. The motion was simulated in Isaac Lab, then played back in Isaac Sim. Each controller was run on at least 100 robots from random starts, and the videos show one of them. All tests are in simulation.

![RL flip-up in Isaac Sim](videos/contact-rl-flip.gif)

![Climb to the commanded wall height](videos/wall-climb.gif)

![Stationary wall hold](videos/stationary-wall-hold.gif)

| Video | Starting condition and result |
|---|---|
| [Full run, floor to wall](videos/floor-to-wall.mp4) | Drives 0.45–1.3 m to the wall, flips up, climbs to the commanded height and holds, all in one run. 100% of 2,048 floor starts made it. This combines a simple drive rule, the contact-trained flip network and the goal controller. No distance sensors, but it reads exact position and speed from the simulator. Real time. |
| [Physics controller flip-up](videos/analytical-flip.mp4) | Starts tilted 5–15° with the front wheels at the wall and the propellers running. 100/100 got past 80°, but it settles about 4° short of vertical (10/100 within 1°). |
| [Supervised learning network flip-up](videos/supervised-flip.mp4) | Trained to copy the physics controller. Same start. 100/100 reached vertical (within 1° and almost still). Both wheel pairs pushed at least 5 N for 44% of the flip. |
| [Contact-reward RL flip-up](videos/contact-rl-flip.mp4) | Same start. 100/100 reached vertical, and both wheel pairs pushed at least 5 N for 72% of the flip. |
| [Eight-second stationary wall hold](videos/stationary-wall-hold.mp4) | Starts on the wall with the propellers running. 100/100 stayed up, drifting at most 6.5 mm. |
| [1.30 m wall climb](videos/wall-climb.mp4) | Starts on the wall at 0.6–0.8 m. 100/100 climbed to 1.30 m and stopped there, typically within 5 mm. |

The flip-up clips play at quarter speed. The climb and hold play in real time. They use the goal controller tuned on our earlier 4 kg robot, with its forces scaled to 2.63 kg, and it reads the robot's exact position from the simulator. Apart from the full run, the flip, climb and hold are separate experiments.
