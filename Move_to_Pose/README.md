# Move to Pose: Unicycle Robot Simulation

This project simulates a planar robot moving from an initial `(x, y, heading)` pose to a goal pose. It is based on the `move_to_pose.py` implementation in the supplied project, which in turn cites the unicycle pose controller from *Robotics, Vision & Control* by Peter Corke and the PythonRobotics project by Atsushi Sakai. The state is updated with a discrete-time unicycle model; proportional feedback on distance (`rho`) and angular errors (`alpha`, `beta`) drives the robot toward the goal.

The original script selected random start/goal poses, displayed a live plot, had no iteration bound, and did not return a result. The reusable version here uses a fixed, reproducible example, speed limits, a maximum-step guard, and explicit position and heading tolerances. It writes the trajectory plot and a JSON summary. This remains an idealized simulation: it has no obstacles, localization noise, wheel dynamics, collision checking, or hardware interface.

## Run

```bash
python -m pip install -r requirements.txt
python move_to_pose.py
```

The default start is `(1, 1, 0)` and the goal is `(8, 7, π/2)`; angles are radians. Set custom poses with:

```bash
python move_to_pose.py --start 2 3 0.4 --goal 10 8 1.57
```

Outputs are written to `results/trajectory.png` and `results/summary.json`. The summary reports whether both the position and heading tolerances were reached.

## Parameters

The controller uses gains `Kp_rho=3`, `Kp_alpha=8`, `Kp_beta=-1.5`, and `dt=0.01 s`, matching the supplied simulation notebook. Linear and angular velocity are bounded to 2 m/s and 2.5 rad/s for a more stable reproducible example. These limits are illustrative simulation settings, not measured properties of a physical robot.

## Source material

`Kia_Simulation_Trajectories.ipynb` is the supplied trajectory notebook with saved cell outputs stripped; `move_to_pose_original.py` preserves the supplied script. The source notebook repeated nearly identical code cells, used an interactive `%matplotlib notebook` magic, and sampled random poses without a fixed seed, so the cleaned script is the recommended entry point.
