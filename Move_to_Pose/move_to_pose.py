"""Simulate a unicycle robot moving to a target (x, y, heading) pose."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def wrap(angle: float) -> float:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def simulate(start=(1.0, 1.0, 0.0), goal=(8.0, 7.0, np.pi / 2),
             kp_rho=3.0, kp_alpha=8.0, kp_beta=-1.5, dt=0.01,
             position_tolerance=0.01, heading_tolerance=0.02, max_steps=100_000,
             max_linear_speed=2.0, max_angular_speed=2.5):
    """Return states, controls, and convergence status for a bounded simulation."""
    x, y, theta = map(float, start)
    gx, gy, gtheta = map(float, goal)
    states = [(x, y, theta)]
    controls = []
    for step in range(max_steps):
        dx, dy = gx - x, gy - y
        rho = float(np.hypot(dx, dy))
        alpha = wrap(float(np.arctan2(dy, dx)) - theta) if rho else 0.0
        beta = wrap(gtheta - theta - alpha) if rho else wrap(gtheta - theta)
        heading_error = wrap(gtheta - theta)
        if rho <= position_tolerance and abs(heading_error) <= heading_tolerance:
            break
        v = float(np.clip(kp_rho * rho, -max_linear_speed, max_linear_speed))
        w = float(np.clip(kp_alpha * alpha + kp_beta * beta, -max_angular_speed, max_angular_speed))
        if abs(alpha) > np.pi / 2:
            v = -v
        theta = wrap(theta + w * dt)
        x += v * np.cos(theta) * dt
        y += v * np.sin(theta) * dt
        states.append((x, y, theta))
        controls.append((v, w))
    position_error = float(np.hypot(gx - x, gy - y))
    heading_error = abs(wrap(gtheta - theta))
    converged = position_error <= position_tolerance and heading_error <= heading_tolerance
    return {"states": np.asarray(states), "controls": np.asarray(controls), "steps": len(controls),
            "converged": converged, "position_error": position_error, "heading_error": heading_error,
            "start": [float(v) for v in start], "goal": [float(v) for v in goal],
            "dt": dt, "gains": {"rho": kp_rho, "alpha": kp_alpha, "beta": kp_beta},
            "speed_limits": {"linear": max_linear_speed, "angular": max_angular_speed}}


def render(result, path: Path):
    states = result["states"]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(states[:, 0], states[:, 1], "b-", label="robot path")
    for pose, color, label in ((result["start"], "tab:red", "start"), (result["goal"], "tab:green", "goal")):
        x, y, theta = pose
        ax.scatter([x], [y], color=color, label=label, zorder=3)
        ax.arrow(x, y, 0.5 * np.cos(theta), 0.5 * np.sin(theta), color=color,
                 head_width=0.15, length_includes_head=True)
    ax.set(title=f"Move to pose ({result['steps']} steps; converged={result['converged']})",
           xlabel="x (m)", ylabel="y (m)")
    ax.axis("equal"); ax.grid(True, alpha=0.3); ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", nargs=3, type=float, default=(1, 1, 0), metavar=("X", "Y", "THETA_RAD"))
    parser.add_argument("--goal", nargs=3, type=float, default=(8, 7, np.pi / 2), metavar=("X", "Y", "THETA_RAD"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    result = simulate(args.start, args.goal)
    args.out.mkdir(parents=True, exist_ok=True)
    render(result, args.out / "trajectory.png")
    summary = {k: v for k, v in result.items() if k not in {"states", "controls"}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved {args.out / 'trajectory.png'}")
    if not result["converged"]:
        raise SystemExit("The simulation reached its step limit before meeting both tolerances.")


if __name__ == "__main__":
    main()
