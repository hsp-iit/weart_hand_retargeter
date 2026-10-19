#!/usr/bin/env python3
"""Monte Carlo test of the two-IMU arm chain (case B) without hardware.

Simulates a seated operator: arm hanging still (alignment + pose "down"),
arm straight forward (pose "forward"), then random reaching movements with
pauses. Two IMUs with random mounting and sensor errors feed the same
ArmTracker as live_arm_tracker.py, and the estimated wrist is compared with
the true wrist.

Error sources you can switch:
  --model / --params    IMU errors (params = JSON measured by analyze_recording.py)
  --pose-err-deg        how precisely the operator holds the calibration poses
  --length-err-cm       error of the tape-measured segment lengths
  --shoulder-shift-cm   how far the shoulder moves forward/up when reaching

Examples:
    python3 simulate_arm.py
    python3 simulate_arm.py --params results/analysis/live_20261019_120014_palm_imu_params.json
    python3 simulate_arm.py --shoulder-shift-cm 4 --duration 300
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from arm_chain import SEGMENTS, ArmConfig, ArmTracker  # noqa: E402
from imu_model import OVERSAMPLE, PRESETS, ImuErrorModel, Trajectory, _min_jerk, rpy_to_R, simulate_imu, so3_exp  # noqa: E402
import plotting  # noqa: E402
from plotting import TRUTH, plt  # noqa: E402


EST_COLOR = "#2a78d6"
GRID_DT_S = 0.1
HORIZONS_S = (10.0, 30.0, 60.0, 120.0, 300.0, 600.0)

# Joint ranges for the random reaching movements [deg]:
# shoulder yaw (+ = across the body), shoulder elevation (0 = forward
# horizontal, 90 = hanging), humeral rotation, elbow flexion, pronation.
JOINT_LO = np.array([-30.0, -30.0, -30.0, 10.0, -60.0])
JOINT_HI = np.array([60.0, 80.0, 40.0, 120.0, 60.0])


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="typical", choices=tuple(PRESETS))
    ap.add_argument("--params", type=Path, help="JSON IMU error model; overrides --model")
    ap.add_argument("--rate", type=float, default=94.0, help="IMU rate [Hz] (WEART G1: ~94)")
    ap.add_argument("--duration", type=float, default=120.0, help="session length [s]")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--upper-arm-cm", type=float, default=30.0)
    ap.add_argument("--forearm-cm", type=float, default=26.0)
    ap.add_argument("--pose-err-deg", type=float, default=5.0, help="1-sigma error of each calibration pose angle")
    ap.add_argument("--length-err-cm", type=float, default=1.0, help="1-sigma error of the measured lengths")
    ap.add_argument("--shoulder-shift-cm", type=float, default=0.0, help="shoulder motion at full forward reach")
    ap.add_argument("--mount-err-deg", type=float, default=15.0, help="random module mounting rotation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--out", type=Path, help="output folder (default results/arm_<model>)")
    return ap.parse_args()


# --------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------

def _derivatives(t_fine, p_fine):
    dt = t_fine[1] - t_fine[0]
    return np.gradient(np.gradient(p_fine, dt, axis=0), dt, axis=0)


def arm_truth(args, rng, align_s: float, capture_s: float):
    rate = args.rate
    dt_f = 1.0 / (rate * OVERSAMPLE)
    tf = np.arange(int(round(args.duration / dt_f)) + 1) * dt_f
    L_ua, L_fa = args.upper_arm_cm / 100, args.forearm_cm / 100

    err = lambda: rng.normal(0.0, args.pose_err_deg, 5)  # noqa: E731
    down = np.array([0.0, 90.0, rng.uniform(-20, 20), 0.0, rng.uniform(-30, 30)]) + err() * [1, 1, 0, 1, 0]
    fwd = np.zeros(5) + err()
    down[3], fwd[3] = abs(down[3]), abs(fwd[3])  # the elbow cannot hyperextend much

    t_down_end = align_s + capture_s + 0.5
    t_fwd_reached = t_down_end + 2.5
    t_fwd_capture = t_fwd_reached + 0.5
    t_fwd_end = t_fwd_capture + capture_s + 0.7
    knots = [(0.0, down), (t_down_end, down), (t_fwd_reached, fwd), (t_fwd_end, fwd)]
    t, q = t_fwd_end, fwd
    while t < args.duration:
        target = rng.uniform(JOINT_LO, JOINT_HI)
        span = np.max(np.abs(target - q))
        t += float(np.clip(span / 70.0, 0.7, 2.5))
        knots.append((t, target))
        t += rng.uniform(0.3, 2.0)
        knots.append((t, target))
        q = target
    kt = np.array([k[0] for k in knots])
    kq = np.array([k[1] for k in knots])
    q, _, _ = _min_jerk(tf, kt, kq)
    psi, theta, phi, beta, gamma = np.deg2rad(q).T

    R_ua = rpy_to_R(np.column_stack([phi, theta, psi]))
    R_fa = R_ua @ rpy_to_R(np.column_stack([gamma, -beta, np.zeros_like(beta)]))
    reach = np.clip((np.pi / 2 - theta) / (np.pi / 2), 0.0, 1.5)[:, None]
    shift_dir = np.array([1.0, 0.0, 0.5]) / np.linalg.norm([1.0, 0.0, 0.5])
    S = args.shoulder_shift_cm / 100 * reach * shift_dir
    E = S + L_ua * R_ua[:, :, 0]
    W = E + L_fa * R_fa[:, :, 0]

    # Modules: upper arm on the outer side (-y of the segment), forearm on the back (+z).
    m_err = np.deg2rad(args.mount_err_deg)
    M_ua = np.column_stack([[1, 0, 0], [0, 0, 1], [0, -1, 0]]).astype(float) @ so3_exp(rng.normal(0, m_err, 3))
    M_fa = np.eye(3) @ so3_exp(rng.normal(0, m_err, 3))
    p_ua = S + 0.5 * L_ua * R_ua[:, :, 0] - 0.04 * R_ua[:, :, 1]
    p_fa = E + 0.9 * L_fa * R_fa[:, :, 0] + 0.025 * R_fa[:, :, 2]

    sl = slice(None, None, OVERSAMPLE)
    trajs = {}
    for seg, p, R, M in (("upper_arm", p_ua, R_ua, M_ua), ("forearm", p_fa, R_fa, M_fa)):
        a = _derivatives(tf, p)
        trajs[seg] = Trajectory(t=tf[sl], p=p[sl], a=a[sl], R=(R @ M)[sl],
                                segment_id=np.full(len(tf[sl]), -1), align_s=align_s, name=seg)
    return {
        "t": tf[sl], "wrist": W[sl], "elbow": E[sl], "shoulder": S[sl], "R_forearm": R_fa[sl],
        "trajs": trajs, "t_fwd_capture": t_fwd_capture, "t_tracking": t_fwd_end,
    }


# --------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------

def one_run(args, model: ImuErrorModel, seed: int):
    rng = np.random.default_rng(seed)
    cfg = ArmConfig(
        upper_arm_m=args.upper_arm_cm / 100 + rng.normal(0, args.length_err_cm / 100),
        forearm_m=args.forearm_cm / 100 + rng.normal(0, args.length_err_cm / 100),
    )
    truth = arm_truth(args, rng, cfg.align_s, cfg.capture_s)
    imus = {s: simulate_imu(truth["trajs"][s], model, rng) for s in SEGMENTS}

    events = sorted(
        (imus[s].t[k], i, s, k) for i, s in enumerate(SEGMENTS) for k in range(len(imus[s].t))
    )
    tracker = ArmTracker(cfg)
    n = len(truth["t"])
    est = np.full((n, 3), np.nan)
    est_elbow = np.full((n, 3), np.nan)
    ori_err = np.full(n, np.nan)
    asked_forward = False
    for t, _, s, k in events:
        tracker.update(s, t, imus[s].acc[k], imus[s].gyro[k])
        if not asked_forward and t >= truth["t_fwd_capture"] and tracker.down_done:
            asked_forward = tracker.start_capture("forward")
        if s == "forearm" and tracker.ready:
            j = imus[s].idx[k]
            _, est_elbow[j], est[j] = tracker.joints()
            dR = tracker.segment_R("forearm").T @ truth["R_forearm"][j]
            ori_err[j] = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))

    valid = ~np.isnan(est[:, 0])
    if not valid.any():
        raise RuntimeError("tracker never became ready: check the calibration timeline")
    tau = truth["t"] - truth["t"][np.flatnonzero(valid)[0]]
    err = np.linalg.norm(est - truth["wrist"], axis=1)
    return {"truth": truth, "est": est, "est_elbow": est_elbow, "err": err, "ori_err": ori_err,
            "valid": valid, "tau": tau, "report": tracker.report}


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

def plot_error(grid, err, ori, path, title):
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    for ax, data, label, unit in ((axes[0], err * 100, "wrist position error", "cm"),
                                  (axes[1], ori, "forearm orientation error", "deg")):
        med = np.nanmedian(data, axis=0)
        lo, hi = np.nanpercentile(data, [5, 95], axis=0)
        ax.fill_between(grid, lo, hi, color=EST_COLOR, alpha=0.15, linewidth=0, label="5–95 % of runs")
        ax.plot(grid, med, color=EST_COLOR, label="median")
        ax.set_ylabel(f"{label} [{unit}]")
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_title(f"Arm chain error vs time — {title}", loc="left")
    axes[1].set_xlabel("time since tracking started [s]")
    plotting._save(fig, path)


def plot_run(run, path, title):
    truth = run["truth"]
    v = run["valid"]
    t = truth["t"][v]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for i, (ax, name) in enumerate(zip(axes, ("x forward", "y left", "z up"))):
        ax.plot(t, truth["wrist"][v, i] * 100, color=TRUTH, linewidth=1.4, label="true wrist")
        ax.plot(t, run["est"][v, i] * 100, color=EST_COLOR, linewidth=1.2, label="estimated wrist")
        ax.set_ylabel(f"{name} [cm]")
    axes[0].legend(loc="upper right", fontsize=8, ncol=2)
    axes[0].set_title(f"Wrist position, one run — {title}", loc="left")
    axes[-1].set_xlabel("time [s]")
    plotting._save(fig, path)


# --------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    if not args.show:
        plotting.headless()
    if args.params:
        model, name = ImuErrorModel.from_json(args.params), args.params.stem
    else:
        model, name = PRESETS[args.model], args.model
    model = ImuErrorModel(**{**model.__dict__, "rate_hz": args.rate})
    out = args.out or HERE / "results" / f"arm_{name}"
    out.mkdir(parents=True, exist_ok=True)

    print(f"arm chain (case B), IMU '{name}' @ {args.rate:g} Hz, {args.runs} runs x {args.duration:g} s, "
          f"pose err {args.pose_err_deg:g}°, length err {args.length_err_cm:g} cm, "
          f"shoulder shift {args.shoulder_shift_cm:g} cm")
    runs = []
    for i in range(args.runs):
        runs.append(one_run(args, model, args.seed + i))
    track_len = min(r["tau"][r["valid"]][-1] for r in runs)
    grid = np.arange(0.0, track_len, GRID_DT_S)
    err = np.array([np.interp(grid, r["tau"][r["valid"]], r["err"][r["valid"]]) for r in runs])
    ori = np.array([np.interp(grid, r["tau"][r["valid"]], r["ori_err"][r["valid"]]) for r in runs])

    summary = {"overall_cm": {"median": float(np.median(err) * 100), "p95": float(np.percentile(err, 95) * 100)},
               "orientation_deg": {"median": float(np.median(ori)), "p95": float(np.percentile(ori, 95))},
               "at_cm": {}}
    lines = [f"{'':<14}{'median':>9}{'p95':>9}",
             f"{'whole session':<14}{summary['overall_cm']['median']:>8.2f} {summary['overall_cm']['p95']:>8.2f}  cm"]
    for h in HORIZONS_S:
        if h > grid[-1]:
            continue
        j = int(np.searchsorted(grid, h))
        med, p95 = np.median(err[:, j]) * 100, np.percentile(err[:, j], 95) * 100
        summary["at_cm"][f"{h:g}s"] = {"median": float(med), "p95": float(p95)}
        lines.append(f"{'at ' + format(h, 'g') + ' s':<14}{med:>8.2f} {p95:>8.2f}  cm")
    lines.append(f"{'forearm orient.':<14}{summary['orientation_deg']['median']:>8.2f} "
                 f"{summary['orientation_deg']['p95']:>8.2f}  deg")
    # Heading drift: growth of the error over the session, fitted per run.
    slopes = [np.polyfit(grid, e, 1)[0] * 100 * 60 for e in err]
    lines.append(f"error growth  {np.median(slopes):+8.2f} cm/min (median of runs)")
    lines.append(f"calibration   {runs[0]['report']}")
    text = "\n".join(lines)
    print(text)

    title = f"{name} IMU, pose err {args.pose_err_deg:g}°, shoulder shift {args.shoulder_shift_cm:g} cm"
    plot_error(grid, err, ori, out / "arm_error_vs_time.png", title)
    plot_run(runs[0], out / "arm_wrist_run0.png", title)
    (out / "arm_summary.txt").write_text(text + "\n")
    (out / "arm_summary.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                      "summary": summary}, indent=2) + "\n")
    print(f"results written to {out}")
    if args.show:
        plotting.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
