#!/usr/bin/env python3
"""Analyze a real WEART IMU recording made with record_weart_imu.py.

1. Sample rate, timestamp jitter and dropped samples.
2. Noise, bias and quantization from the still phase (Allan deviation when
   the still phase is long enough), written to <csv stem>_<point>_imu_params.json
   so simulate_drift.py --params can predict the drift of *this* sensor.
3. Optional --check-axes: finds the gyro axis order/signs that agree with the
   accelerometer (needed before trusting any integration; record slow wrist
   rotations about all axes while keeping the palm in place).
4. Runs every estimator on the recording and reports the drift. Without
   ground truth, use a protocol with a known answer:
     --return-to-start            the hand ended where it started (error = final position)
     --known-displacement-cm D    the hand ended D cm from the start (e.g. along a ruler)
   A long still recording needs neither: any estimated motion is drift.

Examples:
    python3 analyze_recording.py results/rec_20261019_101500.csv
    python3 analyze_recording.py rec.csv --return-to-start --show
    python3 analyze_recording.py rec.csv --check-axes
    python3 analyze_recording.py rec.csv --gyro-axes=-y,x,z --known-displacement-cm 30
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from imu_model import G, PRESETS, ImuErrorModel, so3_exp  # noqa: E402
from strapdown import METHODS, EstimatorConfig, run_estimator  # noqa: E402
import plotting  # noqa: E402
from weart_stream import axes_matrix, axes_spec, infer_tick_s, uniform_times  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--point", default=None, help="sensor to analyze (default: first in file)")
    ap.add_argument("--time-source", default="uniform", choices=("uniform", "sdk", "host"),
                    help="uniform: rebuilt from the arrival order (WEART SDK stamps overlap, see SampleClock)")
    ap.add_argument("--static-s", type=float, help="still phase length (default: rows labelled 'static')")
    ap.add_argument("--align-s", type=float, default=5.0, help="still time used for alignment [s]")
    ap.add_argument("--acc-axes", default="x,y,z", help="body axes as signed raw axes, e.g. -y,x,z")
    ap.add_argument("--gyro-axes", default="x,y,z", help="body axes as signed raw axes, e.g. -y,x,z")
    ap.add_argument("--check-axes", action="store_true", help="search the gyro axis convention")
    ap.add_argument("--return-to-start", action="store_true")
    ap.add_argument("--known-displacement-cm", type=float)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--out", type=Path, help="output folder (default: next to the CSV)")
    return ap.parse_args()


def load(path: Path, point: str | None):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("empty CSV")
    point = point or rows[0]["point"]
    rows = [r for r in rows if r["point"] == point]
    if not rows:
        raise SystemExit(f"no rows for point {point!r}")
    host = np.array([float(r["host_time_s"]) for r in rows])
    sdk = np.array([float(r["sdk_timestamp"]) for r in rows])
    acc = np.array([[float(r[f"acc_{a}_g"]) for a in "xyz"] for r in rows])
    gyro = np.array([[float(r[f"gyro_{a}_dps"]) for a in "xyz"] for r in rows])
    phase = np.array([r["phase"] for r in rows])
    # The SDK may deliver the same message twice: drop exact repeats.
    keep = np.ones(len(rows), bool)
    keep[1:] = ~((sdk[1:] == sdk[:-1]) & np.all(acc[1:] == acc[:-1], axis=1))
    return point, host[keep], sdk[keep], acc[keep], gyro[keep], phase[keep]


def choose_time(host, sdk, source: str):
    """Sample times in seconds (see weart_stream.SampleClock for why 'uniform')."""
    if source == "uniform":
        return uniform_times(host), "uniform grid at the measured rate (arrival order)"
    if source == "sdk":
        tick = infer_tick_s(host[-1] - host[0], sdk[-1] - sdk[0]) or 1e-3
        if np.any(np.diff(sdk) < 0):
            print("warning: SDK timestamps go backwards; use --time-source uniform")
        return (sdk - sdk[0]) * tick, f"sdk (1 tick = {tick:g} s)"
    return host - host[0], "host receive time"


def allan(x: np.ndarray, fs: float):
    """Overlapping Allan deviation per column."""
    n = len(x)
    ms = np.unique(np.logspace(0, np.log10(max(n // 10, 2)), 40).astype(int))
    theta = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0) / fs])
    taus, adev = [], []
    for m in ms:
        if 2 * m >= n:
            break
        d = theta[2 * m:] - 2 * theta[m:-m] + theta[:-2 * m]
        tau = m / fs
        taus.append(tau)
        adev.append(np.sqrt(np.mean(d**2, axis=0) / (2 * tau**2)))
    return np.array(taus), np.array(adev)


def resolution(x: np.ndarray) -> float:
    steps = []
    for col in x.T:
        u = np.unique(col)
        d = np.diff(u)
        d = d[d > 1e-12]
        if len(d):
            steps.append(float(d.min()))
    return min(steps) if steps else 0.0


def static_stats(t, acc, gyro, fs, report):
    """Noise/bias of a still segment (acc in m/s^2, gyro in rad/s)."""
    dur = t[-1] - t[0]
    acc_mean, gyro_mean = acc.mean(axis=0), gyro.mean(axis=0)
    acc_std, gyro_std = acc.std(axis=0, ddof=1), gyro.std(axis=0, ddof=1)
    norm = np.linalg.norm(acc, axis=1).mean()
    report.append(f"still segment: {dur:.1f} s, {len(t)} samples")
    report.append(f"  |acc| mean      : {norm / G:.4f} g   (1.0000 expected; deviation = scale/bias error)")
    report.append(f"  acc mean  [g]   : {np.round(acc_mean / G, 4)}")
    report.append(f"  acc std   [mg]  : {np.round(acc_std / G * 1e3, 2)}")
    report.append(f"  gyro bias [dps] : {np.round(np.rad2deg(gyro_mean), 3)}")
    report.append(f"  gyro std  [dps] : {np.round(np.rad2deg(gyro_std), 3)}")
    params = {
        "acc_noise_density": float(np.mean(acc_std) / np.sqrt(fs)),
        "gyro_noise_density": float(np.mean(gyro_std) / np.sqrt(fs)),
        "gyro_bias_sigma": float(np.linalg.norm(gyro_mean) / np.sqrt(3)),
        # One pose cannot separate accel bias from tilt: |f| - g is a lower bound.
        "acc_bias_sigma": float(max(abs(norm - G), PRESETS["typical"].acc_bias_sigma)),
    }
    taus = adevs = None
    if dur >= 30.0:
        ta, aa = allan(acc - acc_mean, fs)
        tg, ag = allan(gyro - gyro_mean, fs)
        taus, adevs = {"acc": ta, "gyro": tg}, {"acc": aa, "gyro": ag}
        for kind, tau, ad in (("acc", ta, aa), ("gyro", tg, ag)):
            mean_ad = ad.mean(axis=1)
            j = int(np.argmin(mean_ad))
            bias_instability = mean_ad[j] / 0.664
            rw = mean_ad[j] * np.sqrt(3.0 / tau[j])  # conservative bias random walk
            params[f"{kind}_bias_rw"] = float(rw)
            unit, scale = ("mg", 1e3 / G) if kind == "acc" else ("dps", np.rad2deg(1.0))
            report.append(f"  {kind} bias instability ≈ {bias_instability * scale:.4g} {unit} "
                          f"at τ = {tau[j]:.1f} s (Allan minimum)")
    else:
        report.append("  (record >= 30 s still, ideally 10 min, to get an Allan deviation)")
    return params, taus, adevs


def check_axes(t, acc, gyro, bias, report):
    """Rank the 48 signed axis permutations of the gyro by gravity consistency."""
    win = max(1, int(round(0.1 / np.median(np.diff(t)))))
    kernel = np.ones(win) / win
    lp = np.column_stack([np.convolve(acc[:, i], kernel, mode="same") for i in range(3)])
    calm = np.abs(np.linalg.norm(lp, axis=1) - G) < 1.0
    rot = np.rad2deg(np.linalg.norm(gyro, axis=1))
    if np.percentile(rot, 90) < 20.0:
        report.append("axis check: too little rotation in the recording (rotate the wrist about all axes)")
    restart = int(round(2.0 / np.median(np.diff(t))))
    scores = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            M = np.zeros((3, 3))
            for r, (c, s) in enumerate(zip(perm, signs)):
                M[r, c] = s
            w = (gyro - bias) @ M.T
            u = lp[0] / np.linalg.norm(lp[0])
            errs = []
            for k in range(1, len(t)):
                if k % restart == 0:
                    u = lp[k] / np.linalg.norm(lp[k])
                    continue
                u = so3_exp(-w[k - 1] * (t[k] - t[k - 1])) @ u
                if calm[k]:
                    m = lp[k] / np.linalg.norm(lp[k])
                    errs.append(np.degrees(np.arccos(np.clip(u @ m, -1.0, 1.0))))
            scores.append((float(np.mean(errs)) if errs else np.inf, axes_spec(M)))
    scores.sort()
    report.append("gyro axis check (mean gravity-direction mismatch, lower is better):")
    for s, spec in scores[:4]:
        report.append(f"  --gyro-axes={spec:<9} {s:6.2f} deg")
    ident = next(s for s, spec in scores if spec == "x,y,z")
    report.append(f"  identity x,y,z      {ident:6.2f} deg")
    return scores[0][1]


def main() -> int:
    args = parse_args()
    if not args.show:
        plotting.headless()
    point, host, sdk, acc_g, gyro_dps, phase = load(args.csv, args.point)
    t, time_desc = choose_time(host, sdk, args.time_source)
    acc = acc_g @ axes_matrix(args.acc_axes).T * G
    gyro = np.deg2rad(gyro_dps) @ axes_matrix(args.gyro_axes).T
    out = args.out or args.csv.parent
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.csv.stem}_{point}"
    report = [f"recording {args.csv.name}, point '{point}', {len(t)} samples, {t[-1]:.1f} s",
              f"time source: {time_desc}"]

    dt = np.diff(t)
    dt_med = float(np.median(dt))
    fs = 1.0 / dt_med
    gaps = dt > 1.5 * dt_med
    report.append(f"rate {fs:.1f} Hz, dt median {dt_med * 1e3:.2f} ms, dt std {dt.std() * 1e3:.2f} ms, "
                  f"max gap {dt.max() * 1e3:.1f} ms, gaps >1.5 dt: {gaps.mean() * 100:.2f} %")
    report.append(f"resolution: acc {resolution(acc_g) * 1e3:.3g} mg, gyro {resolution(gyro_dps):.3g} dps")

    if args.static_s is not None:
        still = t <= args.static_s
    else:
        still = phase == "static"
        if not still.any():
            still = t <= min(10.0, t[-1])
    params, taus, adevs = static_stats(t[still], acc[still], gyro[still], fs, report)
    model = ImuErrorModel(**{
        **PRESETS["typical"].__dict__, **params,
        "rate_hz": fs,
        "timestamp_res_s": float(np.min(dt[dt > 0])) if np.any(dt > 0) else 0.0,
        "timestamp_jitter_s": float(np.std(dt[~gaps])) if np.any(~gaps) else 0.0,
        "drop_prob": float(gaps.mean()),
    })
    params_path = out / f"{stem}_imu_params.json"
    model.to_json(params_path)
    report.append(f"error model written to {params_path.name} "
                  "(scale/misalignment terms keep the 'typical' preset: they need a multi-pose calibration)")
    if taus is not None:
        plotting.plot_allan(taus, adevs, out / f"{stem}_allan.png", point)

    if args.check_axes:
        best = check_axes(t[~still], acc[~still], gyro[~still], gyro[still].mean(axis=0), report)
        report.append(f"  -> re-run with --gyro-axes={best} if it differs from the current one")

    align_s = min(args.align_s, t[still][-1] if still.any() else args.align_s)
    cfg = EstimatorConfig.from_model(model, align_s=align_s)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    positions = {}
    report.append(f"\nposition estimates (aligned on the first {align_s:.1f} s):")
    report.append(f"{'method':<8}{'final [cm]':>28}{'|final|':>10}{'max |p|':>10}{'verdict':>34}")
    still_mask = None
    for m in methods:
        est = run_estimator(m, t, acc, gyro, cfg)
        positions[m] = est.p
        still_mask = est.stationary
        final = est.p[-1]
        line = (f"{m:<8}{np.array2string(final * 100, precision=1, suppress_small=True):>28}"
                f"{np.linalg.norm(final) * 100:>10.1f}{np.linalg.norm(est.p, axis=1).max() * 100:>10.1f}")
        if args.return_to_start:
            line += f"{'return error ' + format(np.linalg.norm(final) * 100, '.1f') + ' cm':>34}"
        elif args.known_displacement_cm is not None:
            e = np.linalg.norm(final) * 100 - args.known_displacement_cm
            line += f"{'length error ' + format(e, '+.1f') + ' cm':>34}"
        elif phase.size and np.all(phase == "static"):
            line += f"{'pure drift (hand was still)':>34}"
        report.append(line)
    report.append(f"detected still: {still_mask.mean() * 100:.0f} % of samples")
    report.append(f"\npredict this sensor in simulation:\n  python3 simulate_drift.py --params {params_path} --scenario all")

    plotting.plot_recording(t, positions, still_mask, out / f"{stem}_positions.png", f"{args.csv.name} [{point}]")
    text = "\n".join(report)
    print(text)
    (out / f"{stem}_report.txt").write_text(text + "\n")
    (out / f"{stem}_report.json").write_text(json.dumps({
        "point": point, "rate_hz": fs, "params": model.__dict__,
        "final_cm": {m: (p[-1] * 100).tolist() for m, p in positions.items()},
    }, indent=2) + "\n")
    if args.show:
        plotting.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
