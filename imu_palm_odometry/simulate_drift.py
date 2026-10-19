#!/usr/bin/env python3
"""Monte Carlo study of palm-position drift from double-integrated IMU data.

For each run a realistic palm trajectory is generated, a MEMS IMU with random
errors drawn from the chosen error model is simulated, and every estimator in
strapdown.py reconstructs the position. The script reports:

  * position error vs time (median and 5-95 % band over the runs)
  * time until the error exceeds --tolerance-cm
  * per-stroke error: displacement error of each single deliberate movement,
    which is what matters if the arm is driven in "clutch" / relative mode
  * optionally (--budget) which sensor error dominates the drift

Examples:
    python3 simulate_drift.py                                  # reach task, typical IMU
    python3 simulate_drift.py --scenario all --runs 20
    python3 simulate_drift.py --scenario pick_place --model calibrated --budget
    python3 simulate_drift.py --params results/rec_palm_imu_params.json   # measured glove
    python3 simulate_drift.py --animate --show
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from imu_model import ERROR_SOURCES, PRESETS, SCENARIOS, ImuErrorModel, make_scenario, simulate_imu  # noqa: E402
from strapdown import METHODS, EstimatorConfig, run_estimator  # noqa: E402
import plotting  # noqa: E402


GRID_DT_S = 0.05
HORIZONS_S = (1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="reach", choices=SCENARIOS + ("all",))
    ap.add_argument("--model", default="typical", choices=tuple(PRESETS), help="IMU error preset")
    ap.add_argument("--params", type=Path, help="JSON error model (e.g. from analyze_recording.py); overrides --model")
    ap.add_argument("--rate", type=float, help="override the IMU sample rate [Hz]")
    ap.add_argument("--duration", type=float, default=60.0, help="trajectory length incl. alignment [s]")
    ap.add_argument("--align-s", type=float, default=3.0, help="still time at start used for alignment [s]")
    ap.add_argument("--sway-mm", type=float, default=1.0, help="involuntary hand sway amplitude [mm]")
    ap.add_argument("--runs", type=int, default=30, help="Monte Carlo runs")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--tolerance-cm", type=float, default=2.0, help="acceptable position error [cm]")
    ap.add_argument("--budget", action="store_true", help="also run the per-error-source budget")
    ap.add_argument("--budget-runs", type=int, default=10)
    ap.add_argument("--animate", action="store_true", help="3D animation of the first run")
    ap.add_argument("--show", action="store_true", help="open the figures in windows")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="output folder (default results/sim_<scenario>_<model>)")
    return ap.parse_args()


def load_model(args) -> tuple[ImuErrorModel, str]:
    if args.params:
        model, name = ImuErrorModel.from_json(args.params), args.params.stem
    else:
        model, name = PRESETS[args.model], args.model
    if args.rate:
        model = ImuErrorModel(**{**model.__dict__, "rate_hz": args.rate})
    return model, name


def one_run(scenario, model, methods, args, seed):
    """Simulate one trajectory and return the truth plus every estimate on the IMU samples."""
    rng = np.random.default_rng(seed)
    traj = make_scenario(scenario, args.duration, model.rate_hz, rng, args.align_s, args.sway_mm)
    imu = simulate_imu(traj, model, rng)
    cfg = EstimatorConfig.from_model(model, align_s=args.align_s)
    p_true = traj.p[imu.idx]
    t_true = traj.t[imu.idx]
    out = {"traj": traj, "imu": imu, "t": t_true, "p_true": None, "est": {}}
    for m in methods:
        est = run_estimator(m, imu.t, imu.acc, imu.gyro, cfg)
        out["k0"] = est.k0
        out["est"][m] = est
    k0 = out["k0"]
    out["p_true"] = p_true - p_true[k0]
    out["tau"] = t_true - t_true[k0]
    return out


def stroke_errors(run, method) -> tuple[np.ndarray, np.ndarray]:
    """Displacement error and length of every deliberate movement in one run."""
    seg = run["traj"].segment_id[run["imu"].idx]
    p_est = run["est"][method].p
    p_true = run["p_true"]
    errs, lens = [], []
    for s in np.unique(seg[seg >= 0]):
        idx = np.flatnonzero(seg == s)
        i0, i1 = max(idx[0] - 1, 0), idx[-1]
        if i0 <= run["k0"]:
            continue
        d_true = p_true[i1] - p_true[i0]
        d_est = p_est[i1] - p_est[i0]
        errs.append(np.linalg.norm(d_est - d_true))
        lens.append(np.linalg.norm(d_true))
    return np.array(errs), np.array(lens)


def monte_carlo(scenario, model, methods, args, runs, seed0):
    grid = np.arange(0.0, args.duration - args.align_s, GRID_DT_S)
    err = {m: np.full((runs, len(grid)), np.nan) for m in methods}
    strokes = {m: ([], []) for m in methods}
    first = None
    for i in range(runs):
        run = one_run(scenario, model, methods, args, seed0 + i)
        if first is None:
            first = run
        valid = run["tau"] >= 0.0
        for m in methods:
            e = np.linalg.norm(run["est"][m].p - run["p_true"], axis=1)
            err[m][i] = np.interp(grid, run["tau"][valid], e[valid])
            se, sl = stroke_errors(run, m)
            strokes[m][0].extend(se)
            strokes[m][1].extend(sl)
    strokes = {m: (np.array(a), np.array(b)) for m, (a, b) in strokes.items()}
    return grid, err, strokes, first


def summarize(grid, err, strokes, tol_m):
    summary = {}
    for m, e in err.items():
        row = {"error_cm": {}}
        for h in HORIZONS_S:
            if h > grid[-1]:
                continue
            j = int(np.searchsorted(grid, h))
            row["error_cm"][f"{h:g}s"] = {
                "median": float(np.median(e[:, j]) * 100),
                "p95": float(np.percentile(e[:, j], 95) * 100),
            }
        exceed = []
        for r in e:
            hit = np.flatnonzero(r > tol_m)
            exceed.append(grid[hit[0]] if len(hit) else np.inf)
        row["time_to_tolerance_s_median"] = float(np.median(exceed))
        se, sl = strokes[m]
        if len(se):
            row["stroke_error_cm_median"] = float(np.median(se) * 100)
            row["stroke_error_cm_p95"] = float(np.percentile(se, 95) * 100)
            row["stroke_error_pct_of_length_median"] = float(np.median(se / np.maximum(sl, 1e-3)) * 100)
            row["n_strokes"] = int(len(se))
        summary[m] = row
    return summary


def format_table(summary, tol_cm) -> str:
    methods = list(summary)
    horizons = list(next(iter(summary.values()))["error_cm"])
    lines = []
    head = f"{'method':<8}" + "".join(f"{h:>16}" for h in horizons) + f"{'t>' + format(tol_cm, 'g') + 'cm':>10}{'stroke err':>18}"
    lines.append(head)
    lines.append("-" * len(head))
    for m in methods:
        r = summary[m]
        cells = "".join(
            f"{r['error_cm'][h]['median']:>8.2f}/{r['error_cm'][h]['p95']:<7.1f}" for h in horizons
        )
        t = r["time_to_tolerance_s_median"]
        tcell = "never" if not np.isfinite(t) else f"{t:.1f}s"
        if "stroke_error_cm_median" in r:
            scell = f"{r['stroke_error_cm_median']:.2f}cm ({r['stroke_error_pct_of_length_median']:.0f}%)"
        else:
            scell = "-"
        lines.append(f"{m:<8}{cells}{tcell:>10}{scell:>18}")
    lines.append("cells: median/p95 position error [cm] at time since tracking started; "
                 "stroke err: median error of one movement (relative to its length)")
    return "\n".join(lines)


def run_budget(scenario, model, methods, args, horizon_s):
    """Error at `horizon_s` with only one error source active at a time."""
    result = {}
    sources = ["integration floor"] + [s for s in ERROR_SOURCES if any(getattr(model, f) > 0 for f in ERROR_SOURCES[s])]
    for src in sources:
        if src == "integration floor":
            sub = ImuErrorModel(**{**PRESETS["ideal"].__dict__, "rate_hz": model.rate_hz})
        else:
            sub = model.only(src)
        grid, err, _, _ = monte_carlo(scenario, sub, methods, args, args.budget_runs, args.seed + 10_000)
        j = min(int(np.searchsorted(grid, horizon_s)), len(grid) - 1)
        result[src] = {m: float(np.median(err[m][:, j]) * 100) for m in methods}
        print(f"  budget {src:<20} " + "  ".join(f"{m}={v:8.2f}cm" for m, v in result[src].items()))
    return result


def main() -> int:
    args = parse_args()
    if not args.show:
        plotting.headless()
    model, model_name = load_model(args)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    scenarios = SCENARIOS if args.scenario == "all" else (args.scenario,)
    tol_m = args.tolerance_cm / 100.0
    combined = {}

    for scenario in scenarios:
        out = args.out or HERE / "results" / f"sim_{scenario}_{model_name}"
        if args.out and len(scenarios) > 1:
            out = args.out / scenario
        out.mkdir(parents=True, exist_ok=True)
        print(f"\n=== scenario '{scenario}', IMU model '{model_name}' @ {model.rate_hz:g} Hz, "
              f"{args.runs} runs x {args.duration:g} s ===")
        t0 = time.perf_counter()
        grid, err, strokes, first = monte_carlo(scenario, model, methods, args, args.runs, args.seed)
        summary = summarize(grid, err, strokes, tol_m)
        table = format_table(summary, args.tolerance_cm)
        print(table)
        print(f"({time.perf_counter() - t0:.1f} s)")

        report = {"scenario": scenario, "model": model_name, "model_params": model.__dict__,
                  "runs": args.runs, "duration_s": args.duration, "tolerance_cm": args.tolerance_cm,
                  "summary": summary}
        if args.budget:
            horizon = min(10.0, grid[-1])
            print(f"\nerror budget at {horizon:g} s (median of {args.budget_runs} runs, one source at a time):")
            report["budget_horizon_s"] = horizon
            report["budget_cm"] = run_budget(scenario, model, methods, args, horizon)
            plotting.plot_budget(report["budget_cm"], horizon, out / "error_budget.png",
                                 f"{scenario} · {model_name}")

        (out / "summary.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
        (out / "summary.txt").write_text(table + "\n")
        title = f"{scenario} · {model_name} IMU @ {model.rate_hz:g} Hz · {args.runs} runs"
        plotting.plot_error_vs_time(grid, err, tol_m, out / "error_vs_time.png", title)
        plotting.plot_trajectory(first, methods, out / "trajectory.png", title)
        if any(len(strokes[m][0]) for m in methods):
            plotting.plot_strokes(strokes, out / "stroke_error.png", title)
        if args.animate:
            plotting.animate_run(first, methods, out / "animation.gif", title, show=args.show)
        print(f"results written to {out}")
        combined[scenario] = summary

    if len(scenarios) > 1:
        plotting.plot_scenario_overview(combined, args.tolerance_cm,
                                        (args.out or HERE / "results") / f"overview_{model_name}.png", model_name)
    if args.show:
        plotting.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
