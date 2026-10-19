#!/usr/bin/env python3
"""Matplotlib figures shared by simulate_drift.py and analyze_recording.py."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np


SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
TRUTH = "#0b0b0b"
# Categorical slots in fixed order; a method keeps its color in every figure.
METHOD_COLORS = {
    "naive": "#2a78d6",
    "damped": "#eb6834",
    "zupt": "#1baf7a",
    "ekf": "#6250d6",
}
AXIS_NAMES = ("x", "y", "z")

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "text.color": TEXT,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
    "font.size": 9,
})


def color(method: str) -> str:
    return METHOD_COLORS.get(method, TEXT_2)


def _save(fig, path: Path):
    fig.savefig(path, dpi=140, bbox_inches="tight")
    print(f"  figure: {path}")


def headless():
    """Render to files only (no window needed)."""
    plt.switch_backend("Agg")


def show():
    plt.show()


def plot_error_vs_time(grid, err, tol_m, path, title):
    fig, ax = plt.subplots(figsize=(9, 5))
    for m, e in err.items():
        e_cm = np.maximum(e * 100, 1e-3)
        med = np.median(e_cm, axis=0)
        lo, hi = np.percentile(e_cm, [5, 95], axis=0)
        ax.fill_between(grid, lo, hi, color=color(m), alpha=0.14, linewidth=0)
        ax.plot(grid, med, color=color(m), label=f"{m} (median, 5–95 % band)")
        ax.annotate(m, (grid[-1], med[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=9)
    ax.axhline(tol_m * 100, color=TEXT_2, linestyle="--", linewidth=1.0)
    ax.annotate(f"tolerance {tol_m * 100:g} cm", (grid[0], tol_m * 100), xytext=(2, 3),
                textcoords="offset points", color=TEXT_2, fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("time since tracking started [s]")
    ax.set_ylabel("palm position error [cm]")
    ax.set_title(f"Position error vs time — {title}", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(grid[0], grid[-1] * 1.06)
    _save(fig, path)


def plot_trajectory(run, methods, path, title, clip_m=0.3):
    """Ground truth vs estimates for one run. Axes are clipped around the truth."""
    t = run["tau"]
    pt = run["p_true"]
    lo = pt.min(axis=0) - clip_m
    hi = pt.max(axis=0) + clip_m

    fig = plt.figure(figsize=(13, 6.5))
    gs = fig.add_gridspec(3, 2, width_ratios=(1.1, 1.4))
    ax3 = fig.add_subplot(gs[:, 0], projection="3d")
    ax3.plot(*pt.T, color=TRUTH, linewidth=2.0, label="ground truth")
    for m in methods:
        pe = np.clip(run["est"][m].p, lo, hi)
        ax3.plot(*pe.T, color=color(m), linewidth=1.2, label=m)
    ax3.set_xlim(lo[0], hi[0]); ax3.set_ylim(lo[1], hi[1]); ax3.set_zlim(lo[2], hi[2])
    ax3.set_xlabel("x [m]"); ax3.set_ylabel("y [m]"); ax3.set_zlabel("z [m]")
    ax3.set_title("Palm path (first run, clipped)", loc="left")
    ax3.legend(loc="upper left", fontsize=8)

    for i in range(3):
        ax = fig.add_subplot(gs[i, 1])
        ax.plot(t, pt[:, i] * 100, color=TRUTH, linewidth=2.0, label="ground truth")
        for m in methods:
            ax.plot(t, run["est"][m].p[:, i] * 100, color=color(m), linewidth=1.2, label=m)
        still = run["est"][methods[-1]].stationary
        ax.fill_between(t, 0, 1, where=still, transform=ax.get_xaxis_transform(),
                        color=GRID, alpha=0.6, linewidth=0)
        ax.set_ylim(lo[i] * 100, hi[i] * 100)
        ax.set_ylabel(f"{AXIS_NAMES[i]} [cm]")
        if i == 0:
            ax.set_title("Per axis (grey = detected still)", loc="left")
            ax.legend(loc="upper right", fontsize=7, ncol=len(methods) + 1)
        if i == 2:
            ax.set_xlabel("time since tracking started [s]")
    fig.suptitle(title, x=0.01, ha="left", color=TEXT_2, fontsize=9)
    fig.tight_layout()
    _save(fig, path)


def plot_strokes(strokes, path, title):
    methods = [m for m in strokes if len(strokes[m][0])]
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(methods) + 1.8))
    data = [np.maximum(strokes[m][0] * 100, 1e-3) for m in methods]
    bp = ax.boxplot(data, vert=False, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops={"color": TEXT, "linewidth": 1.5})
    for patch, m in zip(bp["boxes"], methods):
        patch.set_facecolor(color(m)); patch.set_alpha(0.5); patch.set_edgecolor(color(m))
    ax.set_yticks(range(1, len(methods) + 1), methods)
    ax.set_xscale("log")
    ax.set_xlabel("displacement error of a single movement [cm] (box = 25–75 %, whiskers = 1.5 IQR)")
    ax.set_title(f"Per-stroke error (clutch / relative control) — {title}", loc="left")
    _save(fig, path)


def plot_budget(budget, horizon_s, path, title):
    sources = list(budget)
    methods = list(next(iter(budget.values())))
    fig, axes = plt.subplots(1, len(methods), figsize=(3.2 * len(methods), 0.35 * len(sources) + 1.6),
                             sharex=True, sharey=True, squeeze=False)
    for ax, m in zip(axes[0], methods):
        vals = np.maximum([budget[s][m] for s in sources], 1e-3)
        y = np.arange(len(sources))
        ax.barh(y, vals, color=color(m), height=0.6)
        for yi, v in zip(y, vals):
            ax.annotate(f"{v:.2g}", (v, yi), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=7, color=TEXT_2)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(m, loc="left")
        ax.set_xlabel(f"error at {horizon_s:g} s [cm]")
        ax.grid(axis="y", visible=False)
    axes[0][0].set_yticks(range(len(sources)), sources)
    axes[0][0].invert_yaxis()
    fig.suptitle(f"Error budget, one source active at a time — {title}", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    _save(fig, path)


def plot_scenario_overview(combined, tol_cm, path, model_name):
    scenarios = list(combined)
    methods = list(next(iter(combined.values())))
    horizon = "10s"
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(scenarios) + 1.8))
    for j, m in enumerate(methods):
        vals = [combined[s][m]["error_cm"].get(horizon, {}).get("median", np.nan) for s in scenarios]
        y = np.arange(len(scenarios)) + (j - (len(methods) - 1) / 2) * 0.15
        ax.scatter(np.maximum(vals, 1e-3), y, s=40, color=color(m), label=m, zorder=3,
                   edgecolors=SURFACE, linewidths=1.5)
    ax.axvline(tol_cm, color=TEXT_2, linestyle="--", linewidth=1.0)
    ax.set_yticks(range(len(scenarios)), scenarios)
    ax.set_ylim(len(scenarios) - 0.5, -0.5)
    ax.annotate(f"tolerance {tol_cm:g} cm", (tol_cm, -0.5), xytext=(3, -10),
                textcoords="offset points", color=TEXT_2, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel(f"median position error after {horizon} of tracking [cm]")
    ax.set_title(f"All scenarios — {model_name} IMU", loc="left", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=8, ncol=len(methods),
              handletextpad=0.2, columnspacing=1.2)
    _save(fig, path)


def plot_recording(t, positions, still, path, title, clip_m=1.0):
    """Estimated positions from a real recording (no ground truth)."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for i, ax in enumerate(axes):
        for m, p in positions.items():
            ax.plot(t, np.clip(p[:, i], -clip_m, clip_m) * 100, color=color(m), label=m, linewidth=1.2)
        ax.fill_between(t, 0, 1, where=still, transform=ax.get_xaxis_transform(),
                        color=GRID, alpha=0.6, linewidth=0)
        ax.set_ylabel(f"{AXIS_NAMES[i]} [cm]")
    axes[0].set_title(f"Estimated palm position — {title} (grey = detected still, clipped ±{clip_m:g} m)",
                      loc="left")
    axes[0].legend(loc="upper left", fontsize=8, ncol=len(positions))
    axes[-1].set_xlabel("time [s]")
    fig.tight_layout()
    _save(fig, path)


def plot_allan(taus, adevs, path, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (kind, unit) in zip(axes, (("acc", "m/s²"), ("gyro", "deg/s"))):
        for i, c in enumerate(("#2a78d6", "#eb6834", "#1baf7a")):
            tau, ad = taus[kind], adevs[kind][:, i]
            if kind == "gyro":
                ad = np.rad2deg(ad)
            ax.loglog(tau, ad, color=c, label=AXIS_NAMES[i], marker="o", markersize=3)
        ax.set_xlabel("averaging time τ [s]")
        ax.set_ylabel(f"Allan deviation [{unit}]")
        ax.set_title(f"{kind} — {title}", loc="left")
        ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, path)


def animate_run(run, methods, path, title, show=False, fps=20, clip_m=0.3):
    from matplotlib.animation import FuncAnimation, PillowWriter

    t = run["tau"]
    pt = run["p_true"]
    lo = pt.min(axis=0) - clip_m
    hi = pt.max(axis=0) + clip_m
    step = max(1, int(round((1.0 / fps) / max(np.median(np.diff(t)), 1e-4))))
    frames = range(0, len(t), step)

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection="3d")
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    trail_true, = ax.plot([], [], [], color=TRUTH, linewidth=1.5, label="ground truth")
    dot_true, = ax.plot([], [], [], "o", color=TRUTH, markersize=8)
    trails, dots = {}, {}
    for m in methods:
        trails[m], = ax.plot([], [], [], color=color(m), linewidth=1.0, label=m)
        dots[m], = ax.plot([], [], [], "o", color=color(m), markersize=8)
    label = ax.text2D(0.02, 0.95, "", transform=ax.transAxes, color=TEXT)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(title, loc="left", fontsize=9)

    def update(k):
        a = max(0, k - int(3.0 / max(np.median(np.diff(t)), 1e-4)))
        trail_true.set_data_3d(*pt[a:k + 1].T)
        dot_true.set_data_3d(*pt[k:k + 1].T)
        for m in methods:
            pe = np.clip(run["est"][m].p, lo, hi)
            trails[m].set_data_3d(*pe[a:k + 1].T)
            dots[m].set_data_3d(*pe[k:k + 1].T)
        errs = "  ".join(f"{m} {np.linalg.norm(run['est'][m].p[k] - pt[k]) * 100:.1f} cm" for m in methods)
        label.set_text(f"t = {t[k]:5.1f} s   {errs}")
        return [trail_true, dot_true, label, *trails.values(), *dots.values()]

    anim = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False)
    if show:
        fig._anim = anim  # keep a reference while the window is open
        return
    anim.save(path, writer=PillowWriter(fps=fps))
    print(f"  animation: {path}")
