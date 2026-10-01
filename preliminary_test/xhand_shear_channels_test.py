#!/usr/bin/env python3
"""Test XHAND shear channels during slow object slip from a pinch grasp.

The script positions thumb and index, closes them gradually around an inserted
object, records fingertip resultants, computes shear/normal, and checks whether
the ratio rise leads the normal drop by at least 50 ms.
"""

from __future__ import annotations

import argparse
import csv
import math
import signal
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path


FINGERS = ("thumb", "index", "middle", "ring", "little")
AXES = ("x", "y", "z")
FINGER_TO_SENSOR = {finger: index for index, finger in enumerate(FINGERS)}
TACTILE_SENSOR_IDS = tuple(range(0x11, 0x16))
MINIMUM_LEAD_S = 0.050
JOINT_COUNT = 12
JOINT_UPPER = (
    1.570, 1.570, 1.570, 0.174,
    1.919, 1.919, 1.919, 1.919,
    1.919, 1.919, 1.919, 1.919,
)
CONTROL_KP = 50
CONTROL_KI = 0
CONTROL_KD = 0
CONTROL_TORQUE_MAX = 300
CONTROL_MODE = 3


def load_xhand_sdk():
    try:
        from xhand_controller import xhand_control

        return xhand_control
    except ImportError:
        pass

    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    robotera_path = Path(f"/usr/local/lib/python{python_version}/dist-packages")
    if robotera_path.is_dir():
        sys.path.append(str(robotera_path))

    try:
        from xhand_controller import xhand_control
    except ImportError as exc:
        raise RuntimeError(
            "Modulo 'xhand_controller' non trovato né nell'ambiente corrente "
            f"né in {robotera_path}."
        ) from exc
    return xhand_control


class XHandReader:
    def __init__(self, args: argparse.Namespace):
        sdk = load_xhand_sdk()
        self.sdk = sdk
        self.device = sdk.XHandControl()
        self.args = args
        self.connected = False
        self.last_command: tuple[float, ...] | None = None

    def connect(self) -> None:
        if self.args.protocol == "EtherCAT":
            interfaces = list(self.device.enumerate_devices("EtherCAT"))
            interface = self.args.interface or (interfaces[0] if interfaces else "")
            if not interface:
                raise RuntimeError("Nessuna interfaccia EtherCAT XHAND trovata.")
            print(f"Interfacce EtherCAT rilevate: {interfaces}")
            print(f"Apro l'interfaccia: {interface}")
            reply = self.device.open_ethercat(interface)
        else:
            print(
                f"Apro la seriale: {self.args.serial_port} "
                f"@ {self.args.baud_rate} baud"
            )
            reply = self.device.open_serial(
                self.args.serial_port,
                self.args.baud_rate,
            )

        if reply.error_code != 0:
            raise RuntimeError(f"Connessione XHAND fallita: {reply.error_message}")
        self.connected = True
        print(f"XHAND connessa. Versione SDK: {self.device.get_sdk_version()}")

    def reset_tactile_sensors(self) -> None:
        for sensor_id in TACTILE_SENSOR_IDS:
            reply = self.device.reset_sensor(self.args.hand_id, sensor_id)
            if reply.error_code != 0:
                raise RuntimeError(
                    f"Reset sensore 0x{sensor_id:02x} fallito: {reply.error_message}"
                )

    def read_state(self):
        reply, state = self.device.read_state(
            self.args.hand_id,
            self.args.force_update,
        )
        if reply.error_code != 0:
            raise RuntimeError(f"Lettura XHAND fallita: {reply.error_message}")
        return state

    def read_joint_positions(self) -> tuple[float, ...]:
        state = self.read_state()
        positions = tuple(float(joint.position) for joint in state.finger_state)
        if len(positions) < JOINT_COUNT:
            raise RuntimeError(
                f"XHAND ha restituito {len(positions)} giunti, attesi {JOINT_COUNT}."
            )
        return positions[:JOINT_COUNT]

    def read_forces(self) -> dict[str, tuple[float, float, float]]:
        state = self.read_state()

        forces = {}
        for finger in self.args.fingers:
            sensor_index = FINGER_TO_SENSOR[finger]
            try:
                force = state.sensor_data[sensor_index].calc_force
            except (IndexError, TypeError, AttributeError) as exc:
                raise RuntimeError(f"Dati tattili mancanti per {finger}.") from exc
            vector = (float(force.fx), float(force.fy), float(force.fz))
            if not all(math.isfinite(value) for value in vector):
                raise RuntimeError(f"Forza non valida per {finger}: {vector}")
            forces[finger] = vector
        return forces

    def command_joint_positions(self, positions) -> None:
        positions = tuple(float(value) for value in positions)
        if len(positions) != JOINT_COUNT:
            raise ValueError(f"Il comando deve contenere {JOINT_COUNT} posizioni.")

        command = self.sdk.HandCommand_t()
        for joint_id, position in enumerate(positions):
            joint = command.finger_command[joint_id]
            joint.id = joint_id
            joint.kp = CONTROL_KP
            joint.ki = CONTROL_KI
            joint.kd = CONTROL_KD
            joint.position = position
            joint.tor_max = CONTROL_TORQUE_MAX
            joint.mode = CONTROL_MODE

        reply = self.device.send_command(self.args.hand_id, command)
        if reply.error_code != 0:
            raise RuntimeError(f"Comando XHAND fallito: {reply.error_message}")
        self.last_command = positions

    def move_smoothly(
        self,
        start: tuple[float, ...],
        target: tuple[float, ...],
        duration_s: float,
        rate_hz: float = 30.0,
    ) -> None:
        steps = max(1, round(duration_s * rate_hz))
        for step in range(1, steps + 1):
            alpha = step / steps
            command = tuple(
                initial + alpha * (final - initial)
                for initial, final in zip(start, target)
            )
            self.command_joint_positions(command)
            time.sleep(1.0 / rate_hz)

    def open_hand(self) -> None:
        if self.last_command is None:
            return
        self.move_smoothly(
            self.last_command,
            (0.0,) * JOINT_COUNT,
            self.args.motion_duration_s,
        )

    def close(self) -> None:
        if self.connected:
            self.device.close_device()
            self.connected = False
            print("XHAND disconnessa.")


def normal_and_shear(
    vector: tuple[float, float, float],
    normal_axis: str,
) -> tuple[float, float]:
    normal_index = AXES.index(normal_axis)
    normal = abs(vector[normal_index])
    shear = math.sqrt(
        sum(value * value for index, value in enumerate(vector) if index != normal_index)
    )
    return normal, shear


def pinch_ready_pose(args: argparse.Namespace) -> tuple[float, ...]:
    ready_flexion = 0.08
    return (
        args.thumb_opposition,
        JOINT_UPPER[1] * ready_flexion,
        JOINT_UPPER[2] * ready_flexion,
        args.index_adduction,
        JOINT_UPPER[4] * ready_flexion,
        JOINT_UPPER[5] * ready_flexion,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )


def pinch_grasp_pose(args: argparse.Namespace) -> tuple[float, ...]:
    return (
        args.thumb_opposition,
        JOINT_UPPER[1] * args.pinch_closure,
        JOINT_UPPER[2] * args.pinch_closure,
        args.index_adduction,
        JOINT_UPPER[4] * args.pinch_closure,
        JOINT_UPPER[5] * args.pinch_closure,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )


def moving_average(values: list[float], window: int) -> list[float]:
    if window <= 1:
        return list(values)
    result = []
    running_sum = 0.0
    for index, value in enumerate(values):
        running_sum += value
        if index >= window:
            running_sum -= values[index - window]
        count = min(index + 1, window)
        result.append(running_sum / count)
    return result


def first_sustained_crossing(
    times: list[float],
    values: list[float],
    *,
    start_time: float,
    threshold: float,
    above: bool,
    hold_samples: int,
) -> float | None:
    run_start = None
    run_length = 0
    for index, (timestamp, value) in enumerate(zip(times, values)):
        if timestamp < start_time:
            continue
        condition = value >= threshold if above else value <= threshold
        if condition:
            if run_start is None:
                run_start = index
            run_length += 1
            if run_length >= hold_samples:
                return times[run_start]
        else:
            run_start = None
            run_length = 0
    return None


def analyze(samples: list[dict], args: argparse.Namespace) -> dict:
    if len(samples) < 2:
        raise RuntimeError("Campioni insufficienti per l'analisi.")

    times = [sample["time_s"] for sample in samples]
    intervals = [end - start for start, end in zip(times, times[1:])]
    median_interval = statistics.median(intervals)
    effective_rate = (len(samples) - 1) / (times[-1] - times[0])

    baseline_samples = [sample for sample in samples if sample["phase"] == "baseline"]
    slide_samples = [sample for sample in samples if sample["phase"] == "slide"]
    if not baseline_samples or not slide_samples:
        raise RuntimeError("La registrazione non contiene entrambe le fasi baseline e slide.")

    # Ignore the first 20% of baseline while the grasp settles.
    baseline_start = len(baseline_samples) // 5
    stable_baseline = baseline_samples[baseline_start:]
    baseline_normal = statistics.median(
        sample["aggregate_normal"] for sample in stable_baseline
    )
    baseline_ratio = statistics.median(
        sample["aggregate_ratio"] for sample in stable_baseline
    )
    if baseline_normal < args.minimum_baseline_normal:
        raise RuntimeError(
            f"Forza normale di baseline troppo bassa ({baseline_normal:.4f}); "
            "il pinch grasp non è sufficientemente caricato."
        )

    smoothing_samples = max(1, round((args.smoothing_ms / 1000.0) / median_interval))
    hold_samples = max(1, round((args.hold_ms / 1000.0) / median_interval))
    normal_values = [sample["aggregate_normal"] for sample in samples]
    ratio_values = [sample["aggregate_ratio"] for sample in samples]
    smooth_normal = moving_average(normal_values, smoothing_samples)
    smooth_ratio = moving_average(ratio_values, smoothing_samples)

    ratio_threshold = baseline_ratio + args.ratio_rise_delta
    normal_threshold = baseline_normal * args.normal_drop_fraction
    slide_start_time = slide_samples[0]["time_s"]

    ratio_rise_time = first_sustained_crossing(
        times,
        smooth_ratio,
        start_time=slide_start_time,
        threshold=ratio_threshold,
        above=True,
        hold_samples=hold_samples,
    )
    normal_drop_time = first_sustained_crossing(
        times,
        smooth_normal,
        start_time=slide_start_time,
        threshold=normal_threshold,
        above=False,
        hold_samples=hold_samples,
    )

    lead_s = None
    if ratio_rise_time is not None and normal_drop_time is not None:
        lead_s = normal_drop_time - ratio_rise_time
    passed = lead_s is not None and lead_s >= MINIMUM_LEAD_S

    return {
        "times": times,
        "smooth_normal": smooth_normal,
        "smooth_ratio": smooth_ratio,
        "effective_rate_hz": effective_rate,
        "median_interval_ms": median_interval * 1000.0,
        "max_interval_ms": max(intervals) * 1000.0,
        "baseline_normal": baseline_normal,
        "baseline_ratio": baseline_ratio,
        "ratio_threshold": ratio_threshold,
        "normal_threshold": normal_threshold,
        "slide_start_time": slide_start_time,
        "ratio_rise_time": ratio_rise_time,
        "normal_drop_time": normal_drop_time,
        "lead_s": lead_s,
        "smoothing_samples": smoothing_samples,
        "hold_samples": hold_samples,
        "passed": passed,
    }


def write_csv(path: Path, samples: list[dict], fingers: list[str]) -> None:
    columns = ["sample_index", "time_s", "unix_time_s", "phase"]
    for finger in fingers:
        columns.extend(
            (
                f"{finger}_fx",
                f"{finger}_fy",
                f"{finger}_fz",
                f"{finger}_normal",
                f"{finger}_shear",
                f"{finger}_ratio",
            )
        )
    columns.extend(("aggregate_normal", "aggregate_shear", "aggregate_ratio"))

    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for index, sample in enumerate(samples):
            row = {"sample_index": index, **sample}
            writer.writerow(row)


def make_report(results: dict, args: argparse.Namespace, errors: list[str]) -> str:
    outcome = "PASS" if results["passed"] else "FAIL"
    ratio_time = results["ratio_rise_time"]
    normal_time = results["normal_drop_time"]
    lead_s = results["lead_s"]
    lines = [
        "XHAND shear channels test",
        "=========================",
        f"Result: {outcome}",
        "",
        "Criterion:",
        f"  Shear/normal ratio must lead normal-force drop by at least {MINIMUM_LEAD_S * 1000:.0f} ms.",
        "",
        "Configuration:",
        f"  Fingers: {', '.join(args.fingers)}",
        f"  Normal axis: F{args.normal_axis}",
        f"  Baseline duration: {args.baseline_s:.3f} s",
        f"  Slide duration: {args.slide_s:.3f} s",
        f"  Requested sample rate: {args.sample_rate_hz:.3f} Hz",
        f"  Pinch closure: {args.pinch_closure:.3f}",
        f"  Thumb opposition: {args.thumb_opposition:.3f} rad",
        f"  Index adduction: {args.index_adduction:.3f} rad",
        f"  Smoothing: {args.smoothing_ms:.3f} ms",
        f"  Sustained crossing: {args.hold_ms:.3f} ms",
        "",
        "Measurements:",
        f"  Effective sample rate: {results['effective_rate_hz']:.6f} Hz",
        f"  Median interval: {results['median_interval_ms']:.6f} ms",
        f"  Maximum interval: {results['max_interval_ms']:.6f} ms",
        f"  Baseline normal force: {results['baseline_normal']:.6f}",
        f"  Baseline shear/normal ratio: {results['baseline_ratio']:.6f}",
        f"  Ratio-rise threshold: {results['ratio_threshold']:.6f}",
        f"  Normal-drop threshold: {results['normal_threshold']:.6f}",
        f"  Ratio-rise time: {ratio_time:.6f} s" if ratio_time is not None else "  Ratio-rise time: not detected",
        f"  Normal-drop time: {normal_time:.6f} s" if normal_time is not None else "  Normal-drop time: not detected",
        f"  Lead: {lead_s * 1000.0:.3f} ms" if lead_s is not None else "  Lead: not available",
        f"  SDK read errors: {len(errors)}",
        "",
        "Interpretation:",
        "  Positive lead means the ratio rose before the normal force dropped.",
        "  A negative lead means the normal force dropped first.",
        "  Thresholds are analysis definitions and can be changed from the CLI.",
    ]
    if errors:
        lines.extend(("", "SDK errors:"))
        lines.extend(f"  {message}" for message in errors)
    return "\n".join(lines) + "\n"


def save_plot(path: Path, samples: list[dict], results: dict, args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    times = results["times"]
    figure, axes = plt.subplots(4, 1, figsize=(14, 14))

    for finger in args.fingers:
        axes[0].plot(times, [sample[f"{finger}_normal"] for sample in samples], label=f"{finger} normal")
        axes[0].plot(times, [sample[f"{finger}_shear"] for sample in samples], linestyle="--", label=f"{finger} shear")
    axes[0].set_ylabel("Force [SDK units]")
    axes[0].set_title("Per-finger channels")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", ncol=2)

    axes[1].plot(times, [sample["aggregate_normal"] for sample in samples], label="aggregate normal")
    axes[1].plot(times, [sample["aggregate_shear"] for sample in samples], label="aggregate shear")
    axes[1].axvline(results["slide_start_time"], color="gray", linestyle=":", label="slide prompt")
    axes[1].set_ylabel("Force [SDK units]")
    axes[1].set_title("Pinch aggregate")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    normal_fraction = [value / results["baseline_normal"] for value in results["smooth_normal"]]
    axes[2].plot(times, results["smooth_ratio"], label="shear / normal")
    axes[2].plot(times, normal_fraction, label="normal / baseline normal")
    axes[2].axhline(results["ratio_threshold"], color="tab:blue", linestyle="--", alpha=0.7)
    axes[2].axhline(args.normal_drop_fraction, color="tab:orange", linestyle="--", alpha=0.7)
    axes[2].set_ylabel("Normalized value")
    axes[2].set_title("Detection signals")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")

    axes[3].plot(times, results["smooth_ratio"], label="shear / normal")
    axes[3].plot(times, normal_fraction, label="normal / baseline normal")
    axes[3].axhline(results["ratio_threshold"], color="tab:blue", linestyle="--", alpha=0.7)
    axes[3].axhline(args.normal_drop_fraction, color="tab:orange", linestyle="--", alpha=0.7)
    axes[3].set_ylabel("Normalized value")
    axes[3].set_xlabel("Time [s]")
    axes[3].set_title("Event zoom")
    axes[3].grid(True, alpha=0.3)

    event_times = []
    for axis in axes[2:]:
        if results["ratio_rise_time"] is not None:
            axis.axvline(results["ratio_rise_time"], color="tab:blue", label="ratio rise")
            event_times.append(results["ratio_rise_time"])
        if results["normal_drop_time"] is not None:
            axis.axvline(results["normal_drop_time"], color="tab:orange", label="normal drop")
            event_times.append(results["normal_drop_time"])
    if event_times:
        zoom_start = max(results["slide_start_time"], min(event_times) - 0.4)
        zoom_end = min(times[-1], max(event_times) + 0.4)
        if zoom_end > zoom_start:
            axes[3].set_xlim(zoom_start, zoom_end)
    axes[3].legend(loc="upper right")

    outcome = "PASS" if results["passed"] else "FAIL"
    lead_text = (
        f"lead={results['lead_s'] * 1000.0:.1f} ms"
        if results["lead_s"] is not None
        else "lead unavailable"
    )
    figure.suptitle(f"XHAND shear channels - {outcome} - {lead_text}")
    figure.tight_layout(rect=(0, 0, 1, 0.975))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Registra normal e shear mentre un oggetto viene sfilato lentamente "
            "da un pinch grasp comandato tra pollice e indice."
        )
    )
    parser.add_argument("--normal-axis", choices=AXES, default="z")
    parser.add_argument("--baseline-s", type=float, default=3.0)
    parser.add_argument("--slide-s", type=float, default=10.0)
    parser.add_argument("--sample-rate-hz", type=float, default=80.0)
    parser.add_argument("--ratio-rise-delta", type=float, default=0.10)
    parser.add_argument("--normal-drop-fraction", type=float, default=0.90)
    parser.add_argument("--minimum-baseline-normal", type=float, default=2.0)
    parser.add_argument("--smoothing-ms", type=float, default=25.0)
    parser.add_argument("--hold-ms", type=float, default=25.0)
    parser.add_argument(
        "--pinch-closure",
        type=float,
        default=0.45,
        help="Chiusura normalizzata di pollice e indice, 0-0.8 (default: 0.45).",
    )
    parser.add_argument(
        "--thumb-opposition",
        type=float,
        default=1.0,
        help="Posizione in radianti dell'opposizione del pollice (default: 1.0).",
    )
    parser.add_argument(
        "--index-adduction",
        type=float,
        default=0.0,
        help="Posizione in radianti dell'ab/adduzione indice (default: 0.0).",
    )
    parser.add_argument(
        "--motion-duration-s",
        type=float,
        default=2.0,
        help="Durata dei movimenti pinch-ready, chiusura e apertura (default: 2).",
    )
    parser.add_argument(
        "--grasp-settle-s",
        type=float,
        default=2.0,
        help="Attesa dopo la chiusura prima della baseline (default: 2).",
    )
    parser.add_argument("--hand-id", type=int, default=0)
    parser.add_argument("--protocol", choices=("EtherCAT", "RS485"), default="EtherCAT")
    parser.add_argument("--interface", default="")
    parser.add_argument("--serial-port", default="/dev/ttyUSB0")
    parser.add_argument("--baud-rate", type=int, default=3000000)
    parser.add_argument(
        "--force-update",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--reset-sensors",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Azzera i sensori nella posa pinch-ready prima di inserire l'oggetto.",
    )
    parser.add_argument("--non-interactive", action="store_true")
    parser.add_argument("--output-dir", default="xhand_shear_test_logs")
    parser.add_argument("--prefix", default="xhand_shear_channels")
    parser.add_argument("--no-plot", action="store_true")
    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    if args.baseline_s <= 0.0 or args.slide_s <= 0.0:
        raise ValueError("--baseline-s e --slide-s devono essere maggiori di zero.")
    if args.sample_rate_hz <= 0.0:
        raise ValueError("--sample-rate-hz deve essere maggiore di zero.")
    if args.ratio_rise_delta <= 0.0:
        raise ValueError("--ratio-rise-delta deve essere maggiore di zero.")
    if not 0.0 < args.normal_drop_fraction < 1.0:
        raise ValueError("--normal-drop-fraction deve essere compreso tra 0 e 1.")
    if args.smoothing_ms < 0.0 or args.hold_ms < 0.0:
        raise ValueError("--smoothing-ms e --hold-ms non possono essere negativi.")
    if not 0.0 < args.pinch_closure <= 0.8:
        raise ValueError("--pinch-closure deve essere maggiore di 0 e non superiore a 0.8.")
    if not 0.0 <= args.thumb_opposition <= JOINT_UPPER[0]:
        raise ValueError("--thumb-opposition è fuori dai limiti del giunto.")
    if not -JOINT_UPPER[3] <= args.index_adduction <= JOINT_UPPER[3]:
        raise ValueError("--index-adduction è fuori dai limiti del giunto.")
    if args.motion_duration_s <= 0.0 or args.grasp_settle_s < 0.0:
        raise ValueError("Durata movimento e assestamento non valide.")


def output_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    directory = Path(args.output_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = directory / f"{args.prefix}_{timestamp}"
    return Path(f"{stem}.csv"), Path(f"{stem}_report.txt"), Path(f"{stem}.png")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.fingers = ["thumb", "index"]
    try:
        validate_arguments(args)
        reader = XHandReader(args)
    except (ValueError, RuntimeError) as exc:
        print(f"[ERRORE] {exc}", file=sys.stderr)
        return 1

    csv_path, report_path, plot_path = output_paths(args)
    stop_requested = False

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    samples = []
    errors = []

    try:
        reader.connect()
        initial_pose = reader.read_joint_positions()
        ready_pose = pinch_ready_pose(args)
        grasp_pose = pinch_grasp_pose(args)
        print("Porto pollice e indice nella posa pinch-ready...")
        reader.move_smoothly(
            initial_pose,
            ready_pose,
            args.motion_duration_s,
        )

        if args.reset_sensors:
            reader.reset_tactile_sensors()
            print("Sensori azzerati nella posa senza contatto.")

        print("Inserisci ora l'oggetto tra pollice e indice.")
        if args.non_interactive:
            print("La chiusura inizierà automaticamente tra 5 secondi...")
            time.sleep(5.0)
        else:
            input("Premi Invio quando l'oggetto è in posizione...")

        print("Chiudo gradualmente il pinch...")
        reader.move_smoothly(
            ready_pose,
            grasp_pose,
            args.motion_duration_s,
        )
        if args.grasp_settle_s > 0.0:
            print(f"Attendo {args.grasp_settle_s:g} s per l'assestamento del grasp...")
            time.sleep(args.grasp_settle_s)

        start_ns = time.perf_counter_ns()
        baseline_end_ns = start_ns + round(args.baseline_s * 1.0e9)
        test_end_ns = baseline_end_ns + round(args.slide_s * 1.0e9)
        period_ns = round(1.0e9 / args.sample_rate_hz)
        next_read_ns = start_ns
        slide_announced = False
        consecutive_errors = 0

        print(f"Registro la baseline per {args.baseline_s:g} secondi...")
        while not stop_requested:
            now_ns = time.perf_counter_ns()
            if now_ns >= test_end_ns:
                break
            if now_ns >= baseline_end_ns and not slide_announced:
                print("\aINIZIA ORA A SFILARE LENTAMENTE L'OGGETTO.", flush=True)
                slide_announced = True
            if now_ns < next_read_ns:
                time.sleep((next_read_ns - now_ns) / 1.0e9)

            try:
                forces = reader.read_forces()
            except RuntimeError as exc:
                errors.append(str(exc))
                consecutive_errors += 1
                if consecutive_errors >= 20:
                    raise RuntimeError("Troppi errori SDK consecutivi.") from exc
                time.sleep(0.02)
                next_read_ns = time.perf_counter_ns()
                continue
            completion_ns = time.perf_counter_ns()
            consecutive_errors = 0
            phase = "baseline" if completion_ns < baseline_end_ns else "slide"
            sample = {
                "time_s": (completion_ns - start_ns) / 1.0e9,
                "unix_time_s": time.time(),
                "phase": phase,
            }
            aggregate_normal = 0.0
            aggregate_shear = 0.0
            for finger in args.fingers:
                vector = forces[finger]
                normal, shear = normal_and_shear(vector, args.normal_axis)
                ratio = shear / max(normal, 1.0e-9)
                sample[f"{finger}_fx"] = vector[0]
                sample[f"{finger}_fy"] = vector[1]
                sample[f"{finger}_fz"] = vector[2]
                sample[f"{finger}_normal"] = normal
                sample[f"{finger}_shear"] = shear
                sample[f"{finger}_ratio"] = ratio
                aggregate_normal += normal
                aggregate_shear += shear
            sample["aggregate_normal"] = aggregate_normal
            sample["aggregate_shear"] = aggregate_shear
            sample["aggregate_ratio"] = aggregate_shear / max(aggregate_normal, 1.0e-9)
            samples.append(sample)

            next_read_ns += period_ns
            if next_read_ns < completion_ns:
                next_read_ns = completion_ns

    except KeyboardInterrupt:
        stop_requested = True
    except Exception as exc:
        print(f"[ERRORE] {exc}", file=sys.stderr)
    finally:
        if reader.connected and reader.last_command is not None:
            try:
                print("Riapro la mano...")
                reader.open_hand()
            except Exception as exc:
                print(f"[ERRORE] Apertura finale fallita: {exc}", file=sys.stderr)
        reader.close()

    if len(samples) < 2:
        print("[ERRORE] Dati insufficienti; nessun output creato.", file=sys.stderr)
        return 1

    write_csv(csv_path, samples, args.fingers)
    try:
        results = analyze(samples, args)
    except RuntimeError as exc:
        print(f"[ERRORE] Analisi fallita: {exc}", file=sys.stderr)
        print(f"CSV salvato: {csv_path}")
        return 1

    report = make_report(results, args, errors)
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"CSV: {csv_path}")
    print(f"Report: {report_path}")

    if not args.no_plot:
        try:
            save_plot(plot_path, samples, results, args)
            print(f"PNG: {plot_path}")
        except Exception as exc:
            print(f"[ERRORE] Creazione PNG fallita: {exc}", file=sys.stderr)
            return 1

    return 0 if results["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
