#!/usr/bin/env python3
"""Measure the host-observed XHAND sensor read rate and jitter.

The script talks directly to the Robotera SDK, performs no motor commands, and
stores timestamps in memory so disk I/O cannot perturb the timed acquisition.
After the run it writes a CSV, a text report, and a timing plot.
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


REQUIRED_DURATION_S = 600.0
REQUIRED_RATE_HZ = 80.0
MAX_ALLOWED_GAP_MS = 30.0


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
        self.device = sdk.XHandControl()
        self.args = args
        self.connected = False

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

    def read_state(self):
        reply, state = self.device.read_state(
            self.args.hand_id,
            self.args.force_update,
        )
        if reply.error_code != 0:
            raise RuntimeError(f"Lettura XHAND fallita: {reply.error_message}")

        # Touch one tactile value so this test fails if sensor_data is absent.
        try:
            tactile_probe = float(state.sensor_data[0].calc_force.fx)
        except (IndexError, TypeError, AttributeError) as exc:
            raise RuntimeError("Lo stato XHAND non contiene i dati tattili attesi.") from exc
        if not math.isfinite(tactile_probe):
            raise RuntimeError("Il sensore tattile ha restituito un valore non finito.")
        return state

    def close(self) -> None:
        if self.connected:
            self.device.close_device()
            self.connected = False
            print("XHAND disconnessa.")


def percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return math.nan
    position = (len(sorted_values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def analyze(
    completion_ns: list[int],
    read_duration_ns: list[int],
    *,
    requested_duration_s: float,
    completed_normally: bool,
    read_error_count: int,
    max_consecutive_errors_seen: int,
) -> dict[str, float | int | bool]:
    if len(completion_ns) < 2:
        raise RuntimeError("Servono almeno due letture per calcolare rate e jitter.")

    intervals_ms = [
        (end - start) / 1.0e6
        for start, end in zip(completion_ns, completion_ns[1:])
    ]
    read_durations_ms = [value / 1.0e6 for value in read_duration_ns]
    ordered_intervals = sorted(intervals_ms)
    elapsed_s = (completion_ns[-1] - completion_ns[0]) / 1.0e9
    effective_rate_hz = (len(completion_ns) - 1) / elapsed_s
    gaps_over_limit = sum(value > MAX_ALLOWED_GAP_MS for value in intervals_ms)

    duration_pass = completed_normally and requested_duration_s >= REQUIRED_DURATION_S
    rate_pass = effective_rate_hz >= REQUIRED_RATE_HZ
    gap_pass = max(intervals_ms) <= MAX_ALLOWED_GAP_MS
    read_error_pass = read_error_count == 0
    overall_pass = duration_pass and rate_pass and gap_pass and read_error_pass

    return {
        "sample_count": len(completion_ns),
        "observed_span_s": elapsed_s,
        "effective_rate_hz": effective_rate_hz,
        "mean_interval_ms": statistics.mean(intervals_ms),
        "median_interval_ms": statistics.median(intervals_ms),
        "std_interval_ms": statistics.pstdev(intervals_ms),
        "p95_interval_ms": percentile(ordered_intervals, 0.95),
        "p99_interval_ms": percentile(ordered_intervals, 0.99),
        "max_interval_ms": max(intervals_ms),
        "mean_read_duration_ms": statistics.mean(read_durations_ms),
        "p99_read_duration_ms": percentile(sorted(read_durations_ms), 0.99),
        "max_read_duration_ms": max(read_durations_ms),
        "gaps_over_30_ms": gaps_over_limit,
        "read_error_count": read_error_count,
        "max_consecutive_errors_seen": max_consecutive_errors_seen,
        "duration_pass": duration_pass,
        "rate_pass": rate_pass,
        "gap_pass": gap_pass,
        "read_error_pass": read_error_pass,
        "overall_pass": overall_pass,
    }


def write_csv(
    path: Path,
    start_ns: list[int],
    completion_ns: list[int],
    unix_completion_ns: list[int],
) -> None:
    first_completion = completion_ns[0]
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            (
                "sample_index",
                "time_s",
                "unix_time_s",
                "interval_ms",
                "read_duration_ms",
            )
        )
        previous_completion = None
        for index, (read_start, completion, unix_completion) in enumerate(
            zip(start_ns, completion_ns, unix_completion_ns)
        ):
            interval_ms = (
                ""
                if previous_completion is None
                else (completion - previous_completion) / 1.0e6
            )
            writer.writerow(
                (
                    index,
                    (completion - first_completion) / 1.0e9,
                    unix_completion / 1.0e9,
                    interval_ms,
                    (completion - read_start) / 1.0e6,
                )
            )
            previous_completion = completion


def write_error_csv(
    path: Path,
    acquisition_start_ns: int,
    errors: list[tuple[int, int, str]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(("error_index", "time_s", "unix_time_s", "message"))
        for index, (event_ns, unix_ns, message) in enumerate(errors):
            writer.writerow(
                (
                    index,
                    (event_ns - acquisition_start_ns) / 1.0e9,
                    unix_ns / 1.0e9,
                    message,
                )
            )


def report_lines(
    results: dict[str, float | int | bool],
    args: argparse.Namespace,
) -> list[str]:
    outcome = "PASS" if results["overall_pass"] else "FAIL"
    lines = [
        "XHAND sensor rate and jitter test",
        "=================================",
        f"Result: {outcome}",
        "",
        "Acceptance criteria:",
        f"  Duration: at least {REQUIRED_DURATION_S:.0f} s",
        f"  Effective rate: at least {REQUIRED_RATE_HZ:.2f} Hz",
        f"  Maximum gap: no more than {MAX_ALLOWED_GAP_MS:.2f} ms",
        "  SDK read errors: zero (data-integrity condition)",
        "",
        "Configuration:",
        f"  Requested duration: {args.duration_s:.3f} s",
        f"  Protocol: {args.protocol}",
        f"  Hand ID: {args.hand_id}",
        f"  force_update: {args.force_update}",
        f"  Warm-up: {args.warmup_s:.3f} s",
        "  Polling: unthrottled (next read starts immediately)",
        f"  Error retry delay: {args.error_retry_delay_ms:.3f} ms",
        f"  Abort after consecutive errors: {args.max_consecutive_errors}",
        "",
        "Measurements:",
        f"  Samples: {results['sample_count']}",
        f"  Observed timestamp span: {results['observed_span_s']:.6f} s",
        f"  Effective rate: {results['effective_rate_hz']:.6f} Hz",
        f"  Mean interval: {results['mean_interval_ms']:.6f} ms",
        f"  Median interval: {results['median_interval_ms']:.6f} ms",
        f"  Interval standard deviation: {results['std_interval_ms']:.6f} ms",
        f"  P95 interval: {results['p95_interval_ms']:.6f} ms",
        f"  P99 interval: {results['p99_interval_ms']:.6f} ms",
        f"  Maximum interval: {results['max_interval_ms']:.6f} ms",
        f"  Gaps over 30 ms: {results['gaps_over_30_ms']}",
        f"  Mean read_state duration: {results['mean_read_duration_ms']:.6f} ms",
        f"  P99 read_state duration: {results['p99_read_duration_ms']:.6f} ms",
        f"  Maximum read_state duration: {results['max_read_duration_ms']:.6f} ms",
        f"  SDK read errors: {results['read_error_count']}",
        f"  Maximum consecutive errors: {results['max_consecutive_errors_seen']}",
        "",
        "Criterion results:",
        f"  10-minute duration: {'PASS' if results['duration_pass'] else 'FAIL'}",
        f"  Rate >= 80 Hz: {'PASS' if results['rate_pass'] else 'FAIL'}",
        f"  No gap > 30 ms: {'PASS' if results['gap_pass'] else 'FAIL'}",
        f"  No SDK read errors: {'PASS' if results['read_error_pass'] else 'FAIL'}",
        "",
        "Measurement limitation:",
        "  The Robotera HandState_t API exposes no hardware timestamp or frame counter.",
        "  This report therefore measures host-observed read_state() completion cadence,",
        "  not the sensor's internal sampling clock.",
    ]
    return lines


def save_plot(
    path: Path,
    completion_ns: list[int],
    read_duration_ns: list[int],
    results: dict[str, float | int | bool],
) -> None:
    import matplotlib.pyplot as plt

    times_s = [(value - completion_ns[0]) / 1.0e9 for value in completion_ns]
    intervals_ms = [
        (end - start) / 1.0e6
        for start, end in zip(completion_ns, completion_ns[1:])
    ]
    read_durations_ms = [value / 1.0e6 for value in read_duration_ns]

    figure, axes = plt.subplots(3, 1, figsize=(14, 11))

    axes[0].plot(times_s[1:], intervals_ms, linewidth=0.7, color="tab:blue")
    axes[0].axhline(
        MAX_ALLOWED_GAP_MS,
        color="tab:red",
        linestyle="--",
        label="30 ms limit",
    )
    axes[0].set_ylabel("Inter-sample interval [ms]")
    axes[0].set_xlabel("Time [s]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(times_s, read_durations_ms, linewidth=0.7, color="tab:green")
    axes[1].set_ylabel("read_state duration [ms]")
    axes[1].set_xlabel("Time [s]")
    axes[1].grid(True, alpha=0.3)

    axes[2].hist(intervals_ms, bins=100, color="tab:blue", alpha=0.8)
    axes[2].axvline(
        MAX_ALLOWED_GAP_MS,
        color="tab:red",
        linestyle="--",
        label="30 ms limit",
    )
    axes[2].set_xlabel("Inter-sample interval [ms]")
    axes[2].set_ylabel("Count")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")

    outcome = "PASS" if results["overall_pass"] else "FAIL"
    figure.suptitle(
        f"XHAND sensor rate and jitter - {outcome} - "
        f"{results['effective_rate_hz']:.2f} Hz, "
        f"max gap {results['max_interval_ms']:.2f} ms"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Misura per 10 minuti frequenza e jitter delle letture tattili XHAND "
            "tramite Robotera SDK, senza ROS e senza muovere la mano."
        )
    )
    parser.add_argument("--duration-s", type=float, default=REQUIRED_DURATION_S)
    parser.add_argument("--warmup-s", type=float, default=2.0)
    parser.add_argument("--hand-id", type=int, default=0)
    parser.add_argument(
        "--protocol",
        choices=("EtherCAT", "RS485"),
        default="EtherCAT",
    )
    parser.add_argument(
        "--interface",
        default="",
        help="Interfaccia EtherCAT; vuota usa la prima rilevata.",
    )
    parser.add_argument("--serial-port", default="/dev/ttyUSB0")
    parser.add_argument("--baud-rate", type=int, default=3000000)
    parser.add_argument(
        "--force-update",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Passa force_update a read_state() (default: true).",
    )
    parser.add_argument(
        "--error-retry-delay-ms",
        type=float,
        default=20.0,
        help="Attesa dopo un errore SDK prima del retry (default: 20 ms).",
    )
    parser.add_argument(
        "--max-consecutive-errors",
        type=int,
        default=20,
        help="Interrompe dopo questo numero di errori consecutivi (default: 20).",
    )
    parser.add_argument("--output-dir", default="xhand_sensor_rate_logs")
    parser.add_argument("--prefix", default="xhand_sensor_rate_jitter")
    parser.add_argument("--no-plot", action="store_true")
    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    if args.duration_s <= 0.0:
        raise ValueError("--duration-s deve essere maggiore di zero.")
    if args.warmup_s < 0.0:
        raise ValueError("--warmup-s non può essere negativo.")
    if args.error_retry_delay_ms < 0.0:
        raise ValueError("--error-retry-delay-ms non può essere negativo.")
    if args.max_consecutive_errors <= 0:
        raise ValueError("--max-consecutive-errors deve essere maggiore di zero.")


def make_output_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = output_dir / f"{args.prefix}_{timestamp}"
    return (
        Path(f"{stem}.csv"),
        Path(f"{stem}_errors.csv"),
        Path(f"{stem}_report.txt"),
        Path(f"{stem}.png"),
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        validate_arguments(args)
        reader = XHandReader(args)
    except (ValueError, RuntimeError) as exc:
        print(f"[ERRORE] {exc}", file=sys.stderr)
        return 1

    csv_path, error_csv_path, report_path, plot_path = make_output_paths(args)
    stop_requested = False

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    read_start_ns: list[int] = []
    completion_ns: list[int] = []
    unix_completion_ns: list[int] = []
    read_errors: list[tuple[int, int, str]] = []
    completed_normally = False
    max_consecutive_errors_seen = 0
    acquisition_start_ns = 0

    try:
        reader.connect()
        if args.warmup_s > 0.0:
            print(f"Warm-up SDK: {args.warmup_s:g} s...")
            warmup_end_ns = time.perf_counter_ns() + round(args.warmup_s * 1.0e9)
            warmup_errors = 0
            while time.perf_counter_ns() < warmup_end_ns and not stop_requested:
                try:
                    reader.read_state()
                    warmup_errors = 0
                except RuntimeError as exc:
                    warmup_errors += 1
                    print(f"[WARN] Errore SDK durante il warm-up: {exc}", file=sys.stderr)
                    if warmup_errors >= args.max_consecutive_errors:
                        raise RuntimeError("Troppi errori SDK consecutivi durante il warm-up.")
                    time.sleep(args.error_retry_delay_ms / 1000.0)

        if not stop_requested:
            print(
                f"Acquisizione avviata per {args.duration_s:g} s senza "
                "rate limiting. "
                "Nessun output verrà stampato durante la misura."
            )
            print("Ctrl+C interrompe e salva un report parziale.")
            acquisition_start_ns = time.perf_counter_ns()
            acquisition_end_ns = acquisition_start_ns + round(args.duration_s * 1.0e9)
            retry_delay_ns = round(args.error_retry_delay_ms * 1.0e6)
            consecutive_errors = 0

            while not stop_requested:
                now_ns = time.perf_counter_ns()
                if now_ns >= acquisition_end_ns:
                    completed_normally = True
                    break

                start = time.perf_counter_ns()
                try:
                    reader.read_state()
                except RuntimeError as exc:
                    event_ns = time.perf_counter_ns()
                    read_errors.append((event_ns, time.time_ns(), str(exc)))
                    consecutive_errors += 1
                    max_consecutive_errors_seen = max(
                        max_consecutive_errors_seen,
                        consecutive_errors,
                    )
                    if consecutive_errors >= args.max_consecutive_errors:
                        print(
                            "[ERRORE] Limite di errori SDK consecutivi raggiunto; "
                            "interrompo la misura.",
                            file=sys.stderr,
                        )
                        break
                    if retry_delay_ns > 0:
                        time.sleep(retry_delay_ns / 1.0e9)
                    continue

                completion = time.perf_counter_ns()
                consecutive_errors = 0
                read_start_ns.append(start)
                completion_ns.append(completion)
                unix_completion_ns.append(time.time_ns())

    except KeyboardInterrupt:
        stop_requested = True
    except Exception as exc:
        print(f"[ERRORE] {exc}", file=sys.stderr)
    finally:
        reader.close()

    if len(completion_ns) < 2:
        print("[ERRORE] Dati insufficienti: nessun report creato.", file=sys.stderr)
        return 1

    read_duration_ns = [
        completion - start
        for start, completion in zip(read_start_ns, completion_ns)
    ]
    results = analyze(
        completion_ns,
        read_duration_ns,
        requested_duration_s=args.duration_s,
        completed_normally=completed_normally,
        read_error_count=len(read_errors),
        max_consecutive_errors_seen=max_consecutive_errors_seen,
    )

    write_csv(csv_path, read_start_ns, completion_ns, unix_completion_ns)
    write_error_csv(error_csv_path, acquisition_start_ns, read_errors)
    lines = report_lines(results, args)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"CSV: {csv_path}")
    print(f"Errori SDK CSV: {error_csv_path}")
    print(f"Report: {report_path}")

    if not args.no_plot:
        try:
            save_plot(plot_path, completion_ns, read_duration_ns, results)
            print(f"PNG: {plot_path}")
        except Exception as exc:
            print(f"[ERRORE] Creazione PNG fallita: {exc}", file=sys.stderr)
            return 1

    return 0 if results["overall_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
