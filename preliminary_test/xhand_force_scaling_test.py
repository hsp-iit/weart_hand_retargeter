#!/usr/bin/env python3
"""Acquire XHAND tactile forces directly from the Robotera SDK.

The script records the resultant force and all 120 taxels for each fingertip.
It does not use ROS and creates plots only after the acquisition has finished.
"""

from __future__ import annotations

import argparse
import csv
import math
import select
import signal
import statistics
import sys
import termios
import threading
import time
import tty
from array import array
from datetime import datetime
from pathlib import Path


FINGERS = ("thumb", "index", "middle", "ring", "little")
AXES = ("fx", "fy", "fz")
TACTILE_SENSOR_IDS = tuple(range(0x11, 0x16))
TAXELS_PER_FINGER = 120
JOINT_COUNT = 12
JOINT_UPPER = (
    1.570, 1.570, 1.570, 0.174,
    1.919, 1.919, 1.919, 1.919,
    1.919, 1.919, 1.919, 1.919,
)
MOVEMENT_KP = 50
MOVEMENT_KI = 0
MOVEMENT_KD = 0
MOVEMENT_TORQUE_MAX = 300
MOVEMENT_CONTROL_MODE = 3


def magnitude(vector: tuple[float, float, float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def movement_target(elapsed_s: float, scale: float) -> tuple[float, ...]:
    """Generate alternating slow/fast, synchronous/staggered hand motion."""
    stage_duration_s = 30.0
    completed_stages = int(elapsed_s // stage_duration_s)
    local_time_s = elapsed_s - completed_stages * stage_duration_s
    slow_stages = (completed_stages + 1) // 2
    fast_stages = completed_stages // 2
    frequency_hz = 0.08 if completed_stages % 2 == 0 else 0.65
    completed_cycles = (
        slow_stages * stage_duration_s * 0.08
        + fast_stages * stage_duration_s * 0.65
    )
    phase = 2.0 * math.pi * (completed_cycles + frequency_hz * local_time_s)

    stagger = max(0.0, min(1.0, (elapsed_s - 60.0) / 5.0))
    finger_phases = tuple(stagger * value for value in (0.0, 0.7, 1.4, 2.1, 2.8))
    closures = tuple(
        0.5 - 0.5 * math.cos(phase + finger_phase)
        for finger_phase in finger_phases
    )
    thumb, index, middle, ring, little = closures

    # q0 and q3 exercise the available rotation/adduction axes. The remaining
    # joints flex the fingers without reaching the mechanical limits.
    thumb_opposition = 0.20 + 0.50 * (0.5 + 0.5 * math.sin(phase * 0.5))
    index_adduction = 0.12 * math.sin(phase * 0.7)
    flex_scale = 0.72 * scale
    return (
        thumb_opposition * scale,
        JOINT_UPPER[1] * flex_scale * thumb,
        JOINT_UPPER[2] * flex_scale * thumb,
        index_adduction * scale,
        JOINT_UPPER[4] * flex_scale * index,
        JOINT_UPPER[5] * flex_scale * index,
        JOINT_UPPER[6] * flex_scale * middle,
        JOINT_UPPER[7] * flex_scale * middle,
        JOINT_UPPER[8] * flex_scale * ring,
        JOINT_UPPER[9] * flex_scale * ring,
        JOINT_UPPER[10] * flex_scale * little,
        JOINT_UPPER[11] * flex_scale * little,
    )


def load_xhand_sdk():
    try:
        from xhand_controller import xhand_control

        return xhand_control
    except ImportError:
        pass

    # Robotera installs the SDK system-wide. Pixi uses the same Python version,
    # but does not include /usr/local/lib/.../dist-packages in sys.path.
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


def load_plot_libraries():
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        return None, None, exc
    return plt, np, None


class KeyboardReset:
    """Detect Shift+X without blocking the acquisition loop."""

    def __init__(self):
        self.reset_requested = threading.Event()
        self.stop_requested = threading.Event()
        self.thread: threading.Thread | None = None
        self.terminal_fd: int | None = None
        self.original_settings = None

    def start(self) -> bool:
        if not sys.stdin.isatty():
            return False

        self.terminal_fd = sys.stdin.fileno()
        self.original_settings = termios.tcgetattr(self.terminal_fd)
        tty.setcbreak(self.terminal_fd)
        self.thread = threading.Thread(target=self._listen, daemon=True)
        self.thread.start()
        return True

    def _listen(self) -> None:
        while not self.stop_requested.is_set():
            ready, _, _ = select.select([sys.stdin], [], [], 0.1)
            if ready and sys.stdin.read(1) == "X":
                self.reset_requested.set()

    def consume_reset_request(self) -> bool:
        if not self.reset_requested.is_set():
            return False
        self.reset_requested.clear()
        return True

    def close(self) -> None:
        self.stop_requested.set()
        if self.thread is not None:
            self.thread.join(timeout=0.3)
        if self.terminal_fd is not None and self.original_settings is not None:
            termios.tcsetattr(
                self.terminal_fd,
                termios.TCSADRAIN,
                self.original_settings,
            )
        self.terminal_fd = None
        self.original_settings = None


class XHand:
    """SDK operations used by the acquisition."""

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

    def read_tactile_data(self):
        state = self.read_state()

        resultants = {}
        taxels = {}
        for sensor_index, finger in enumerate(FINGERS):
            try:
                sensor = state.sensor_data[sensor_index]
                calculated_force = sensor.calc_force
                raw_forces = sensor.raw_force
            except (IndexError, TypeError, AttributeError) as exc:
                raise RuntimeError(
                    f"Il sensore {sensor_index} ({finger}) non è presente nello stato XHAND."
                ) from exc

            resultant = (
                float(calculated_force.fx),
                float(calculated_force.fy),
                float(calculated_force.fz),
            )
            finger_taxels = tuple(
                (float(taxel.fx), float(taxel.fy), float(taxel.fz))
                for taxel in raw_forces
            )

            if len(finger_taxels) != TAXELS_PER_FINGER:
                raise RuntimeError(
                    f"{finger}: ricevuti {len(finger_taxels)} taxel, "
                    f"attesi {TAXELS_PER_FINGER}."
                )
            if not all(math.isfinite(value) for value in resultant):
                raise RuntimeError(f"Forza risultante non valida per {finger}.")
            if not all(
                math.isfinite(value)
                for taxel_vector in finger_taxels
                for value in taxel_vector
            ):
                raise RuntimeError(f"Valore taxel non valido per {finger}.")

            resultants[finger] = resultant
            taxels[finger] = finger_taxels

        return resultants, taxels

    def command_joint_positions(self, positions) -> None:
        positions = tuple(float(value) for value in positions)
        if len(positions) != JOINT_COUNT:
            raise ValueError(f"Il comando deve contenere {JOINT_COUNT} posizioni.")

        command = self.sdk.HandCommand_t()
        for joint_id, position in enumerate(positions):
            joint = command.finger_command[joint_id]
            joint.id = joint_id
            joint.kp = MOVEMENT_KP
            joint.ki = MOVEMENT_KI
            joint.kd = MOVEMENT_KD
            joint.position = position
            joint.tor_max = MOVEMENT_TORQUE_MAX
            joint.mode = MOVEMENT_CONTROL_MODE

        reply = self.device.send_command(self.args.hand_id, command)
        if reply.error_code != 0:
            raise RuntimeError(f"Comando XHAND fallito: {reply.error_message}")
        self.last_command = positions

    def return_to_open_pose(self, duration_s: float = 1.5, rate_hz: float = 30.0) -> None:
        if not self.connected or self.last_command is None:
            return

        start = self.last_command
        steps = max(1, round(duration_s * rate_hz))
        for step in range(1, steps + 1):
            remaining = 1.0 - step / steps
            self.command_joint_positions(value * remaining for value in start)
            time.sleep(1.0 / rate_hz)

    def reset_tactile_sensors(self) -> None:
        for sensor_id in TACTILE_SENSOR_IDS:
            reply = self.device.reset_sensor(self.args.hand_id, sensor_id)
            if reply.error_code != 0:
                raise RuntimeError(
                    f"Reset del sensore 0x{sensor_id:02x} fallito: "
                    f"{reply.error_message}"
                )

    def close(self) -> None:
        if self.connected:
            self.device.close_device()
            self.connected = False
            print("XHAND disconnessa.")


class ForceRecorder:
    """Keep acquired resultant and taxel data in compact memory buffers."""

    def __init__(self, args: argparse.Namespace, output_stem: Path):
        self.args = args
        self.output_stem = output_stem
        self.hand = XHand(args)
        self.stop_requested = False
        self.mark_next_sample_as_reset = False

        self.times = array("d")
        self.unix_times = array("d")
        self.reset_markers = array("b")
        self.reset_times = array("d")
        self.resultant_history = {finger: array("f") for finger in FINGERS}
        self.taxel_history = {finger: array("f") for finger in FINGERS}

    @property
    def resultant_csv_path(self) -> Path:
        return Path(f"{self.output_stem}_resultants.csv")

    def taxel_csv_path(self, finger: str) -> Path:
        return Path(f"{self.output_stem}_taxels_{finger}.csv")

    @staticmethod
    def resultant_columns() -> list[str]:
        columns = ["time_s", "unix_time_s", "sensor_reset"]
        for finger in FINGERS:
            columns.extend(f"{finger}_{axis}" for axis in AXES)
            columns.append(f"{finger}_magnitude")
        return columns

    @staticmethod
    def taxel_columns() -> list[str]:
        columns = ["time_s", "unix_time_s", "sensor_reset"]
        for taxel_index in range(TAXELS_PER_FINGER):
            prefix = f"taxel_{taxel_index:03d}"
            columns.extend(f"{prefix}_{axis}" for axis in AXES)
            columns.append(f"{prefix}_magnitude")
        return columns

    def open(self) -> None:
        self.hand.connect()

    def reset_sensors(self) -> None:
        self.hand.reset_tactile_sensors()
        self.mark_next_sample_as_reset = True
        print("Sensori tattili azzerati tramite SDK (Shift+X).")

    def record_one_sample(self, elapsed_s: float) -> dict[str, float]:
        resultants, taxels = self.hand.read_tactile_data()
        unix_time = time.time()
        reset_marker = int(self.mark_next_sample_as_reset)
        self.mark_next_sample_as_reset = False

        self.times.append(elapsed_s)
        self.unix_times.append(unix_time)
        self.reset_markers.append(reset_marker)
        if reset_marker:
            self.reset_times.append(elapsed_s)

        magnitudes = {}
        for finger in FINGERS:
            vector = resultants[finger]
            self.resultant_history[finger].extend(vector)
            force_magnitude = magnitude(vector)
            magnitudes[finger] = force_magnitude

        for finger in FINGERS:
            for vector in taxels[finger]:
                self.taxel_history[finger].extend(vector)

        return magnitudes

    def save_csv_files(self) -> None:
        """Write all buffered samples after the timed acquisition has stopped."""
        with self.resultant_csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(self.resultant_columns())
            for sample_index, elapsed_s in enumerate(self.times):
                row = [
                    elapsed_s,
                    self.unix_times[sample_index],
                    self.reset_markers[sample_index],
                ]
                vector_offset = sample_index * 3
                for finger in FINGERS:
                    history = self.resultant_history[finger]
                    vector = tuple(history[vector_offset : vector_offset + 3])
                    row.extend((*vector, magnitude(vector)))
                writer.writerow(row)

        values_per_sample = TAXELS_PER_FINGER * 3
        for finger in FINGERS:
            with self.taxel_csv_path(finger).open(
                "w", newline="", encoding="utf-8"
            ) as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(self.taxel_columns())
                history = self.taxel_history[finger]
                for sample_index, elapsed_s in enumerate(self.times):
                    row = [
                        elapsed_s,
                        self.unix_times[sample_index],
                        self.reset_markers[sample_index],
                    ]
                    sample_offset = sample_index * values_per_sample
                    for taxel_index in range(TAXELS_PER_FINGER):
                        vector_offset = sample_offset + taxel_index * 3
                        vector = tuple(history[vector_offset : vector_offset + 3])
                        row.extend((*vector, magnitude(vector)))
                    writer.writerow(row)

    def close(self) -> None:
        self.hand.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Registra risultanti e singoli taxel della XHAND direttamente dal "
            "Robotera SDK. I grafici vengono creati al termine dell'acquisizione."
        )
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=None,
        help=(
            "Durata in secondi; 0 registra fino a Ctrl+C. Default: 30, oppure "
            "120 con --movement-noise-test."
        ),
    )
    parser.add_argument(
        "--sample-rate-hz",
        type=float,
        default=80.0,
        help="Frequenza di acquisizione richiesta (default: 80).",
    )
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
        action="store_true",
        help="Chiama read_state() con force_update=True.",
    )
    parser.add_argument(
        "--reset-on-start",
        action="store_true",
        help="Azzera i sensori prima del primo campione.",
    )
    parser.add_argument(
        "--movement-noise-test",
        action="store_true",
        help=(
            "Muove automaticamente i 12 giunti alternando cicli lenti e veloci "
            "durante la registrazione tattile."
        ),
    )
    parser.add_argument(
        "--movement-scale",
        type=float,
        default=0.70,
        help="Ampiezza normalizzata del movimento automatico, 0 < valore <= 1 (default: 0.70).",
    )
    parser.add_argument(
        "--movement-command-rate-hz",
        type=float,
        default=30.0,
        help="Frequenza dei comandi articolari durante il test (default: 30).",
    )
    parser.add_argument("--output-dir", default="xhand_force_scaling_logs")
    parser.add_argument("--prefix", default="xhand_force_scaling")
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Salva soltanto i CSV, senza creare i PNG finali.",
    )
    return parser


def make_output_stem(args: argparse.Namespace) -> Path:
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    test_suffix = "_movement_noise" if args.movement_noise_test else ""
    return output_dir / f"{args.prefix}{test_suffix}_{timestamp}"


def add_reset_lines(axis, reset_times) -> None:
    for reset_time in reset_times:
        axis.axvline(reset_time, color="black", linestyle="--", alpha=0.55)


def add_movement_phase_lines(axis, recorder: ForceRecorder) -> None:
    if not recorder.args.movement_noise_test or not recorder.times:
        return
    end_time = recorder.times[-1]
    boundary = 30.0
    while boundary < end_time:
        axis.axvline(boundary, color="tab:purple", linestyle=":", alpha=0.6)
        boundary += 30.0


def save_resultant_plot(plt, np, recorder: ForceRecorder, output_path: Path) -> None:
    times = np.asarray(recorder.times, dtype=float)
    figure, axes = plt.subplots(
        len(FINGERS),
        2,
        sharex=True,
        figsize=(15, 17),
        squeeze=False,
    )

    for row_index, finger in enumerate(FINGERS):
        data = np.frombuffer(
            recorder.resultant_history[finger], dtype=np.float32
        ).reshape(len(times), 3)
        component_axis = axes[row_index, 0]
        magnitude_axis = axes[row_index, 1]

        for axis_index, axis_name in enumerate(AXES):
            component_axis.plot(times, data[:, axis_index], label=axis_name.upper())
        component_axis.set_ylabel(f"{finger}\nForza [unità SDK]")
        component_axis.grid(True, alpha=0.3)
        component_axis.legend(loc="upper right", ncol=3)

        force_magnitude = np.linalg.norm(data, axis=1)
        magnitude_axis.plot(times, force_magnitude, color="black", label="|F|")
        magnitude_axis.set_ylabel("Modulo [unità SDK]")
        magnitude_axis.grid(True, alpha=0.3)
        magnitude_axis.legend(loc="upper right")

        add_reset_lines(component_axis, recorder.reset_times)
        add_reset_lines(magnitude_axis, recorder.reset_times)
        add_movement_phase_lines(component_axis, recorder)
        add_movement_phase_lines(magnitude_axis, recorder)

    axes[-1, 0].set_xlabel("Tempo [s]")
    axes[-1, 1].set_xlabel("Tempo [s]")
    axes[0, 0].set_title("Fx, Fy, Fz")
    axes[0, 1].set_title("Modulo della forza")
    title = (
        "XHAND - movement noise: forze risultanti"
        if recorder.args.movement_noise_test
        else "XHAND - forze risultanti di tutte le dita"
    )
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def save_taxel_plot(
    plt,
    np,
    recorder: ForceRecorder,
    finger: str,
    output_path: Path,
) -> None:
    times = np.asarray(recorder.times, dtype=float)
    data = np.frombuffer(
        recorder.taxel_history[finger], dtype=np.float32
    ).reshape(len(times), TAXELS_PER_FINGER, 3)
    taxel_magnitude = np.linalg.norm(data, axis=2)

    figure, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(15, 10))
    panels = (
        ("Fx", data[:, :, 0], "coolwarm", True),
        ("Fy", data[:, :, 1], "coolwarm", True),
        ("Fz", data[:, :, 2], "coolwarm", True),
        ("|F|", taxel_magnitude, "viridis", False),
    )
    end_time = max(float(times[-1]), float(times[0]) + 1.0e-9)

    for axis, (title, values, color_map, symmetric) in zip(axes.flat, panels):
        image_options = {}
        if symmetric:
            color_limit = float(np.max(np.abs(values)))
            if color_limit > 0.0:
                image_options = {"vmin": -color_limit, "vmax": color_limit}

        image = axis.imshow(
            values.T,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(float(times[0]), end_time, -0.5, TAXELS_PER_FINGER - 0.5),
            cmap=color_map,
            **image_options,
        )
        axis.set_title(title)
        axis.set_xlabel("Tempo [s]")
        axis.set_ylabel("Indice taxel")
        add_reset_lines(axis, recorder.reset_times)
        add_movement_phase_lines(axis, recorder)
        figure.colorbar(image, ax=axis, label="Forza [unità SDK]")

    test_name = "movement noise" if recorder.args.movement_noise_test else "singoli taxel"
    figure.suptitle(f"XHAND - {test_name} del dito {finger}")
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def create_final_plots(recorder: ForceRecorder, output_stem: Path) -> list[Path]:
    plt, np, error = load_plot_libraries()
    if plt is None or np is None:
        raise RuntimeError(f"Impossibile caricare Matplotlib/NumPy: {error}")

    output_paths = []
    resultant_path = Path(f"{output_stem}_resultants.png")
    save_resultant_plot(plt, np, recorder, resultant_path)
    output_paths.append(resultant_path)

    for finger in FINGERS:
        taxel_path = Path(f"{output_stem}_taxels_{finger}.png")
        save_taxel_plot(plt, np, recorder, finger, taxel_path)
        output_paths.append(taxel_path)
    return output_paths


def validate_arguments(args: argparse.Namespace) -> None:
    if args.sample_rate_hz <= 0.0:
        raise ValueError("--sample-rate-hz deve essere maggiore di zero.")
    if args.duration_s < 0.0:
        raise ValueError("--duration-s non può essere negativo.")
    if not 0.0 < args.movement_scale <= 1.0:
        raise ValueError("--movement-scale deve essere maggiore di 0 e non superiore a 1.")
    if args.movement_command_rate_hz <= 0.0:
        raise ValueError("--movement-command-rate-hz deve essere maggiore di zero.")


def print_timing_summary(times: array, requested_rate_hz: float) -> None:
    if len(times) < 2:
        return

    intervals = [end - start for start, end in zip(times, times[1:])]
    elapsed = times[-1] - times[0]
    effective_rate = (len(times) - 1) / elapsed
    print("Timing acquisizione:")
    print(f"  frequenza richiesta: {requested_rate_hz:.2f} Hz")
    print(f"  frequenza effettiva: {effective_rate:.2f} Hz")
    print(f"  periodo medio:       {statistics.mean(intervals) * 1000.0:.3f} ms")
    print(f"  periodo mediano:     {statistics.median(intervals) * 1000.0:.3f} ms")
    print(f"  periodo massimo:     {max(intervals) * 1000.0:.3f} ms")


def print_movement_noise_summary(recorder: ForceRecorder) -> None:
    if not recorder.times:
        return
    print("Tattile durante il movimento senza contatto:")
    for finger in FINGERS:
        history = recorder.resultant_history[finger]
        magnitudes = [
            math.sqrt(
                history[offset] ** 2
                + history[offset + 1] ** 2
                + history[offset + 2] ** 2
            )
            for offset in range(0, len(history), 3)
        ]
        ordered = sorted(magnitudes)
        percentile_index = round(0.95 * (len(ordered) - 1))
        print(
            f"  {finger:6s}: media={statistics.mean(magnitudes):.4f}, "
            f"p95={ordered[percentile_index]:.4f}, max={max(magnitudes):.4f}"
        )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.duration_s is None:
        args.duration_s = 120.0 if args.movement_noise_test else 30.0
    try:
        validate_arguments(args)
    except ValueError as exc:
        print(f"Errore: {exc}", file=sys.stderr)
        return 2

    output_stem = make_output_stem(args)
    try:
        recorder = ForceRecorder(args, output_stem)
    except RuntimeError as exc:
        print(f"[ERRORE] {exc}", file=sys.stderr)
        return 1

    keyboard = KeyboardReset()

    def request_stop(_signum, _frame):
        recorder.stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    return_code = 0
    movement_started = False
    try:
        recorder.open()
        if args.reset_on_start or args.movement_noise_test:
            recorder.reset_sensors()

        keyboard_enabled = keyboard.start()
        print(f"Output: {output_stem.parent}")
        print("I dati restano in memoria durante il test e vengono salvati al termine.")
        if args.movement_noise_test:
            print("MOVEMENT NOISE TEST: mantieni la mano libera da qualsiasi contatto.")
            print(
                "La XHAND alternerà movimenti lenti e veloci per "
                f"{args.duration_s:g} secondi."
            )
            print("La rotazione del polso deve essere eseguita separatamente.")
            print("Avvio movimento tra 3 secondi...")
            time.sleep(3.0)
            initial_joint_positions = recorder.hand.read_joint_positions()
        else:
            initial_joint_positions = None
            print("Premi gradualmente il polpastrello e poi rilascia la pressione.")
        if keyboard_enabled:
            print("Shift+X: reset sensori | Ctrl+C: termina")
        else:
            print("stdin non è un terminale: il comando Shift+X è disabilitato.")

        started = time.perf_counter()
        next_sample = started
        next_status = started
        next_movement_command = started
        sample_period = 1.0 / args.sample_rate_hz
        movement_period = 1.0 / args.movement_command_rate_hz

        while not recorder.stop_requested:
            now = time.perf_counter()
            elapsed = now - started
            if args.duration_s > 0.0 and elapsed >= args.duration_s:
                break

            if keyboard.consume_reset_request():
                recorder.reset_sensors()

            if args.movement_noise_test and now >= next_movement_command:
                target = movement_target(elapsed, args.movement_scale)
                blend = min(1.0, elapsed / 2.0)
                command = tuple(
                    initial + blend * (desired - initial)
                    for initial, desired in zip(initial_joint_positions, target)
                )
                recorder.hand.command_joint_positions(command)
                movement_started = True
                next_movement_command += movement_period
                if next_movement_command < now - movement_period:
                    next_movement_command = now + movement_period

            if now < next_sample:
                time.sleep(min(next_sample - now, 0.01))
                continue

            magnitudes = recorder.record_one_sample(elapsed)
            next_sample += sample_period
            if next_sample < now - sample_period:
                next_sample = now + sample_period

            if now >= next_status:
                status = " | ".join(
                    f"{finger}={magnitudes[finger]:.4f}" for finger in FINGERS
                )
                print(f"t={elapsed:7.2f} s | {status}")
                next_status = now + 1.0

    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"[ERRORE] {exc}", file=sys.stderr)
        return_code = 1
    finally:
        keyboard.close()
        if args.movement_noise_test and movement_started:
            try:
                print("Riporto la XHAND in posa aperta...")
                recorder.hand.return_to_open_pose()
            except Exception as exc:
                print(f"[ERRORE] Ritorno alla posa aperta fallito: {exc}", file=sys.stderr)
                return_code = 1
        recorder.close()

    print_timing_summary(recorder.times, args.sample_rate_hz)
    if args.movement_noise_test:
        print_movement_noise_summary(recorder)

    if recorder.times:
        try:
            print("Salvo i CSV...")
            recorder.save_csv_files()
        except Exception as exc:
            print(f"[ERRORE] Salvataggio CSV fallito: {exc}", file=sys.stderr)
            return_code = 1

    plot_paths = []
    if not args.no_plots and recorder.times:
        try:
            print("Creo i grafici finali...")
            plot_paths = create_final_plots(recorder, output_stem)
        except Exception as exc:
            print(f"[ERRORE] Creazione grafici fallita: {exc}", file=sys.stderr)
            return_code = 1

    print(f"CSV risultanti: {recorder.resultant_csv_path}")
    for finger in FINGERS:
        print(f"CSV taxel {finger}: {recorder.taxel_csv_path(finger)}")
    for plot_path in plot_paths:
        print(f"PNG salvato: {plot_path}")
    print(f"Campioni acquisiti: {len(recorder.times)}")
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
