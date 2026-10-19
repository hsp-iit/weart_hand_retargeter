#!/usr/bin/env python3
"""Raw IMU samples from the WEART glove, or from a recorded CSV, as a stream.

Shared by record_weart_imu.py, live_palm_tracker.py, live_arm_tracker.py and
analyze_recording.py.
The weartsdk import is deferred so offline tools work without the SDK.
"""

from __future__ import annotations

import codecs
import csv
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


POINT_NAMES = ("palm", "thumb", "index", "middle")
FIRST_SAMPLE_TIMEOUT_S = 10.0
CSV_HEADER = ["host_time_s", "sdk_timestamp", "point", "phase",
              "acc_x_g", "acc_y_g", "acc_z_g", "gyro_x_dps", "gyro_y_dps", "gyro_z_dps"]
AXES = {"x": 0, "y": 1, "z": 2}


@dataclass
class RawSample:
    host_time: float      # time.perf_counter() at reception
    sdk_timestamp: int    # WEART clock, unit inferred later
    point: str
    acc_g: tuple          # accelerometer [g]
    gyro_dps: tuple       # gyroscope [deg/s]


# --------------------------------------------------------------------------
# Units and conventions
# --------------------------------------------------------------------------

def infer_tick_s(host_span_s: float, sdk_span: float) -> float | None:
    """Seconds per SDK tick, if the SDK clock matches the host clock at all."""
    if host_span_s <= 0 or sdk_span <= 0:
        return None
    ratio = sdk_span / host_span_s
    unit = min((1.0, 1e-3, 1e-6, 1e-9), key=lambda u: abs(np.log10(ratio * u)))
    return unit if abs(np.log10(ratio * unit)) < 0.05 else None


class SampleClock:
    """Rebuilds sample times for the WEART raw stream.

    The middleware delivers raw samples in packets of ~3 every ~32 ms (~94 Hz)
    but stamps them base, base+20, base+40 ms, so SDK timestamps overlap the
    next packet and go backwards. The samples do arrive in order, so time is
    rebuilt as a uniform grid at the average rate measured with the host
    clock; a pause longer than GAP_S (lost packets) is kept as a real gap.
    """

    GAP_S = 0.15
    MIN_DT_S, MAX_DT_S = 0.002, 0.05

    def __init__(self):
        self.h0 = None
        self.h_prev = None
        self.n = 0
        self.t = 0.0
        self.dt = 0.0

    def update(self, host_time: float) -> float:
        if self.h0 is None:
            self.h0 = self.h_prev = host_time
            return self.t
        gap = host_time - self.h_prev
        self.h_prev = host_time
        self.n += 1
        if self.n >= 6:  # two packets: the average period is meaningful
            self.dt = float(np.clip((host_time - self.h0) / self.n, self.MIN_DT_S, self.MAX_DT_S))
        else:
            self.dt = 0.01
        self.t += gap if gap > self.GAP_S else self.dt
        return self.t

    @property
    def rate_hz(self) -> float:
        return 1.0 / self.dt if self.dt > 0 else 0.0


def uniform_times(host_times: np.ndarray) -> np.ndarray:
    clock = SampleClock()
    return np.array([clock.update(h) for h in host_times])


def axes_matrix(spec: str) -> np.ndarray:
    """'x,y,z' / '-y,x,z': body axis i = signed raw axis named in entry i."""
    M = np.zeros((3, 3))
    tokens = [s.strip() for s in spec.split(",")]
    if len(tokens) != 3:
        raise ValueError(f"axis spec needs 3 entries: {spec!r}")
    for row, tok in enumerate(tokens):
        sign = -1.0 if tok.startswith("-") else 1.0
        M[row, AXES[tok.lstrip("+-")]] = sign
    if sorted(np.abs(M).argmax(axis=1)) != [0, 1, 2]:
        raise ValueError(f"axis spec must use x, y and z once: {spec!r}")
    return M


def axes_spec(M: np.ndarray) -> str:
    names = "xyz"
    return ",".join(("-" if M[r].sum() < 0 else "") + names[int(np.abs(M[r]).argmax())] for r in range(3))


def write_csv(path: Path, rows: list, t0: float) -> None:
    """rows: (RawSample, phase) pairs; host time is written relative to t0."""
    with Path(path).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for s, phase in rows:
            w.writerow([f"{s.host_time - t0:.6f}", s.sdk_timestamp, s.point, phase,
                        *(f"{x:.6f}" for x in s.acc_g), *(f"{x:.6f}" for x in s.gyro_dps)])


# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------

class WeartImuStream:
    """Connects to the WEART middleware and calls on_sample(RawSample) per raw sample.

    `points` reads sensors of one glove (`hand`), labelled by point name.
    `sources` instead reads any mix of gloves through the same connection:
    a list of (label, hand, point), e.g. [("forearm", "right", "palm"),
    ("upper_arm", "left", "palm")]; RawSample.point carries the label.

    Only one WEART client may be connected: stop weart_combined_controller
    and weart_all_fingers_publisher first.
    """

    def __init__(self, points, on_sample, hand: str = "right", calibrate: bool = False, sources=None):
        if sources is None:
            sources = [(p, hand, p) for p in points]
        unknown = [p for _, _, p in sources if p not in POINT_NAMES]
        if unknown:
            raise ValueError(f"unknown point(s) {unknown}, choose from {POINT_NAMES}")
        bad_hands = [h for _, h, _ in sources if h not in ("right", "left")]
        if bad_hands:
            raise ValueError(f"hand must be 'right' or 'left', got {bad_hands}")
        self.sources = list(sources)
        self.points = [label for label, _, _ in self.sources]
        self.on_sample = on_sample
        self.calibrate = calibrate
        self.counts = {p: 0 for p in self.points}
        self.client = None
        self.raw_started = False
        self.bad_messages = 0
        self.receiving = False

    def start(self) -> None:
        from weartsdk import (MiddlewareStatusListener, WeArtClient, WeArtCommon,
                              WeArtTrackingCalibration, WeArtTrackingRawData)

        ap = {
            "palm": WeArtCommon.ActuationPoint.Palm,
            "thumb": WeArtCommon.ActuationPoint.Thumb,
            "index": WeArtCommon.ActuationPoint.Index,
            "middle": WeArtCommon.ActuationPoint.Middle,
        }
        sides = {"right": WeArtCommon.HandSide.Right, "left": WeArtCommon.HandSide.Left}
        self.client = WeArtClient(WeArtCommon.DEFAULT_IP_ADDRESS, WeArtCommon.DEFAULT_TCP_PORT,
                                  log_level=logging.INFO)
        # Run() starts its receive thread on self._OnReceive: use the buffered one.
        self.client._OnReceive = self._receive_loop
        calibration = WeArtTrackingCalibration()
        self.client.AddMessageListener(MiddlewareStatusListener())
        self.client.AddMessageListener(calibration)
        for label, hand, point in self.sources:
            raw = WeArtTrackingRawData(sides[hand], ap[point])
            raw.AddSampleCallback(self._callback_for(label))
            self.client.AddMessageListener(raw)

        print("Connecting to the WEART middleware...")
        self.client.Run()
        if not self.client.IsConnected():
            raise RuntimeError("TCP connection to the WEART middleware failed.")
        self.client.Start()
        time.sleep(2.0)

        if self.calibrate:
            input("Wear the glove, hold the calibration pose and press Enter...")
            self.client.StartCalibration()
            deadline = time.time() + 20.0
            while not calibration.getResult():
                if time.time() > deadline:
                    raise RuntimeError("WEART calibration timed out after 20 s.")
                time.sleep(0.2)
            self.client.StopCalibration()
            print("Calibration done.")

        self.client.StartRawData()
        self.raw_started = True
        deadline = time.time() + FIRST_SAMPLE_TIMEOUT_S
        while any(self.counts[p] == 0 for p in self.points):
            if time.time() > deadline:
                missing = [f"{label} ({hand} glove, {point})" for label, hand, point in self.sources
                           if self.counts[label] == 0]
                raise RuntimeError(
                    f"no raw samples for {missing} within {FIRST_SAMPLE_TIMEOUT_S:g} s. "
                    "Check that every listed glove is switched on and connected in the middleware. "
                    "If 'palm' is missing, this device/middleware does not stream a palm IMU: "
                    "retry with --point index (the thimble IMU is the same kind of sensor), "
                    "or try --calibrate."
                )
            time.sleep(0.01)

    def _receive_loop(self) -> None:
        """Replacement for WeArtClient._OnReceive.

        The SDK parses every 4096-byte recv() chunk on its own, so a message
        cut at a chunk boundary is lost or, if it is a short CSV fragment,
        raises inside the receive thread and stops all data. Here partial
        messages are kept until the rest arrives and an unparsable message is
        counted and skipped.
        """
        client = self.client
        sock = client._WeArtClient__s
        forward = client._WeArtClient__ForwardingMessages
        serializer = client._messageSerializer
        separator = client.messagesSeparator
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        buffer = ""
        self.receiving = True
        try:
            while True:
                try:
                    data = sock.recv(4096)
                except OSError:
                    break
                if not data:
                    break
                buffer += decoder.decode(data)
                parts = buffer.split(separator)
                buffer = parts.pop()
                messages = []
                for part in parts:
                    if not part:
                        continue
                    try:
                        messages.append(serializer.Deserialize(part))
                    except Exception:
                        self.bad_messages += 1
                try:
                    forward(messages)
                except Exception as exc:  # a listener failed: report, keep receiving
                    self.bad_messages += 1
                    logging.getLogger(__name__).warning("listener error: %s", exc)
        finally:
            self.receiving = False

    def _callback_for(self, name: str):
        def on_sample(sample):
            acc = sample.data.accelerometer
            gyro = sample.data.gyroscope
            self.counts[name] += 1
            self.on_sample(RawSample(
                time.perf_counter(), int(sample.timestamp), name,
                (float(acc.x), float(acc.y), float(acc.z)),
                (float(gyro.x), float(gyro.y), float(gyro.z)),
            ))
        return on_sample

    def stop(self) -> None:
        if self.client is None:
            return
        if self.raw_started:
            try:
                self.client.StopRawData()
            except Exception:
                pass
        for fn in (self.client.Stop, self.client.Close):
            try:
                fn()
            except Exception:
                pass
        self.client = None


class CsvReplayStream:
    """Replays a recorded CSV in (scaled) real time through on_sample.

    `point`: one sensor label, a list of labels (interleaved as recorded), or
    None for the first label in the file.
    """

    def __init__(self, path: Path, point, on_sample, speed: float = 1.0):
        with Path(path).open() as f:
            rows = list(csv.DictReader(f))
        available = sorted({r["point"] for r in rows})
        points = [rows[0]["point"]] if point is None else ([point] if isinstance(point, str) else list(point))
        missing = [p for p in points if p not in available]
        if missing:
            raise ValueError(f"no rows for {missing} in {path}, available: {available}")
        self.rows = [r for r in rows if r["point"] in points]
        self.points = points
        self.on_sample = on_sample
        self.speed = speed
        self.finished = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        t_wall0 = time.perf_counter()
        t_rec0 = float(self.rows[0]["host_time_s"])
        for r in self.rows:
            if self._stop.is_set():
                return
            due = (float(r["host_time_s"]) - t_rec0) / self.speed
            delay = due - (time.perf_counter() - t_wall0)
            if delay > 0:
                time.sleep(delay)
            # Recording time, not wall time, so --speed does not distort the dynamics.
            self.on_sample(RawSample(
                float(r["host_time_s"]), int(float(r["sdk_timestamp"])), r["point"],
                tuple(float(r[f"acc_{a}_g"]) for a in "xyz"),
                tuple(float(r[f"gyro_{a}_dps"]) for a in "xyz"),
            ))
        self.finished = True

    def stop(self) -> None:
        self._stop.set()
