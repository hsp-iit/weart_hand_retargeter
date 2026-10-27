"""Versioned haptic events and four-timestamp clock exchange over std_msgs/String.

The SDK offers no actuator acknowledgement. ``sdk_returned`` means that the
call returned without exception and the client still reported connected.
Monotonic nanoseconds are local to the source PC; consumers must synchronize
them using /weart/haptic_clock/{request,reply}, never subtract wall clocks.
"""

import json
from collections import deque
from pathlib import Path
import secrets
import threading
import time


EVENT_TOPIC = "/weart/haptic_command"
CLOCK_TOPIC = "/weart/haptic_clock"


def instrument_haptic(haptic, finger, client, record):
    """Capture every force send, including sends inside Add/Update/RemoveEffect."""
    original = haptic.SendMessage

    def send(message):
        operation = message.getID()
        if operation not in ("force", "stopForce"):
            return original(message)
        # Each object belongs to exactly one hand/finger. Use the SDK's public
        # accessors, after setting the addressing just as SendMessage does.
        message.setHandSide(haptic.handSideFlag)
        message.setActuationPoint(haptic.actuationPointFlag)
        force = float(message.getValues()[0]) if operation == "force" else 0.0
        started = time.monotonic_ns()
        status, error = "disconnected", ""
        try:
            connected = client.IsConnected()
            result = original(message)
            if connected and client.IsConnected():
                status = "sdk_returned"
            return result
        except Exception as exc:
            status, error = "error", str(exc)
            raise
        finally:
            record(finger, force, operation, status, started, time.monotonic_ns(), error)

    haptic.SendMessage = send


class HapticTelemetry:
    def __init__(self, node, log_dir, settings, connected):
        from std_msgs.msg import String

        self.node, self.message_type, self.connected = node, String, connected
        self.session = secrets.randbits(63)
        self.sequence = 0
        self.state = {}
        self.events = deque(maxlen=8192)
        self.lock = threading.RLock()
        self.log_ok = True
        self.closed = False
        path = Path(log_dir).expanduser() / f"{self.session}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.log = path.open("x", buffering=1)
        self.path = str(path)
        self.settings = settings
        self._write({"kind": "metadata", "version": 1, "session": self.session,
                     "wall_time_ns": time.time_ns(), "mono_ns": time.monotonic_ns(),
                     "settings": settings, "status_semantics": "SDK return, not actuator acknowledgement"})
        self.publisher = node.create_publisher(String, EVENT_TOPIC, 1000)
        self.clock_publisher = node.create_publisher(String, CLOCK_TOPIC + "/reply", 50)
        self.subscription = node.create_subscription(String, CLOCK_TOPIC + "/request", self._clock, 50)
        node.get_logger().info(f"Haptic command log: {path}")

    def _write(self, event):
        try:
            self.log.write(json.dumps(event, allow_nan=False) + "\n")
        except (OSError, ValueError) as exc:
            self.log_ok = False
            self.node.get_logger().error(f"Haptic log failed: {exc}")

    def record(self, finger, force, operation, status, started_ns, finished_ns, error=""):
        with self.lock:
            self.sequence += 1
            event = {"version": 1, "kind": "command", "session": self.session,
                     "sequence": self.sequence, "finger": finger, "force": force,
                     "operation": operation, "status": status, "error": error,
                     "started_ns": started_ns, "finished_ns": finished_ns,
                     "wall_time_ns": time.time_ns()}
            self.state[finger] = event
            self.events.append(event)
            self._write(event)
            try:
                self.publisher.publish(self.message_type(data=json.dumps(event, allow_nan=False)))
            except Exception as exc:
                # ROS may already be shut down by Ctrl+C; the local log still
                # contains the final stop, and must not interfere with it.
                self.node.get_logger().error(f"Haptic telemetry publish failed: {exc}")

    def _clock(self, message):
        received_ns = time.monotonic_ns()
        try:
            request = json.loads(message.data)
            if request.get("version") != 1:
                return
            with self.lock:
                after = int(request.get("after_sequence", -1))
                if request.get("source_session") != self.session:
                    after = -1
                reply = {"version": 1, "kind": "clock", "session": self.session,
                         "recorder": int(request["recorder"]), "t0": int(request["t0"]),
                         "t1": received_ns, "sequence": self.sequence,
                         "state": dict(self.state), "connected": bool(self.connected()),
                         "events": [e for e in self.events if e["sequence"] > after],
                         "oldest_sequence": self.events[0]["sequence"] if self.events else 0,
                         "source_log_ok": self.log_ok, "source_log": self.path,
                         "settings": self.settings}
                reply["t2"] = time.monotonic_ns()
                self.clock_publisher.publish(self.message_type(data=json.dumps(reply, allow_nan=False)))
        except (ValueError, KeyError, TypeError) as exc:
            self.node.get_logger().warning(f"Invalid haptic clock request: {exc}")

    def close(self):
        with self.lock:
            if not self.closed:
                self._write({"kind": "closed", "session": self.session,
                             "sequence": self.sequence, "mono_ns": time.monotonic_ns()})
                self.log.close()
                self.closed = True
