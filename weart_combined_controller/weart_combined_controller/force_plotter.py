#!/usr/bin/env python3
"""Plot XHAND resultant forces and WEART commands without opening hardware."""

import math
import time
from collections import deque

import matplotlib.pyplot as plt
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float64, Float64MultiArray


FINGERS = ("thumb", "index")
LABELS = {"thumb": "Pollice", "index": "Indice"}


class ForcePlotter(Node):
    def __init__(self):
        super().__init__("weart_force_plotter")
        self.declare_parameter("window_s", 10.0)
        self.declare_parameter("refresh_hz", 20.0)
        self.declare_parameter("force_topic", "/xhand/tactile_forces")
        self.declare_parameter("thumb_command_topic", "/weart/thumb/force_command")
        self.declare_parameter("index_command_topic", "/weart/index/force_command")
        self.declare_parameter("thumb_impact_topic", "/weart/thumb/impact")
        self.declare_parameter("index_impact_topic", "/weart/index/impact")
        self.window_s = float(self.get_parameter("window_s").value)
        refresh_hz = float(self.get_parameter("refresh_hz").value)
        if not math.isfinite(self.window_s) or self.window_s <= 0.0:
            raise ValueError("window_s must be finite and positive")
        if not math.isfinite(refresh_hz) or refresh_hz <= 0.0:
            raise ValueError("refresh_hz must be finite and positive")

        self._started_at = time.monotonic()
        self.forces = {finger: deque(maxlen=10000) for finger in FINGERS}
        self.commands = {finger: deque(maxlen=10000) for finger in FINGERS}
        self.impacts = {finger: deque(maxlen=10000) for finger in FINGERS}
        force_topic = str(self.get_parameter("force_topic").value)
        self.create_subscription(
            Float64MultiArray, force_topic, self._on_forces, qos_profile_sensor_data
        )
        for finger in FINGERS:
            self.create_subscription(
                Float64,
                str(self.get_parameter(f"{finger}_command_topic").value),
                lambda message, name=finger: self._on_command(name, message),
                qos_profile_sensor_data,
            )
            self.create_subscription(
                Float64,
                str(self.get_parameter(f"{finger}_impact_topic").value),
                lambda message, name=finger: self._on_impact(name, message),
                qos_profile_sensor_data,
            )

        self.figure, self.axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
        self.figure.canvas.manager.set_window_title("WEART - Forze e aptica")
        self.figure.suptitle("Forze XHand e comando aptico WEART")
        self.lines = {}
        self.status = {}
        self.impact_markers = {}
        for row, finger in enumerate(FINGERS):
            force_axis, command_axis = self.axes[row]
            force_axis.set_title(f"{LABELS[finger]}: componenti e modulo r")
            force_axis.set_ylabel("Forza [unità SDK]")
            force_axis.set_ylim(-1.0, 1.0)
            force_axis.set_autoscaley_on(True)
            force_lines = [
                force_axis.plot([], [], label=name, color=color, linewidth=1.5)[0]
                for name, color in zip(("fx", "fy", "fz"), ("tab:red", "tab:green", "tab:blue"))
            ]
            force_lines.append(
                force_axis.plot(
                    [], [], label="r", color="black", linestyle="--", linewidth=1.8
                )[0]
            )
            self.impact_markers[finger] = force_axis.plot(
                [], [], label="click", color="tab:orange", marker="v",
                linestyle="None", transform=force_axis.get_xaxis_transform(),
            )[0]
            force_axis.legend(loc="upper right")
            command_axis.set_title(f"{LABELS[finger]}: comando aptico")
            command_axis.set_ylabel("Intensità WEART [0, 1]")
            command_axis.set_ylim(-0.03, 1.03)
            command_line = command_axis.plot(
                [], [], color="tab:purple", linewidth=1.8, drawstyle="steps-post"
            )[0]
            self.lines[finger] = (force_lines, command_line)
            for kind, axis in (("forces", force_axis), ("commands", command_axis)):
                axis.grid(alpha=0.25)
                axis.set_xlim(0.0, self.window_s)
                self.status[finger, kind] = axis.text(
                    0.02, 0.97, "In attesa di dati...", transform=axis.transAxes,
                    va="top", fontsize=9,
                )
        for axis in self.axes[-1]:
            axis.set_xlabel("Tempo dall'avvio del plot [s]")
        self.figure.tight_layout(rect=(0, 0, 1, 0.95))
        self._plot_executor = SingleThreadedExecutor(context=self.context)
        self._plot_executor.add_node(self)
        self.timer = self.figure.canvas.new_timer(interval=max(1, round(1000 / refresh_hz)))
        self.timer.add_callback(self._tick)
        self.get_logger().info(
            f"Plot in tempo reale: {force_topic} e /weart/{{thumb,index}}/force_command. "
            "In attesa del retargeter XHand e del controller WEART."
        )

    def _on_forces(self, message):
        if len(message.data) < 6:
            self.get_logger().warning(
                "Expected at least 6 resultant force values (thumb xyz, index xyz).",
                throttle_duration_sec=1.0,
            )
            return
        values = tuple(float(value) for value in message.data[:6])
        if not all(math.isfinite(value) for value in values):
            return
        now = time.monotonic() - self._started_at
        for index, finger in enumerate(FINGERS):
            self.forces[finger].append((now, values[3 * index:3 * index + 3]))

    def _on_command(self, finger, message):
        value = float(message.data)
        if math.isfinite(value):
            self.commands[finger].append((time.monotonic() - self._started_at, value))

    def _on_impact(self, finger, message):
        if math.isfinite(message.data) and message.data > 0.0:
            self.impacts[finger].append(time.monotonic() - self._started_at)

    def redraw(self):
        now = time.monotonic() - self._started_at
        left, right = max(0.0, now - self.window_s), max(self.window_s, now)
        for row, finger in enumerate(FINGERS):
            for kind, history in (("forces", self.forces[finger]), ("commands", self.commands[finger])):
                # Retain one point before the window for continuous curves.
                while len(history) > 1 and history[1][0] < left:
                    history.popleft()
                status = self.status[finger, kind]
                if history:
                    age = now - history[-1][0]
                    status.set_text("" if age <= 0.5 else f"Ultimo dato: {age:.1f} s fa")
                else:
                    status.set_text("In attesa di dati...")
            force_history = self.forces[finger]
            force_times = [sample[0] for sample in force_history]
            force_lines, command_line = self.lines[finger]
            for component, line in enumerate(force_lines[:3]):
                line.set_data(force_times, [sample[1][component] for sample in force_history])
            force_lines[3].set_data(
                force_times, [math.hypot(*sample[1]) for sample in force_history]
            )
            impacts = self.impacts[finger]
            while impacts and impacts[0] < left:
                impacts.popleft()
            self.impact_markers[finger].set_data(list(impacts), [0.95] * len(impacts))
            command_history = self.commands[finger]
            command_line.set_data(
                [sample[0] for sample in command_history],
                [sample[1] for sample in command_history],
            )
            force_axis = self.axes[row, 0]
            if force_history:
                force_axis.relim()
                force_axis.autoscale_view(scalex=False)
            self.axes[row, 0].set_xlim(left, right)
        self.figure.canvas.draw_idle()

    def _tick(self):
        if not rclpy.ok(context=self.context):
            plt.close(self.figure)
            return False
        # Service ROS callbacks on the GUI thread; never block the plot.
        for _ in range(16):
            self._plot_executor.spin_once(timeout_sec=0.0)
        self.redraw()

    def close(self):
        self.timer.stop()
        self._plot_executor.shutdown()
        plt.close(self.figure)
        self.destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ForcePlotter()
        node.timer.start()
        plt.show()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
