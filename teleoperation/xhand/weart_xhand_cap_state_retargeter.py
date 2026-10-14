#!/usr/bin/env python3
"""Three-state, WEART-driven cap retargeting shared by twist and untwist.

The two executable wrappers supply the direction and the XHand end poses.
Only thumb and index adduction perform the twist; the other fingers retain
the direct mapping. The fingertip gap is estimated from the XHand URDF.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from std_msgs.msg import Float64, String

from weart_xhand_cap_direct_twist_retargeter import TipDistanceModel
from weart_xhand_direct_retargeter import LOWER, UPPER, WeartXHandDirectRetargetingNode


FLEXION_JOINTS = np.array([1, 2, 4, 5])


@dataclass(frozen=True)
class CapStateConfig:
    """XHand adduction limits in radians; diameter in mm; WEART values 0..1."""

    direction: str
    thumb_add_min: float
    thumb_add_max: float
    index_add_min: float
    index_add_max: float
    weart_thumb_add_end: float
    cap_diameter_mm: float = 90.0
    ready_closure_threshold: float = 0.10
    open_closure_threshold: float = 0.05
    opening_delta_threshold: float = 0.03
    adduction_deadband: float = 0.02

    def __post_init__(self) -> None:
        if self.direction not in ("twist", "untwist"):
            raise ValueError("direction deve essere 'twist' o 'untwist'")
        numeric = [value for name, value in vars(self).items() if name != "direction"]
        if not np.isfinite(numeric).all():
            raise ValueError("Tutti i parametri cap state devono essere finiti")
        if self.cap_diameter_mm <= 0:
            raise ValueError("cap_diameter_mm deve essere positivo")
        if not LOWER[0] <= self.thumb_add_min < self.thumb_add_max <= UPPER[0]:
            raise ValueError("Estremi thumb_add fuori dai limiti XHand o non ordinati")
        if not LOWER[3] <= self.index_add_min < self.index_add_max <= UPPER[3]:
            raise ValueError("Estremi index_add fuori dai limiti XHand o non ordinati")
        for name in ("weart_thumb_add_end", "ready_closure_threshold", "open_closure_threshold"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} deve essere in [0, 1]")
        for name in ("opening_delta_threshold", "adduction_deadband"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} deve essere in (0, 1]")
        if self.ready_closure_threshold < self.open_closure_threshold:
            raise ValueError("ready_closure_threshold deve essere >= open_closure_threshold")

    @property
    def start_add(self) -> tuple[float, float]:
        if self.direction == "twist":
            return self.thumb_add_max, self.index_add_max
        return self.thumb_add_min, self.index_add_min

    @property
    def end_add(self) -> tuple[float, float]:
        if self.direction == "twist":
            return self.thumb_add_min, self.index_add_min
        return self.thumb_add_max, self.index_add_max


class CapStateMachine:
    """A ready, B closure/twist, C end twist/opening."""

    def __init__(self, config: CapStateConfig):
        self.config = config
        self.phase = "A_READY"
        self.frozen_flexion = np.zeros(4)
        self.grip_closures = (0.0, 0.0)
        self.end_closures = (0.0, 0.0)
        self.minimum_closures = (0.0, 0.0)
        self.add_at_grip = 0.0
        self.best_add = 0.0
        self.opening_started = False
        self.progress = 0.0

    def _released(self, thumb_c: float, index_c: float) -> bool:
        threshold = self.config.open_closure_threshold
        return thumb_c <= threshold and index_c <= threshold

    def _progress(self, thumb_add: float) -> float:
        cfg = self.config
        direction = 1.0 if cfg.direction == "twist" else -1.0
        if direction * (thumb_add - self.best_add) > 0:
            self.best_add = thumb_add
        moved = direction * (self.best_add - self.add_at_grip)
        needed = max(
            direction * (cfg.weart_thumb_add_end - self.add_at_grip),
            cfg.adduction_deadband,
        )
        # Opposite WEART motion cannot rewind the commanded stroke. A small
        # deadband suppresses sensor noise before movement begins.
        if moved >= needed:
            return 1.0
        return float(np.clip(
            (moved - cfg.adduction_deadband)
            / max(needed - cfg.adduction_deadband, 1e-9),
            0.0, 1.0,
        ))

    def target(
        self,
        direct_target: np.ndarray,
        tip_distance_mm: float,
        thumb_closure: float,
        index_closure: float,
        thumb_adduction: float,
    ) -> np.ndarray:
        q = np.asarray(direct_target, dtype=float).copy()
        if q.shape != (12,) or not np.isfinite(q).all():
            raise ValueError("direct_target deve contenere 12 valori finiti")
        if not np.isfinite([tip_distance_mm, thumb_closure, index_closure, thumb_adduction]).all():
            raise ValueError("Distanza e campioni WEART devono essere finiti")
        cfg = self.config
        thumb_closure = float(np.clip(thumb_closure, 0, 1))
        index_closure = float(np.clip(index_closure, 0, 1))
        thumb_adduction = float(np.clip(thumb_adduction, 0, 1))
        released = self._released(thumb_closure, index_closure)

        if self.phase == "A_READY":
            closing = (
                thumb_closure > cfg.ready_closure_threshold
                and index_closure > cfg.ready_closure_threshold
            )
            if closing:
                q[0], q[3] = cfg.start_add
                if not released and tip_distance_mm <= cfg.cap_diameter_mm:
                    self.phase = "B_CLOSURE_TWIST"
                    self.frozen_flexion = q[FLEXION_JOINTS].copy()
                    self.grip_closures = (thumb_closure, index_closure)
                    self.add_at_grip = thumb_adduction
                    self.best_add = thumb_adduction
                    self.progress = 0.0
            return np.clip(q, LOWER, UPPER)

        if self.phase == "B_CLOSURE_TWIST":
            if released:
                self.phase = "A_READY"
                self.progress = 0.0
                return np.clip(q, LOWER, UPPER)
            q[FLEXION_JOINTS] = self.frozen_flexion
            self.progress = self._progress(thumb_adduction)
            start = np.array(cfg.start_add)
            end = np.array(cfg.end_add)
            q[[0, 3]] = start + self.progress * (end - start)
            direction = 1.0 if cfg.direction == "twist" else -1.0
            crossed_end = direction * (self.best_add - cfg.weart_thumb_add_end) >= 0
            if self.progress >= 1.0 and crossed_end:
                self.phase = "C_END_TWIST"
                self.end_closures = (thumb_closure, index_closure)
                self.minimum_closures = self.end_closures
                self.opening_started = False
            return np.clip(q, LOWER, UPPER)

        # C: retain the completed twist while each finger opens according to
        # its own WEART closure. Neither finger can reclose before both release.
        q[0], q[3] = cfg.end_add
        q[FLEXION_JOINTS] = self.frozen_flexion
        current = (thumb_closure, index_closure)
        self.minimum_closures = tuple(
            min(previous, observed)
            for previous, observed in zip(self.minimum_closures, current)
        )
        if any(
            saved - observed >= cfg.opening_delta_threshold
            for saved, observed in zip(self.end_closures, self.minimum_closures)
        ):
            self.opening_started = True
        if self.opening_started:
            for joints, frozen, saved, observed in (
                ((1, 2), self.frozen_flexion[:2], self.end_closures[0], self.minimum_closures[0]),
                ((4, 5), self.frozen_flexion[2:], self.end_closures[1], self.minimum_closures[1]),
            ):
                fraction = min(1.0, observed / max(saved, 1e-9))
                q[list(joints)] = frozen * fraction
        if released:
            self.phase = "A_READY"
            self.progress = 0.0
            return np.clip(direct_target, LOWER, UPPER)
        return np.clip(q, LOWER, UPPER)


class WeartXHandCapStateNode(WeartXHandDirectRetargetingNode):
    def __init__(self, *, direction: str, defaults: CapStateConfig):
        super().__init__(
            default_enable_hardware=True,
            node_name=f"weart_xhand_cap_state_{direction}_retargeter",
        )
        default_urdf = (
            Path.home() / "lerobot/src/lerobot/robots/custom_manipulator/"
            "grippers/urdfs/xhand_right/urdf/xhand_right.urdf"
        )
        self.declare_parameter("urdf_path", str(default_urdf))
        for name, value in vars(defaults).items():
            if name != "direction":
                self.declare_parameter(name, value)
        values = {
            name: float(self.get_parameter(name).value)
            for name in vars(defaults) if name != "direction"
        }
        self.config = CapStateConfig(direction=direction, **values)
        self.distance_model = TipDistanceModel(str(self.get_parameter("urdf_path").value))
        self.machine = CapStateMachine(self.config)
        self.phase_pub = self.create_publisher(
            String, f"/xhand/cap_state_{direction}_phase", 10
        )
        self.distance_pub = self.create_publisher(Float64, "/xhand/cap_tip_distance_mm", 10)
        self.last_phase = self.machine.phase
        self.get_logger().info(
            f"Cap state {direction}: gap <= {self.config.cap_diameter_mm:.1f} mm; "
            f"WEART thumb adduction end {self.config.weart_thumb_add_end:.2f}; "
            f"XHand add start {self.config.start_add}, end {self.config.end_add}."
        )

    def target_from_samples(self) -> np.ndarray:
        direct = super().target_from_samples()
        approach = direct.copy()
        approach[0], approach[3] = self.config.start_add
        distance_mm = self.distance_model.distance_mm(approach)
        target = self.machine.target(
            direct, distance_mm,
            self.samples["thumb"].closure,
            self.samples["index"].closure,
            self.samples["thumb"].adduction,
        )
        distance = Float64()
        distance.data = distance_mm
        self.distance_pub.publish(distance)
        phase = String()
        phase.data = self.machine.phase
        self.phase_pub.publish(phase)
        if self.machine.phase != self.last_phase:
            self.get_logger().info(
                f"Cap state {self.config.direction}: {self.machine.phase}; "
                f"gap {distance_mm:.1f} mm; stroke {self.machine.progress:.2f}"
            )
            self.last_phase = self.machine.phase
        return target
