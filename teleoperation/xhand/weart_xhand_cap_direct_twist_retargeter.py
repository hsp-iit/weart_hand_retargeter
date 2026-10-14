#!/usr/bin/env python3
"""WEART -> XHand: presa diretta e colpi automatici di torsione di un tappo.

Finche' i polpastrelli sono piu' lontani del diametro del tappo, le quattro
flessioni di pollice e indice seguono le closure WEART del retargeter diretto.
Le adduzioni sono invece tenute nella posa di ingresso: pollice interno
(100 gradi) e indice esterno (+10 gradi). Quando la distanza stimata raggiunge
il diametro del tappo, la flessione viene congelata. Dopo che le closure sono
stabili, un cambiamento dell'adduzione WEART del pollice avvia ogni colpo:

  stringi -> pollice 0 / indice -10 -> apri poco -> torna a 100 / +10
  -> richiudi.

Il contatto e' calcolato dalla cinematica dell'URDF, usando i centri e i raggi
dei polpastrelli impiegati per generare la tabella del tappo. Avviare un solo
retargeter XHand alla volta.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pinocchio as pin
import rclpy
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import Float64, String

from weart_xhand_direct_retargeter import LOWER, UPPER, WeartXHandDirectRetargetingNode


# Stessi punti/sfere impiegati in generate_xhand_cap_twist_table.py.
INDEX_CENTER, INDEX_RADIUS_M = np.array([0.0015, 0.0, 0.034]), 0.0075
THUMB_CENTER, THUMB_RADIUS_M = np.array([0.0, 0.040, 0.0005]), 0.0075
JOINT_NAMES = (
    "right_hand_thumb_bend_joint", "right_hand_thumb_rota_joint1",
    "right_hand_thumb_rota_joint2", "right_hand_index_bend_joint",
    "right_hand_index_joint1", "right_hand_index_joint2",
    "right_hand_mid_joint1", "right_hand_mid_joint2",
    "right_hand_ring_joint1", "right_hand_ring_joint2",
    "right_hand_pinky_joint1", "right_hand_pinky_joint2",
)


@dataclass(frozen=True)
class DirectCapTwistConfig:
    """Dimensioni in mm, angoli in radianti, tempi in secondi."""

    cap_diameter_mm: float = 90.0
    # 100 gradi e +10 gradi: posa con cui si cerca il tappo.
    thumb_inner_rad: float = float(np.deg2rad(100.0))
    # I limiti URDF sono +/-0.174 rad (circa 10 gradi): usare il limite
    # esatto, non np.deg2rad(10), che lo supera di poco.
    index_outer_rad: float = float(UPPER[3])
    # Estremi del colpo di torsione: pollice verso 0, indice verso -10 gradi.
    thumb_twist_rad: float = 0.0
    index_twist_rad: float = float(LOWER[3])
    stroke_time_s: float = 0.80
    open_time_s: float = 0.20
    rewind_time_s: float = 1.00
    close_time_s: float = 0.25
    # Riduzione di q[1], q[2], q[4], q[5] nella fase di riposizionamento.
    release_open_rad: float = 0.40
    # Una vera apertura dell'operatore annulla la presa e torna al diretto.
    release_thumb_closure: float = 0.10
    release_index_closure: float = 0.10
    # Il verso del gesto non conta: serve solo a dare il via allo stroke.
    stroke_trigger_adduction_delta: float = 0.08
    # Le variazioni di adduzione mentre le dita si chiudono sono artefatti WEART.
    stroke_trigger_closure_tolerance: float = 0.03
    stroke_trigger_stable_s: float = 0.25

    def __post_init__(self) -> None:
        values = tuple(vars(self).values())
        if not np.isfinite(values).all():
            raise ValueError("Tutti i parametri direct cap twist devono essere finiti")
        if self.cap_diameter_mm <= 0.0:
            raise ValueError("cap_diameter_mm deve essere positivo")
        for name in ("thumb_inner_rad", "thumb_twist_rad"):
            if not LOWER[0] <= getattr(self, name) <= UPPER[0]:
                raise ValueError(f"{name} deve essere in [{LOWER[0]}, {UPPER[0]}]")
        for name in ("index_outer_rad", "index_twist_rad"):
            if not LOWER[3] <= getattr(self, name) <= UPPER[3]:
                raise ValueError(f"{name} deve essere in [{LOWER[3]}, {UPPER[3]}]")
        if min(self.stroke_time_s, self.open_time_s, self.rewind_time_s, self.close_time_s) <= 0.0:
            raise ValueError("I tempi del ciclo devono essere positivi")
        if self.release_open_rad < 0.0:
            raise ValueError("release_open_rad non puo' essere negativo")
        for name in ("release_thumb_closure", "release_index_closure"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} deve essere in [0, 1]")
        for name in ("stroke_trigger_adduction_delta", "stroke_trigger_closure_tolerance"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"{name} deve essere in (0, 1]")
        if self.stroke_trigger_stable_s < 0.0:
            raise ValueError("stroke_trigger_stable_s non puo' essere negativo")


def _lerp(start: float, end: float, elapsed_s: float, duration_s: float) -> float:
    return start + float(np.clip(elapsed_s / duration_s, 0.0, 1.0)) * (end - start)


class CapTwistCycle:
    """Macchina a stati: approach -> armed -> stroke -> open -> rewind -> close."""

    def __init__(self, config: DirectCapTwistConfig):
        self.config = config
        self.phase = "approach"
        self.phase_start_s = 0.0
        self.frozen_flexion = np.zeros(4, dtype=float)
        self.open_flexion = np.zeros(4, dtype=float)
        self.stable_closures: tuple[float, float] | None = None
        self.stable_since_s: float | None = None
        self.adduction_reference: float | None = None

    def reset(self, now_s: float) -> None:
        self.phase = "approach"
        self.phase_start_s = now_s
        self.stable_closures = None
        self.stable_since_s = None
        self.adduction_reference = None

    def _enter_armed(self, now_s: float) -> None:
        self.phase = "armed"
        self.phase_start_s = now_s
        self.stable_closures = None
        self.stable_since_s = None
        self.adduction_reference = None

    def _triggered(
        self, thumb_closure: float, index_closure: float,
        thumb_adduction: float, now_s: float,
    ) -> bool:
        closures = (thumb_closure, index_closure)
        if (
            self.stable_closures is None
            or max(abs(a - b) for a, b in zip(closures, self.stable_closures))
            > self.config.stroke_trigger_closure_tolerance
        ):
            self.stable_closures = closures
            self.stable_since_s = now_s
            self.adduction_reference = None
            return False
        if now_s - self.stable_since_s < self.config.stroke_trigger_stable_s:
            return False
        if self.adduction_reference is None:
            self.adduction_reference = thumb_adduction
            return False
        return (
            abs(thumb_adduction - self.adduction_reference)
            >= self.config.stroke_trigger_adduction_delta
        )

    def _advance(self, now_s: float) -> None:
        cfg = self.config
        durations = {
            "stroke": cfg.stroke_time_s,
            "open": cfg.open_time_s,
            "rewind": cfg.rewind_time_s,
            "close": cfg.close_time_s,
        }
        next_phase = {"stroke": "open", "open": "rewind", "rewind": "close"}
        while self.phase in durations and now_s - self.phase_start_s >= durations[self.phase]:
            completed = self.phase
            self.phase_start_s += durations[self.phase]
            if completed == "close":
                self._enter_armed(now_s)
                break
            self.phase = next_phase[completed]

    def target(
        self, direct_target: np.ndarray, tip_distance_mm: float,
        thumb_closure: float, index_closure: float,
        thumb_adduction: float, now_s: float,
    ) -> np.ndarray:
        q = np.asarray(direct_target, dtype=float).copy()
        if q.shape != (12,) or not np.isfinite(q).all():
            raise ValueError("direct_target deve contenere 12 valori finiti")
        if not np.isfinite([tip_distance_mm, thumb_closure, index_closure, thumb_adduction, now_s]).all():
            raise ValueError("Distanza, dati WEART e tempo devono essere finiti")
        cfg = self.config
        released = (
            thumb_closure <= cfg.release_thumb_closure
            and index_closure <= cfg.release_index_closure
        )
        if self.phase != "approach" and released:
            self.reset(now_s)

        if self.phase == "approach":
            q[0], q[3] = cfg.thumb_inner_rad, cfg.index_outer_rad
            # Distanza stimata fra i polpastrelli: prepara la presa quando
            # raggiunge il diametro nominale del tappo.
            if not released and tip_distance_mm <= cfg.cap_diameter_mm:
                self.frozen_flexion = q[[1, 2, 4, 5]].copy()
                self.open_flexion = np.maximum(
                    LOWER[[1, 2, 4, 5]], self.frozen_flexion - cfg.release_open_rad
                )
                self._enter_armed(now_s)
            return np.clip(q, LOWER, UPPER)

        self._advance(now_s)
        elapsed_s = now_s - self.phase_start_s
        q[[1, 2, 4, 5]] = self.frozen_flexion
        if self.phase == "armed":
            q[0], q[3] = cfg.thumb_inner_rad, cfg.index_outer_rad
            if self._triggered(thumb_closure, index_closure, thumb_adduction, now_s):
                self.phase = "stroke"
                self.phase_start_s = now_s
        elif self.phase == "stroke":
            q[0] = _lerp(cfg.thumb_inner_rad, cfg.thumb_twist_rad, elapsed_s, cfg.stroke_time_s)
            q[3] = _lerp(cfg.index_outer_rad, cfg.index_twist_rad, elapsed_s, cfg.stroke_time_s)
        elif self.phase == "open":
            blend = float(np.clip(elapsed_s / cfg.open_time_s, 0.0, 1.0))
            q[[1, 2, 4, 5]] = (1.0 - blend) * self.frozen_flexion + blend * self.open_flexion
            q[0], q[3] = cfg.thumb_twist_rad, cfg.index_twist_rad
        elif self.phase == "rewind":
            q[[1, 2, 4, 5]] = self.open_flexion
            q[0] = _lerp(cfg.thumb_twist_rad, cfg.thumb_inner_rad, elapsed_s, cfg.rewind_time_s)
            q[3] = _lerp(cfg.index_twist_rad, cfg.index_outer_rad, elapsed_s, cfg.rewind_time_s)
        else:  # close
            blend = float(np.clip(elapsed_s / cfg.close_time_s, 0.0, 1.0))
            q[[1, 2, 4, 5]] = (1.0 - blend) * self.open_flexion + blend * self.frozen_flexion
            q[0], q[3] = cfg.thumb_inner_rad, cfg.index_outer_rad
        return np.clip(q, LOWER, UPPER)


class TipDistanceModel:
    """Distanza superficie-superficie fra le due sfere-polpastrello, in mm."""

    def __init__(self, urdf_path: str):
        path = Path(urdf_path).expanduser()
        if not path.is_file():
            raise ValueError("urdf_path deve indicare il file xhand_right.urdf")
        self.model = pin.buildModelFromUrdf(str(path))
        self.data = self.model.createData()
        self.thumb_frame = self.model.getFrameId("right_hand_thumb_rota_link2")
        self.index_frame = self.model.getFrameId("right_hand_index_rota_link2")
        if self.thumb_frame >= len(self.model.frames) or self.index_frame >= len(self.model.frames):
            raise ValueError("URDF XHand senza frame finali di pollice o indice")
        self.q_indices = np.array([self.model.idx_qs[self.model.getJointId(name)] for name in JOINT_NAMES])

    def distance_mm(self, xhand_q: np.ndarray) -> float:
        q = np.zeros(self.model.nq)
        q[self.q_indices] = xhand_q
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        thumb = self.data.oMf[self.thumb_frame].act(THUMB_CENTER)
        index = self.data.oMf[self.index_frame].act(INDEX_CENTER)
        center_distance_m = np.linalg.norm(thumb - index)
        return float(1e3 * (center_distance_m - THUMB_RADIUS_M - INDEX_RADIUS_M))


class WeartXHandCapDirectTwistNode(WeartXHandDirectRetargetingNode):
    def __init__(self):
        super().__init__(default_enable_hardware=True, node_name="weart_xhand_cap_direct_twist_retargeter")
        self.declare_parameter("urdf_path", "")
        defaults = DirectCapTwistConfig()
        for name, value in vars(defaults).items():
            self.declare_parameter(name, value)
        self.config = DirectCapTwistConfig(
            **{name: float(self.get_parameter(name).value) for name in vars(defaults)}
        )
        self.distance_model = TipDistanceModel(str(self.get_parameter("urdf_path").value))
        self.cycle = CapTwistCycle(self.config)
        self.phase_pub = self.create_publisher(String, "/xhand/cap_direct_twist_phase", 10)
        self.distance_pub = self.create_publisher(Float64, "/xhand/cap_tip_distance_mm", 10)
        self.last_phase = self.cycle.phase
        self.get_logger().info(
            "Direct cap twist: contact at tip distance <= "
            f"{self.config.cap_diameter_mm:.1f} mm; stroke "
            f"thumb {np.degrees(self.config.thumb_inner_rad):.0f}->"
            f"{np.degrees(self.config.thumb_twist_rad):.0f} deg, index "
            f"{np.degrees(self.config.index_outer_rad):.0f}->"
            f"{np.degrees(self.config.index_twist_rad):.0f} deg; trigger adduction "
            f"|delta| >= {self.config.stroke_trigger_adduction_delta:.2f} "
            f"dopo {self.config.stroke_trigger_stable_s:.2f} s di closure stabile."
        )

    def target_from_samples(self) -> np.ndarray:
        direct = super().target_from_samples()
        # La distanza va stimata sulla posa di ingresso, non sull'adduzione
        # WEART che il retargeter diretto avrebbe applicato.
        approach = direct.copy()
        approach[0], approach[3] = self.config.thumb_inner_rad, self.config.index_outer_rad
        distance_mm = self.distance_model.distance_mm(approach)
        target = self.cycle.target(
            direct, distance_mm, self.samples["thumb"].closure,
            self.samples["index"].closure,
            self.samples["thumb"].adduction, self.now_s(),
        )
        msg = Float64()
        msg.data = distance_mm
        self.distance_pub.publish(msg)
        phase = String()
        phase.data = self.cycle.phase
        self.phase_pub.publish(phase)
        if self.cycle.phase != self.last_phase:
            self.get_logger().info(
                f"Direct cap twist phase: {self.cycle.phase}; tip distance {distance_mm:.1f} mm"
            )
            self.last_phase = self.cycle.phase
        return target


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = WeartXHandCapDirectTwistNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
