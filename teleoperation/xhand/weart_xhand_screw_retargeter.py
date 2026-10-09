#!/usr/bin/env python3
"""WEART -> XHand: flessione del pollice stabile durante avvitamento/svitamento.

Prima riconosce la posa di pinch, poi un'andata e ritorno dell'adduzione del
pollice. Gia' mentre attende la conferma protegge le due flessioni del pollice
XHand dalle variazioni spurie di closure. Da monitor in poi l'adduzione
laterale dell'indice q[3] segue il target del pollice q[0] tra due estremi
configurati; in ready conserva l'ultima posa solo se arriva da monitor.
Le sottoscrizioni ai messaggi WEART tipizzati e il caricamento delle relative
librerie ROS per il Python con permessi EtherCAT sono ereditati dal nodo base.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import Empty, String

from weart_xhand_direct_retargeter import LOWER, UPPER, WeartXHandDirectRetargetingNode


@dataclass(frozen=True)
class ScrewConfig:
    """Soglie: closure WEART in [0, 1], angoli in radianti, tempi in secondi."""

    # Nei log di svitamento il pollice chiuso era circa 0.57-0.59, l'indice
    # circa 0.39-0.53. Una posa candidata deve durare pinch_hold_s.
    grasp_on_thumb_closure: float = 0.3
    grasp_on_index_min_closure: float = 0.2
    pinch_hold_s: float = 0.3

    # Escursione richiesta sia all'andata sia al ritorno di q[0]. La finestra
    # impedisce che due movimenti distanti nel tempo attivino la modalita'.
    oscillation_min_excursion_rad: float = 0.000000000001
    oscillation_window_s: float = 1

    # La closure spuria durante il gesto non disattiva il blocco: entrambe le
    # dita devono risultare aperte per release_hold_s.
    release_thumb_closure_max: float = 0.20
    release_index_closure_max: float = 0.40
    release_hold_s: float = 0.25

    # Mappatura attiva in monitor e twist: q[0] da 0.5 a 1.8 rad porta
    # q[3] da -10 a +10 gradi. Fuori dall'intervallo q[3] resta al limite.
    thumb_index_min_rad: float = 0.5
    thumb_index_max_rad: float = 1.8
    index_at_thumb_min_rad: float = float(LOWER[3])
    index_at_thumb_max_rad: float = float(UPPER[3])

    def __post_init__(self) -> None:
        if not np.isfinite(tuple(vars(self).values())).all():
            raise ValueError("Tutti i parametri screw devono essere finiti")
        for name in (
            "grasp_on_thumb_closure", "grasp_on_index_min_closure",
            "release_thumb_closure_max", "release_index_closure_max",
        ):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} deve essere in [0, 1]")
        if self.grasp_on_thumb_closure == 0.0:
            raise ValueError("grasp_on_thumb_closure deve essere maggiore di zero")
        if self.grasp_on_index_min_closure == 0.0:
            raise ValueError("grasp_on_index_min_closure deve essere maggiore di zero")
        for name in (
            "pinch_hold_s", "oscillation_min_excursion_rad", "oscillation_window_s",
            "release_hold_s",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} deve essere positivo")
        if not 0.0 <= self.thumb_index_min_rad < self.thumb_index_max_rad <= UPPER[0]:
            raise ValueError(
                f"Intervallo del pollice fuori da [0, {UPPER[0]}] rad "
                "o con estremi invertiti"
            )
        if not all(
            LOWER[3] <= angle <= UPPER[3]
            for angle in (self.index_at_thumb_min_rad, self.index_at_thumb_max_rad)
        ):
            raise ValueError(f"Posa indice fuori da [{LOWER[3]}, {UPPER[3]}] rad")
        if self.index_at_thumb_min_rad >= self.index_at_thumb_max_rad:
            raise ValueError(
                "index_at_thumb_min_rad deve essere minore di "
                "index_at_thumb_max_rad"
            )


class ScrewStrokeSynergy:
    """Stati ready -> monitor -> twist -> ready.

    ready attende il pinch; monitor blocca provvisoriamente q[1:3] e attende
    l'andata/ritorno. q[3] segue q[0] solo in monitor e twist.
    """

    def __init__(self, config: ScrewConfig):
        self.config = config
        self.phase: str | None = None
        self.previous_phase: str | None = None
        self.last_index_target_rad = 0.0
        self.reset()

    def reset(self, *, keep_index: bool = False) -> None:
        self.previous_phase = self.phase
        if not keep_index:
            self.last_index_target_rad = 0.0
        self.phase = "ready"
        self.pinch_candidate_since_s: float | None = None
        self.monitor_started_s = 0.0
        self.thumb_reference_rad = 0.0
        self.stroke_direction = 0
        self.stroke_extreme_rad = 0.0
        self.max_thumb_closure = 0.0
        self.thumb_closed_joints = np.zeros(2, dtype=float)
        self.release_candidate_since_s: float | None = None

    def _start_monitor(
        self,
        q: np.ndarray,
        closure: float,
        now_s: float,
    ) -> None:
        self.previous_phase = self.phase
        self.phase = "monitor"
        self.monitor_started_s = now_s
        self.thumb_reference_rad = float(q[0])
        self.stroke_direction = 0
        self.stroke_extreme_rad = float(q[0])
        self.max_thumb_closure = closure
        self.thumb_closed_joints = q[1:3].copy()

    def _remember_most_closed(self, q: np.ndarray, closure: float) -> None:
        # Il mapping diretto di q[1:3] cresce con la closure WEART: i valori
        # salvati corrispondono alla presa piu' chiusa vista finora.
        if closure > self.max_thumb_closure:
            self.max_thumb_closure = closure
            self.thumb_closed_joints = q[1:3].copy()

    def _saw_forward_and_back(self, q0: float) -> bool:
        """Rileva un'escursione e la sua inversione, ignorando piccole fluttuazioni."""
        minimum = self.config.oscillation_min_excursion_rad
        if self.stroke_direction == 0:
            delta = q0 - self.thumb_reference_rad
            if abs(delta) >= minimum:
                self.stroke_direction = 1 if delta > 0.0 else -1
                self.stroke_extreme_rad = q0
            return False
        if self.stroke_direction > 0:
            self.stroke_extreme_rad = max(self.stroke_extreme_rad, q0)
            return self.stroke_extreme_rad - q0 >= minimum
        self.stroke_extreme_rad = min(self.stroke_extreme_rad, q0)
        return q0 - self.stroke_extreme_rad >= minimum

    def target(
        self,
        direct_target: np.ndarray,
        thumb_closure: float,
        index_closure: float,
        now_s: float,
    ) -> np.ndarray:
        """Modifica q[1], q[2], q[3]; q[0] resta il target WEART del pollice.

        Il blocco riguarda i target comandati, non le posizioni misurate dal
        robot. Gli altri giunti restano quelli del retargeter diretto.
        """
        q = np.asarray(direct_target, dtype=float).copy()
        if q.shape != (12,) or not np.isfinite(q).all():
            raise ValueError("direct_target deve contenere 12 valori finiti")
        if not np.isfinite([thumb_closure, index_closure, now_s]).all():
            raise ValueError("Closure e tempo devono essere finiti")
        thumb_closure = float(np.clip(thumb_closure, 0.0, 1.0))
        index_closure = float(np.clip(index_closure, 0.0, 1.0))
        q0 = float(q[0])
        cfg = self.config

        pinch_posture = (
            thumb_closure >= cfg.grasp_on_thumb_closure
            and index_closure >= cfg.grasp_on_index_min_closure
        )
        if self.phase == "ready":
            if pinch_posture:
                if self.pinch_candidate_since_s is None:
                    self.pinch_candidate_since_s = now_s
                elif now_s - self.pinch_candidate_since_s >= cfg.pinch_hold_s:
                    self._start_monitor(q, thumb_closure, now_s)
            else:
                self.pinch_candidate_since_s = None

        if self.phase == "monitor":
            self._remember_most_closed(q, thumb_closure)
            # Non si esce al primo calo di closure: e' proprio l'artefatto
            # WEART che vogliamo ignorare durante l'andata e ritorno.
            if now_s - self.monitor_started_s > cfg.oscillation_window_s:
                self.reset(keep_index=True)
            elif self._saw_forward_and_back(q0):
                self.previous_phase = self.phase
                self.phase = "twist"
                self.release_candidate_since_s = None

        if self.phase == "twist":
            self._remember_most_closed(q, thumb_closure)
            open_posture = (
                thumb_closure <= cfg.release_thumb_closure_max
                and index_closure <= cfg.release_index_closure_max
            )
            if open_posture:
                if self.release_candidate_since_s is None:
                    self.release_candidate_since_s = now_s
                elif now_s - self.release_candidate_since_s >= cfg.release_hold_s:
                    self.reset()
            else:
                self.release_candidate_since_s = None

        if self.phase in ("monitor", "twist"):
            # Il blocco inizia gia' durante la conferma dell'oscillazione:
            # altrimenti il primo mezzo movimento aprirebbe la XHand.
            # Una closure ancora maggiore aggiorna il valore bloccato.
            q[1:3] = self.thumb_closed_joints
            thumb_fraction = float(np.clip(
                (q0 - cfg.thumb_index_min_rad)
                / (cfg.thumb_index_max_rad - cfg.thumb_index_min_rad),
                0.0,
                1.0,
            ))
            q[3] = cfg.index_at_thumb_min_rad + thumb_fraction * (
                cfg.index_at_thumb_max_rad - cfg.index_at_thumb_min_rad
            )
            self.last_index_target_rad = float(q[3])
        else:
            # Dopo un timeout di monitor, resta nell'ultima posa. Dopo twist
            # o un reset esplicito torna alla posa neutra.
            print(self.previous_phase, self.phase, self.last_index_target_rad)
            q[3] = self.last_index_target_rad if self.previous_phase == "monitor" else 0.0

        # q[3] resta in circa -10/+10 gradi; anche gli altri giunti sono limitati.
        return np.clip(q, LOWER, UPPER)


class WeartXHandScrewNode(WeartXHandDirectRetargetingNode):
    def __init__(
        self,
        *,
        defaults: ScrewConfig | None = None,
        node_name: str = "weart_xhand_screw_retargeter",
    ):
        # Il nodo base gestisce WEART, filtro, limite di velocita' e SDK;
        # questo profilo cambia soltanto il target prima dell'invio alla XHand.
        super().__init__(default_enable_hardware=True, node_name=node_name)
        defaults = defaults or ScrewConfig()
        for name, value in vars(defaults).items():
            self.declare_parameter(name, value)
        self.synergy = ScrewStrokeSynergy(
            ScrewConfig(
                **{name: float(self.get_parameter(name).value) for name in vars(defaults)}
            )
        )
        self.phase_pub = self.create_publisher(String, "/xhand/screw_phase", 10)
        # Uscita esplicita dal blocco se le soglie di rilascio non coincidono
        # con la postura reale. Il target normale riprende al ciclo successivo.
        self.create_subscription(Empty, "/xhand/screw_reset", self.screw_reset_callback, 10)
        self.last_target_time_s: float | None = None
        self.last_logged_phase = self.synergy.phase
        self.get_logger().info(
            "Screw profile: oscillazione minima "
            f"{self.synergy.config.oscillation_min_excursion_rad:.3f} rad, "
            "indice attivo da monitor: "
            f"q0={self.synergy.config.thumb_index_min_rad:.3f} -> "
            f"q3={self.synergy.config.index_at_thumb_min_rad:.3f}, "
            f"q0={self.synergy.config.thumb_index_max_rad:.3f} -> "
            f"q3={self.synergy.config.index_at_thumb_max_rad:.3f} rad"
        )

    def screw_reset_callback(self, _msg: Empty) -> None:
        self.synergy.reset()
        self.get_logger().info("Screw phase reset requested")

    def target_from_samples(self) -> np.ndarray:
        now_s = time.monotonic()
        # Dopo un'interruzione dei dati non riusiamo una vecchia presa.
        if (
            self.last_target_time_s is not None
            and now_s - self.last_target_time_s > self.max_sample_age_s
        ):
            self.synergy.reset()
        self.last_target_time_s = now_s

        q = super().target_from_samples()
        q = self.synergy.target(
            q,
            self.samples["thumb"].closure,
            self.samples["index"].closure,
            now_s,
        )
        phase_msg = String()
        phase_msg.data = self.synergy.phase
        self.phase_pub.publish(phase_msg)
        if self.synergy.phase != self.last_logged_phase:
            self.get_logger().info(
                f"Screw phase: {self.synergy.phase} | "
                f"thumb max closure={self.synergy.max_thumb_closure:.3f} | "
                f"previous phase={self.last_logged_phase}"
            )
            self.last_logged_phase = self.synergy.phase
        return q


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = WeartXHandScrewNode()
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
