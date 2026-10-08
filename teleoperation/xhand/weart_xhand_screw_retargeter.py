#!/usr/bin/env python3
"""WEART -> XHand: flessione del pollice stabile durante avvitamento/svitamento.

Prima riconosce la posa di pinch, poi un'andata e ritorno dell'adduzione del
pollice. Gia' mentre attende la conferma protegge le due flessioni del pollice
XHand dalle variazioni spurie di closure; dopo la conferma accoppia anche
l'adduzione laterale dell'indice q[3] al pollice q[0].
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
    grasp_on_thumb_closure: float = 0.40
    grasp_on_index_min_closure: float = 0.45
    pinch_hold_s: float = 0.3

    # Escursione richiesta sia all'andata sia al ritorno di q[0]. La finestra
    # impedisce che due movimenti distanti nel tempo attivino la modalita'.
    oscillation_min_excursion_rad: float = 0.12
    oscillation_window_s: float = 2

    # La closure spuria durante il gesto non disattiva il blocco. Occorrono
    # dita aperte E adduzione quasi ferma per questi intervalli.
    release_thumb_closure_max: float = 0.20
    release_index_closure_min: float = 0.40
    release_hold_s: float = 0.50
    adduction_quiet_delta_rad: float = 0.02
    adduction_quiet_s: float = 0.35

    # q[3] e' limitato dalla XHand a circa -10/+10 gradi. La posa iniziale
    # dipende dal lato da cui parte il pollice: adduzione WEART esterna
    # (>= 0.55) -> +10 gradi, interna (< 0.45) -> -10 gradi. Dopo
    # index_sweep_thumb_rad di movimento verso l'altro lato q[3] raggiunge
    # l'estremo opposto. Il valore 0.35 rad e' una prima taratura.
    index_rest_rad: float = 0.0
    index_grasp_rad: float = float(UPPER[3])
    index_end_rad: float = float(LOWER[3])
    index_sweep_thumb_rad: float = 0.35
    thumb_external_adduction_min: float = 0.42
    thumb_internal_adduction_max: float = 0.37

    def __post_init__(self) -> None:
        if not np.isfinite(tuple(vars(self).values())).all():
            raise ValueError("Tutti i parametri screw devono essere finiti")
        for name in (
            "grasp_on_thumb_closure", "grasp_on_index_min_closure",
            "release_thumb_closure_max", "release_index_closure_min",
            "thumb_external_adduction_min", "thumb_internal_adduction_max",
        ):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} deve essere in [0, 1]")
        if self.grasp_on_thumb_closure == 0.0:
            raise ValueError("grasp_on_thumb_closure deve essere maggiore di zero")
        if self.grasp_on_index_min_closure == 0.0:
            raise ValueError("grasp_on_index_min_closure deve essere maggiore di zero")
        for name in (
            "pinch_hold_s", "oscillation_min_excursion_rad", "oscillation_window_s",
            "release_hold_s", "adduction_quiet_delta_rad", "adduction_quiet_s",
            "index_sweep_thumb_rad",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} deve essere positivo")
        if not all(
            LOWER[3] <= angle <= UPPER[3]
            for angle in (self.index_rest_rad, self.index_grasp_rad, self.index_end_rad)
        ):
            raise ValueError(f"Posa indice fuori da [{LOWER[3]}, {UPPER[3]}] rad")
        if self.thumb_internal_adduction_max >= self.thumb_external_adduction_min:
            raise ValueError(
                "thumb_internal_adduction_max deve essere minore di "
                "thumb_external_adduction_min"
            )


class ScrewStrokeSynergy:
    """Stati ready -> monitor -> twist -> ready.

    ready attende il pinch; monitor blocca provvisoriamente q[1:3] e attende
    l'andata/ritorno; monitor e twist accoppiano q[3] a q[0].
    """

    def __init__(self, config: ScrewConfig):
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.phase = "ready"
        self.pinch_candidate_since_s: float | None = None
        self.monitor_started_s = 0.0
        self.thumb_reference_rad = 0.0
        self.index_start_rad = self.config.index_rest_rad
        self.stroke_direction = 0
        self.stroke_extreme_rad = 0.0
        self.max_thumb_closure = 0.0
        self.thumb_closed_joints = np.zeros(2, dtype=float)
        self.quiet_reference_rad = 0.0
        self.last_adduction_motion_s = 0.0
        self.release_candidate_since_s: float | None = None

    def _start_monitor(
        self,
        q: np.ndarray,
        closure: float,
        thumb_adduction: float,
        now_s: float,
    ) -> None:
        self.phase = "monitor"
        self.monitor_started_s = now_s
        self.thumb_reference_rad = float(q[0])
        # Nella fascia 0.45--0.55 il lato non e' esplicitamente classificato
        # dal sensore; mantenere +10 evita uno scatto rispetto alla posa di
        # pinch normale. Fuori dalla fascia valgono le due condizioni richieste.
        if thumb_adduction < self.config.thumb_internal_adduction_max:
            self.index_start_rad = self.config.index_grasp_rad
        elif thumb_adduction >= self.config.thumb_external_adduction_min:
            self.index_start_rad = self.config.index_end_rad
        else:
            self.index_start_rad = self.config.index_grasp_rad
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

    def _update_adduction_motion(self, q0: float, now_s: float) -> None:
        # Il riferimento mobile intercetta anche un moto lento composto da
        # piccoli passi, che un confronto fra due soli campioni perderebbe.
        if abs(q0 - self.quiet_reference_rad) >= self.config.adduction_quiet_delta_rad:
            self.quiet_reference_rad = q0
            self.last_adduction_motion_s = now_s

    def target(
        self,
        direct_target: np.ndarray,
        thumb_closure: float,
        thumb_adduction: float,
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
        if not np.isfinite([thumb_closure, thumb_adduction, index_closure, now_s]).all():
            raise ValueError("Closure e tempo devono essere finiti")
        thumb_closure = float(np.clip(thumb_closure, 0.0, 1.0))
        thumb_adduction = float(np.clip(thumb_adduction, 0.0, 1.0))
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
                    self._start_monitor(q, thumb_closure, thumb_adduction, now_s)
            else:
                self.pinch_candidate_since_s = None

        if self.phase == "monitor":
            self._remember_most_closed(q, thumb_closure)
            # Non si esce al primo calo di closure: e' proprio l'artefatto
            # WEART che vogliamo ignorare durante l'andata e ritorno.
            if now_s - self.monitor_started_s > cfg.oscillation_window_s:
                self.reset()
            elif self._saw_forward_and_back(q0):
                self.phase = "twist"
                self.quiet_reference_rad = q0
                self.last_adduction_motion_s = now_s
                self.release_candidate_since_s = None

        if self.phase == "twist":
            self._remember_most_closed(q, thumb_closure)
            self._update_adduction_motion(q0, now_s)
            open_posture = (
                thumb_closure <= cfg.release_thumb_closure_max
                and index_closure <= cfg.release_index_closure_min
            )
            #quiet = now_s - self.last_adduction_motion_s >= cfg.adduction_quiet_s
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
            # Pollice esterno: q[0] cresce verso adduzione WEART 0 e indice
            # +10 -> -10. Pollice interno: q[0] diminuisce verso l'esterno e
            # indice -10 -> +10. La formula gestisce anche il ritorno.
            index_range_rad = cfg.index_grasp_rad - cfg.index_end_rad
            q[3] = self.index_start_rad - index_range_rad * (
                (q0 - self.thumb_reference_rad) / cfg.index_sweep_thumb_rad
            )
        else:
            # Prima del pinch, accompagna l'indice da riposo a +10 gradi
            # secondo il dito meno vicino alla sua soglia di presa.
            t = float(np.clip(min(
                thumb_closure / cfg.grasp_on_thumb_closure,
                index_closure / cfg.grasp_on_index_min_closure,
            ), 0.0, 1.0))
            t = t * t * (3.0 - 2.0 * t)  # smoothstep: nessuno scatto alle soglie
            q[3] = cfg.index_rest_rad + t * (cfg.index_grasp_rad - cfg.index_rest_rad)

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
            f"corsa indice {self.synergy.config.index_sweep_thumb_rad:.3f} rad; "
            f"esterno >= {self.synergy.config.thumb_external_adduction_min:.2f}, "
            f"interno < {self.synergy.config.thumb_internal_adduction_max:.2f}"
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
            self.samples["thumb"].adduction,
            self.samples["index"].closure,
            now_s,
        )
        phase_msg = String()
        phase_msg.data = self.synergy.phase
        self.phase_pub.publish(phase_msg)
        if self.synergy.phase != self.last_logged_phase:
            self.get_logger().info(
                f"Screw phase: {self.synergy.phase} | "
                f"thumb max closure={self.synergy.max_thumb_closure:.3f}"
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
