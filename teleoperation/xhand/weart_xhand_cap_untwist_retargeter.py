#!/usr/bin/env python3
"""Come weart_xhand_cap_twist_retargeter.py, ma svita.

Presa, rilascio, taratura, tabella e parametri sono gli stessi. Il colpo di
rotazione parte dal capo opposto della corsa: a mano aperta la presa si
prepara con il pollice all'esterno e l'indice contro il medio, e dopo la presa
ruota di stroke_deg nel verso che svita. Svitare e': stringere, aprire,
ristringere. invert_twist scambia i due capi.

Con adaptive_grip ogni dito ha la propria apertura e usa il proprio sensore
tattile: avvicinandosi si ferma appena tocca, in presa chiude finche' sente
grip_force_n, e il colpo aspetta che entrambe le dita stringano. Il tappo puo'
cosi' stare fuori centro di alcuni millimetri. Avviare un solo retargeter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import Float64MultiArray

from weart_xhand_cap_twist_retargeter import WeartXHandCapTwistNode as BaseCapTwistNode


@dataclass(frozen=True)
class AdaptiveGripConfig:
    """Forze in newton, lunghezze in millimetri, tempi in secondi."""

    # Avvicinandosi un dito si ferma a questa forza; in presa chiude fino a
    # grip_force_n. Sono norme della forza del polpastrello meno quella a
    # mano aperta, cosi' la deriva del sensore non conta.
    touch_force_n: float = 0.5
    grip_force_n: float = 4.0
    # Velocita' massima di chiusura, in apertura (il polpastrello si sposta
    # della meta'): fra due letture tattili il dito non deve spingere il tappo.
    closing_mm_s: float = 60.0
    # Oltre questa eta' i dati tattili non si usano.
    tactile_timeout_s: float = 0.3
    # La rotazione parte comunque dopo questo tempo dalla presa.
    firm_timeout_s: float = 1.0

    def __post_init__(self) -> None:
        if not np.isfinite(tuple(vars(self).values())).all():
            raise ValueError("Tutti i parametri della presa adattiva devono essere finiti")
        if not 0.0 < self.touch_force_n <= self.grip_force_n:
            raise ValueError("Serve 0 < touch_force_n <= grip_force_n")
        if self.closing_mm_s <= 0.0:
            raise ValueError("closing_mm_s deve essere positivo")
        if min(self.tactile_timeout_s, self.firm_timeout_s) <= 0.0:
            raise ValueError("tactile_timeout_s e firm_timeout_s devono essere positivi")


class AdaptiveGrip:
    """Apertura di pollice e indice a partire da quella comune e dalle forze di contatto."""

    def __init__(self) -> None:
        self.openings_mm = np.zeros(2)
        self.started = False

    def update(
        self,
        opening_mm: float,
        gripping: bool,
        forces_n: np.ndarray | None,
        step_s: float,
        cfg: AdaptiveGripConfig,
        *,
        min_opening_mm: float,
        squeeze_max_mm: float,
    ) -> np.ndarray:
        """forces_n None = senza tattile: entrambe le dita all'apertura comune."""
        if forces_n is None or not self.started:
            self.openings_mm[:] = opening_mm
            self.started = True
            return self.openings_mm.copy()
        for finger in range(2):
            closed_mm = self.openings_mm[finger] - cfg.closing_mm_s * step_s
            if not gripping:
                # Riaprire e' sempre permesso; chiudere solo finche' non tocca.
                if opening_mm >= self.openings_mm[finger]:
                    self.openings_mm[finger] = opening_mm
                elif forces_n[finger] < cfg.touch_force_n:
                    self.openings_mm[finger] = max(closed_mm, opening_mm)
            elif forces_n[finger] < cfg.grip_force_n:
                other = self.openings_mm[1 - finger]
                self.openings_mm[finger] = max(
                    closed_mm,
                    min_opening_mm,
                    # La media delle due aperture e' lo schiacciamento del tappo.
                    min(self.openings_mm[finger], -2.0 * squeeze_max_mm - other),
                )
        return self.openings_mm.copy()

    def firm(self, forces_n: np.ndarray | None, cfg: AdaptiveGripConfig) -> bool:
        return forces_n is None or bool(np.all(forces_n >= cfg.grip_force_n))


class WeartXHandCapUntwistNode(BaseCapTwistNode):
    def __init__(self):
        super().__init__(
            node_name="weart_xhand_cap_untwist_retargeter",
            unscrew=True,
        )
        defaults = AdaptiveGripConfig()
        for name, value in vars(defaults).items():
            self.declare_parameter(name, value)
        self.adaptive = AdaptiveGripConfig(
            **{name: float(self.get_parameter(name).value) for name in vars(defaults)}
        )
        # true = ogni dito chiude sul tappo con il proprio sensore tattile;
        # mai provata sulla mano reale, le soglie di forza sono da tarare.
        self.declare_parameter("adaptive_grip", False)
        self.adaptive_enabled = bool(self.get_parameter("adaptive_grip").value)

        self.grip = AdaptiveGrip()
        # Norme delle forze di pollice e indice: ultima lettura, istante e
        # valore a mano aperta.
        self.tactile_n: np.ndarray | None = None
        self.tactile_rx_s = -float("inf")
        self.tactile_baseline_n: np.ndarray | None = None
        self.forces_n: np.ndarray | None = None
        self.create_subscription(
            Float64MultiArray, "/xhand/tactile_force_norms", self.tactile_callback, 20
        )

        self.get_logger().info(
            "Presa adattiva: tocco a "
            f"{self.adaptive.touch_force_n:.1f} N, stretta a {self.adaptive.grip_force_n:.1f} N."
            if self.adaptive_enabled
            else "Presa adattiva disattivata."
        )

    def tactile_callback(self, msg: Float64MultiArray) -> None:
        if len(msg.data) >= 2 and np.isfinite(msg.data[:2]).all():
            self.tactile_n = np.array(msg.data[:2], dtype=float)
            self.tactile_rx_s = self.now_s()

    def finger_openings_mm(self, opening_mm: float) -> tuple[float, float]:
        now_s = self.now_s()
        self.forces_n = None
        if (
            self.adaptive_enabled
            and self.tactile_n is not None
            and now_s - self.tactile_rx_s <= self.adaptive.tactile_timeout_s
        ):
            # A mano aperta i polpastrelli non toccano nulla: e' lo zero.
            if self.tactile_baseline_n is None or opening_mm >= self.config.max_opening_mm:
                self.tactile_baseline_n = self.tactile_n.copy()
            self.forces_n = np.maximum(self.tactile_n - self.tactile_baseline_n, 0.0)
        self.contact_forces_n = (0.0, 0.0) if self.forces_n is None else tuple(self.forces_n)

        thumb_mm, index_mm = self.grip.update(
            opening_mm,
            self.latch.gripping,
            self.forces_n,
            self.step_s,
            self.adaptive,
            min_opening_mm=float(self.table.openings_mm[0]),
            squeeze_max_mm=self.config.squeeze_max_mm,
        )
        return float(thumb_mm), float(index_mm)

    def grip_is_firm(self) -> bool:
        return (
            self.now_s() - self.grip_start_s >= self.adaptive.firm_timeout_s
            or self.grip.firm(self.forces_n, self.adaptive)
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = WeartXHandCapUntwistNode()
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
