#!/usr/bin/env python3
"""WEART -> XHand: pinch di precisione pollice-indice lungo una traiettoria calcolata.

Con la mano aperta si usa la posa del retargeter diretto. Chiudendo pollice
e indice si passa gradualmente alla posa di pinch. Le loro closure danno un
solo livello di pinch, che sceglie l'apertura fra i polpastrelli XHand.
I sei giunti di pollice e indice (adduzioni comprese) vengono letti da
xhand_pinch_table.csv, dove a ogni apertura corrisponde una posa in cui i due
polpastrelli sono affacciati e si chiudono sullo stesso punto. Chiudendo le
proprie dita l'operatore porta quindi sempre i polpastrelli XHand a toccarsi,
qualunque sia la differenza cinematica fra la sua mano e la XHand.

Nel pinch completo l'adduzione WEART del pollice e' ignorata: l'opposizione e'
quella della tabella. Medio, anulare e mignolo seguono il retargeter diretto;
il loro limite di flessione entra gradualmente insieme alla posa di pinch.
Filtro, limite di velocita',
tattile e modalita' LeRobot/replay sono ereditati. Avviare un solo retargeter.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import Empty, Float64, String

from weart_xhand_direct_retargeter_old import LOWER, UPPER, WeartXHandDirectRetargetingNode

PINCH_TABLE_PATH = Path(__file__).with_name("xhand_pinch_table.csv")
# Sotto questa closure una posa non e' un pinch e non puo' fare da taratura.
MIN_CALIBRATION_CLOSURE = 0.15


@dataclass(frozen=True)
class PinchConfig:
    """Closure e livelli in [0, 1], lunghezze in millimetri, angoli in radianti."""

    # Closure WEART di pollice e indice quando i polpastrelli dell'operatore
    # si toccano. Dipendono da mano e ditali: si tarano con /xhand/pinch_calibrate.
    thumb_contact_closure: float = 0.55
    index_contact_closure: float = 0.45
    # Peso del pollice nel livello di pinch; abbassarlo se la sua closure e' rumorosa.
    thumb_weight: float = 0.5

    # Fino a open_level si usa il retargeter diretto. La posa di pinch diventa
    # completa a pinch_blend_full_level. A contact_level i polpastrelli XHand
    # si toccano nel modello; oltre, viene comandata una stretta.
    open_level: float = 0.15
    pinch_blend_full_level: float = 0.35
    contact_level: float = 0.80
    max_aperture_mm: float = 70.0
    # Compenetrazione comandata a livello 1: determina la forza di presa.
    squeeze_max_mm: float = 4.0
    # Maggiore di 1: piu' risoluzione vicino al contatto, meno a mano aperta.
    aperture_exponent: float = 1.5

    # Oltre circa 1.3 rad il medio incrocia il pollice in posa di pinch.
    other_fingers_max_rad: float = 1.0

    def __post_init__(self) -> None:
        if not np.isfinite(tuple(vars(self).values())).all():
            raise ValueError("Tutti i parametri di pinch devono essere finiti")
        for name in ("thumb_contact_closure", "index_contact_closure"):
            if not MIN_CALIBRATION_CLOSURE <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} deve essere in [{MIN_CALIBRATION_CLOSURE}, 1]")
        if not 0.0 <= self.thumb_weight <= 1.0:
            raise ValueError("thumb_weight deve essere in [0, 1]")
        if not 0.0 <= self.open_level < self.pinch_blend_full_level <= self.contact_level < 1.0:
            raise ValueError("Serve 0 <= open_level < pinch_blend_full_level <= contact_level < 1")
        if self.max_aperture_mm <= 0.0 or self.squeeze_max_mm < 0.0:
            raise ValueError("max_aperture_mm deve essere positivo, squeeze_max_mm non negativo")
        if self.aperture_exponent <= 0.0:
            raise ValueError("aperture_exponent deve essere positivo")
        if not 0.0 <= self.other_fingers_max_rad <= UPPER[6]:
            raise ValueError(f"other_fingers_max_rad deve essere in [0, {UPPER[6]}]")


def pinch_level(thumb_closure: float, index_closure: float, cfg: PinchConfig) -> float:
    """Livello di pinch dalle closure WEART normalizzate al contatto."""
    if not np.isfinite([thumb_closure, index_closure]).all():
        raise ValueError("Le closure WEART devono essere finite")
    return (
        cfg.thumb_weight * thumb_closure / cfg.thumb_contact_closure
        + (1.0 - cfg.thumb_weight) * index_closure / cfg.index_contact_closure
    )


def pinch_blend_factor(level: float, cfg: PinchConfig) -> float:
    """0 = direct, 1 = traiettoria di pinch; transizione senza spigoli."""
    t = float(np.clip(
        (level - cfg.open_level) / (cfg.pinch_blend_full_level - cfg.open_level),
        0.0, 1.0,
    ))
    return t * t * (3.0 - 2.0 * t)


def pinch_aperture_mm(thumb_closure: float, index_closure: float, cfg: PinchConfig) -> float:
    """Apertura della posa di pinch; negativa quando stringono."""
    level = pinch_level(thumb_closure, index_closure, cfg)
    if level <= cfg.contact_level:
        closing = float(np.clip(
            (level - cfg.open_level) / (cfg.contact_level - cfg.open_level), 0.0, 1.0
        ))
        return cfg.max_aperture_mm * (1.0 - closing) ** cfg.aperture_exponent
    squeeze = min((level - cfg.contact_level) / (1.0 - cfg.contact_level), 1.0)
    return -cfg.squeeze_max_mm * squeeze


def load_pinch_table(path: Path = PINCH_TABLE_PATH) -> np.ndarray:
    """Righe [apertura_mm, sei giunti pollice/indice], apertura crescente."""
    table = np.loadtxt(path, delimiter=",", ndmin=2)
    if table.shape[1] != 7 or len(table) < 2 or not np.isfinite(table).all():
        raise ValueError(f"{path}: attese almeno due righe di 7 valori finiti")
    if not np.all(np.diff(table[:, 0]) > 0.0):
        raise ValueError(f"{path}: le aperture devono essere crescenti")
    if np.any(table[:, 1:] < LOWER[:6]) or np.any(table[:, 1:] > UPPER[:6]):
        raise ValueError(f"{path}: giunti fuori dai limiti XHand")
    return table


def pinch_target(
    direct_target: np.ndarray,
    aperture_mm: float,
    table: np.ndarray,
    *,
    joint_offsets_rad: np.ndarray,
    other_fingers_max_rad: float,
    blend: float = 1.0,
) -> np.ndarray:
    """Passa dalla posa direct alla posa di pinch secondo blend."""
    direct = np.asarray(direct_target, dtype=float)
    if direct.shape != (12,) or not np.isfinite(direct).all():
        raise ValueError("direct_target deve contenere 12 valori finiti")
    if not np.isfinite(blend) or not 0.0 <= blend <= 1.0:
        raise ValueError("blend deve essere in [0, 1]")
    q = direct.copy()
    for joint in range(6):
        q[joint] = np.interp(aperture_mm, table[:, 0], table[:, joint + 1])
    q[:6] += joint_offsets_rad
    q[6:] = np.minimum(q[6:], other_fingers_max_rad)
    return np.clip(direct + blend * (q - direct), LOWER, UPPER)


class WeartXHandPinchNode(WeartXHandDirectRetargetingNode):
    def __init__(self):
        # La tabella viene dall'URDF, non dalla mano reale: si parte senza
        # comandare i motori e si abilita l'hardware dopo la prova a vuoto.
        super().__init__(
            default_enable_hardware=True,
            node_name="weart_xhand_pinch_retargeter",
        )
        defaults = PinchConfig()
        for name, value in vars(defaults).items():
            self.declare_parameter(name, value)
        self.config = PinchConfig(
            **{name: float(self.get_parameter(name).value) for name in vars(defaults)}
        )
        # Correzioni per giunto se sulla mano reale i polpastrelli non
        # combaciano: ordine q[0]..q[5], sommate a ogni posa della tabella.
        self.declare_parameter("pinch_joint_offsets_rad", [0.0] * 6)
        self.joint_offsets_rad = np.asarray(
            self.get_parameter("pinch_joint_offsets_rad").value, dtype=float
        )
        if self.joint_offsets_rad.shape != (6,) or not np.isfinite(self.joint_offsets_rad).all():
            raise ValueError("pinch_joint_offsets_rad deve contenere 6 valori finiti")
        self.declare_parameter("voice_pinch_calibrate_phrase", "calibra")
        self.calibrate_phrase = str(
            self.get_parameter("voice_pinch_calibrate_phrase").value
        ).strip().lower()

        self.table = load_pinch_table()
        if not (
            self.table[0, 0] <= -self.config.squeeze_max_mm
            and self.config.max_aperture_mm <= self.table[-1, 0]
        ):
            raise ValueError(
                "squeeze_max_mm e max_aperture_mm devono stare nella tabella: "
                f"[{self.table[0, 0]:.1f}, {self.table[-1, 0]:.1f}] mm"
            )

        self.aperture_pub = self.create_publisher(Float64, "/xhand/pinch_aperture_mm", 10)
        self.blend_pub = self.create_publisher(Float64, "/xhand/pinch_blend", 10)
        # Taratura: l'operatore tiene i propri polpastrelli a contatto e
        # pubblica qui, oppure pronuncia la frase sul topic del riconoscitore.
        self.create_subscription(Empty, "/xhand/pinch_calibrate", self.calibrate_callback, 10)
        if self.calibrate_phrase:
            self.create_subscription(
                String,
                str(self.get_parameter("voice_tactile_reset_topic").value),
                self.voice_calibrate_callback,
                20,
            )
        self.get_logger().info(
            "Pinch profile: contatto operatore a closure pollice "
            f"{self.config.thumb_contact_closure:.2f} / indice "
            f"{self.config.index_contact_closure:.2f}; apertura da "
            f"{self.config.max_aperture_mm:.0f} a -{self.config.squeeze_max_mm:.1f} mm. "
            f"Direct fino a livello {self.config.open_level:.2f}, pinch completo a "
            f"{self.config.pinch_blend_full_level:.2f}. "
            f"Taratura: /xhand/pinch_calibrate o voce '{self.calibrate_phrase}'."
        )

    def voice_calibrate_callback(self, msg: String) -> None:
        if self.calibrate_phrase in msg.data.strip().lower():
            self.calibrate_callback()

    def calibrate_callback(self, _msg: Empty | None = None) -> None:
        if not (self.sample_is_fresh("thumb") and self.sample_is_fresh("index")):
            self.get_logger().warning("Taratura pinch ignorata: dati WEART assenti o vecchi.")
            return
        thumb = self.samples["thumb"].closure
        index = self.samples["index"].closure
        if min(thumb, index) < MIN_CALIBRATION_CLOSURE:
            self.get_logger().warning(
                f"Taratura pinch ignorata: closure pollice {thumb:.2f} / indice {index:.2f} "
                f"sotto {MIN_CALIBRATION_CLOSURE:.2f}. Tenere i polpastrelli a contatto."
            )
            return
        self.config = PinchConfig(
            **{
                **vars(self.config),
                "thumb_contact_closure": thumb,
                "index_contact_closure": index,
            }
        )
        self.get_logger().info(
            f"Pinch tarato: contatto a closure pollice {thumb:.2f} / indice {index:.2f}. "
            "Per renderlo permanente: -p thumb_contact_closure:="
            f"{thumb:.2f} -p index_contact_closure:={index:.2f}"
        )

    def target_from_samples(self) -> np.ndarray:
        thumb_closure = self.samples["thumb"].closure
        index_closure = self.samples["index"].closure
        blend = pinch_blend_factor(
            pinch_level(thumb_closure, index_closure, self.config), self.config
        )
        aperture_mm = pinch_aperture_mm(
            thumb_closure,
            index_closure,
            self.config,
        )
        aperture_msg = Float64()
        aperture_msg.data = aperture_mm
        self.aperture_pub.publish(aperture_msg)
        blend_msg = Float64()
        blend_msg.data = blend
        self.blend_pub.publish(blend_msg)
        return pinch_target(
            super().target_from_samples(),
            aperture_mm,
            self.table,
            joint_offsets_rad=self.joint_offsets_rad,
            other_fingers_max_rad=self.config.other_fingers_max_rad,
            blend=blend,
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = WeartXHandPinchNode()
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
