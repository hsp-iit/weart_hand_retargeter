#!/usr/bin/env python3
"""WEART -> XHand: presa a tripode di penna o pennarello con pollice, indice e medio.

Con la mano aperta si usa la posa del retargeter diretto. Chiudendo pollice,
indice e medio si passa gradualmente alla posa di presa. Le tre closure danno
un solo livello di presa, che sceglie l'apertura fra i polpastrelli XHand e
la superficie della penna. Gli otto giunti di pollice, indice e medio
(adduzioni comprese) vengono letti da xhand_pen_table.csv per il diametro
pen_diameter_mm: a ogni apertura corrisponde una posa in cui i tre
polpastrelli sono disposti attorno allo stesso asse e si chiudono su di esso,
il pollice e l'indice coi polpastrelli, il medio col lato del polpastrello.
Chiudendo le proprie dita l'operatore porta quindi sempre le tre dita XHand
a stringere la penna, qualunque sia la differenza cinematica fra le mani.

Nella presa completa l'adduzione WEART del pollice e' ignorata. Anulare e
mignolo seguono il retargeter diretto; il loro limite di flessione entra
gradualmente insieme alla posa di presa. Filtro, limite di velocita',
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

PEN_TABLE_PATH = Path(__file__).with_name("xhand_pen_table.csv")
FINGERS = ("thumb", "index", "middle")
# Giunti in tabella: pollice q[0..2], indice q[3..5], medio q[6..7].
TABLE_JOINTS = 8
# Sotto questa closure una posa non e' una presa e non puo' fare da taratura.
MIN_CALIBRATION_CLOSURE = 0.15


@dataclass(frozen=True)
class PenConfig:
    """Closure e livelli in [0, 1], lunghezze in millimetri, angoli in radianti."""

    # Closure WEART delle tre dita quando l'operatore tiene una penna.
    # Dipendono da mano e ditali: si tarano con /xhand/pen_calibrate.
    thumb_contact_closure: float = 0.50
    index_contact_closure: float = 0.50
    middle_contact_closure: float = 0.50
    # Pesi di pollice e indice nel livello di presa; il medio ha il resto.
    # Abbassare il peso di un dito se la sua closure e' rumorosa.
    thumb_weight: float = 0.4
    index_weight: float = 0.3

    # Fino a open_level si usa il retargeter diretto. La posa di presa diventa
    # completa a grasp_blend_full_level. A contact_level i polpastrelli XHand
    # toccano la penna nel modello; oltre, viene comandata una stretta.
    open_level: float = 0.15
    grasp_blend_full_level: float = 0.35
    contact_level: float = 0.80
    max_aperture_mm: float = 30.0
    # Compenetrazione comandata a livello 1: determina la forza di presa.
    squeeze_max_mm: float = 3.0
    # Maggiore di 1: piu' risoluzione vicino al contatto, meno a mano aperta.
    aperture_exponent: float = 1.5

    # Diametro dell'oggetto, entro quelli della tabella (8-20 mm).
    pen_diameter_mm: float = 12.0
    # Anulare e mignolo sono verificati sulle mesh fino a questa flessione.
    other_fingers_max_rad: float = 1.0

    def __post_init__(self) -> None:
        if not np.isfinite(tuple(vars(self).values())).all():
            raise ValueError("Tutti i parametri della presa devono essere finiti")
        for finger in FINGERS:
            name = f"{finger}_contact_closure"
            if not MIN_CALIBRATION_CLOSURE <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} deve essere in [{MIN_CALIBRATION_CLOSURE}, 1]")
        if min(self.thumb_weight, self.index_weight) < 0.0 or self.thumb_weight + self.index_weight > 1.0:
            raise ValueError("thumb_weight e index_weight devono essere non negativi, con somma <= 1")
        if not 0.0 <= self.open_level < self.grasp_blend_full_level <= self.contact_level < 1.0:
            raise ValueError("Serve 0 <= open_level < grasp_blend_full_level <= contact_level < 1")
        if self.max_aperture_mm <= 0.0 or self.squeeze_max_mm < 0.0:
            raise ValueError("max_aperture_mm deve essere positivo, squeeze_max_mm non negativo")
        if self.aperture_exponent <= 0.0:
            raise ValueError("aperture_exponent deve essere positivo")
        if self.pen_diameter_mm <= 0.0:
            raise ValueError("pen_diameter_mm deve essere positivo")
        if not 0.0 <= self.other_fingers_max_rad <= UPPER[8]:
            raise ValueError(f"other_fingers_max_rad deve essere in [0, {UPPER[8]}]")

    @property
    def weights(self) -> np.ndarray:
        return np.array([
            self.thumb_weight, self.index_weight, 1.0 - self.thumb_weight - self.index_weight
        ])

    @property
    def contact_closures(self) -> np.ndarray:
        return np.array([getattr(self, f"{finger}_contact_closure") for finger in FINGERS])


def grasp_level(closures: np.ndarray, cfg: PenConfig) -> float:
    """Livello di presa dalle closure WEART di pollice, indice e medio normalizzate al contatto."""
    closures = np.asarray(closures, dtype=float)
    if closures.shape != (3,) or not np.isfinite(closures).all():
        raise ValueError("Servono tre closure WEART finite")
    return float(cfg.weights @ (closures / cfg.contact_closures))


def grasp_blend_factor(level: float, cfg: PenConfig) -> float:
    """0 = direct, 1 = posa di presa; transizione senza spigoli."""
    t = float(np.clip(
        (level - cfg.open_level) / (cfg.grasp_blend_full_level - cfg.open_level),
        0.0, 1.0,
    ))
    return t * t * (3.0 - 2.0 * t)


def pen_aperture_mm(level: float, cfg: PenConfig) -> float:
    """Distanza dei polpastrelli dalla superficie della penna; negativa quando stringono."""
    if level <= cfg.contact_level:
        closing = float(np.clip(
            (level - cfg.open_level) / (cfg.contact_level - cfg.open_level), 0.0, 1.0
        ))
        return cfg.max_aperture_mm * (1.0 - closing) ** cfg.aperture_exponent
    squeeze = min((level - cfg.contact_level) / (1.0 - cfg.contact_level), 1.0)
    return -cfg.squeeze_max_mm * squeeze


def load_pen_table(diameter_mm: float, path: Path = PEN_TABLE_PATH) -> np.ndarray:
    """Righe [apertura_mm, otto giunti] per diameter_mm, interpolando fra i diametri vicini."""
    table = np.loadtxt(path, delimiter=",", ndmin=2)
    if table.shape[1] != 2 + TABLE_JOINTS or not np.isfinite(table).all():
        raise ValueError(f"{path}: attese righe di {2 + TABLE_JOINTS} valori finiti")
    diameters, apertures = np.unique(table[:, 0]), np.unique(table[:, 1])
    if len(diameters) < 2 or len(apertures) < 2 or len(table) != len(diameters) * len(apertures):
        raise ValueError(f"{path}: attesa una griglia completa diametro x apertura")
    order = np.lexsort((table[:, 1], table[:, 0]))
    grid = table[order, 2:].reshape(len(diameters), len(apertures), TABLE_JOINTS)
    if np.any(grid < LOWER[:TABLE_JOINTS]) or np.any(grid > UPPER[:TABLE_JOINTS]):
        raise ValueError(f"{path}: giunti fuori dai limiti XHand")
    if not diameters[0] <= diameter_mm <= diameters[-1]:
        raise ValueError(
            f"pen_diameter_mm deve stare nella tabella: [{diameters[0]:.0f}, {diameters[-1]:.0f}] mm"
        )
    upper = min(int(np.searchsorted(diameters, diameter_mm, side="right")), len(diameters) - 1)
    weight = (diameter_mm - diameters[upper - 1]) / (diameters[upper] - diameters[upper - 1])
    joints = (1.0 - weight) * grid[upper - 1] + weight * grid[upper]
    return np.column_stack([apertures, joints])


def pen_target(
    direct_target: np.ndarray,
    aperture_mm: float,
    table: np.ndarray,
    *,
    joint_offsets_rad: np.ndarray,
    other_fingers_max_rad: float,
    blend: float = 1.0,
) -> np.ndarray:
    """Passa dalla posa direct alla posa di presa secondo blend."""
    direct = np.asarray(direct_target, dtype=float)
    if direct.shape != (12,) or not np.isfinite(direct).all():
        raise ValueError("direct_target deve contenere 12 valori finiti")
    if not np.isfinite(blend) or not 0.0 <= blend <= 1.0:
        raise ValueError("blend deve essere in [0, 1]")
    q = direct.copy()
    for joint in range(TABLE_JOINTS):
        q[joint] = np.interp(aperture_mm, table[:, 0], table[:, joint + 1])
    q[:TABLE_JOINTS] += joint_offsets_rad
    q[TABLE_JOINTS:] = np.minimum(q[TABLE_JOINTS:], other_fingers_max_rad)
    return np.clip(direct + blend * (q - direct), LOWER, UPPER)


class WeartXHandPenNode(WeartXHandDirectRetargetingNode):
    def __init__(self):
        # La tabella viene dall'URDF, non dalla mano reale: provare prima a
        # vuoto, con enable_hardware:=false, e poi abilitare l'hardware.
        super().__init__(
            default_enable_hardware=True,
            node_name="weart_xhand_pen_retargeter",
        )
        defaults = PenConfig()
        for name, value in vars(defaults).items():
            self.declare_parameter(name, value)
        self.config = PenConfig(
            **{name: float(self.get_parameter(name).value) for name in vars(defaults)}
        )
        # Correzioni per giunto se sulla mano reale la penna non e' stretta
        # bene: ordine q[0]..q[7], sommate a ogni posa della tabella.
        self.declare_parameter("pen_joint_offsets_rad", [0.0] * TABLE_JOINTS)
        self.joint_offsets_rad = np.asarray(
            self.get_parameter("pen_joint_offsets_rad").value, dtype=float
        )
        if self.joint_offsets_rad.shape != (TABLE_JOINTS,) or not np.isfinite(self.joint_offsets_rad).all():
            raise ValueError(f"pen_joint_offsets_rad deve contenere {TABLE_JOINTS} valori finiti")
        self.declare_parameter("voice_pen_calibrate_phrase", "calibra")
        self.calibrate_phrase = str(
            self.get_parameter("voice_pen_calibrate_phrase").value
        ).strip().lower()

        self.table = load_pen_table(self.config.pen_diameter_mm)
        if not (
            self.table[0, 0] <= -self.config.squeeze_max_mm
            and self.config.max_aperture_mm <= self.table[-1, 0]
        ):
            raise ValueError(
                "squeeze_max_mm e max_aperture_mm devono stare nella tabella: "
                f"[{self.table[0, 0]:.1f}, {self.table[-1, 0]:.1f}] mm"
            )

        self.aperture_pub = self.create_publisher(Float64, "/xhand/pen_aperture_mm", 10)
        self.blend_pub = self.create_publisher(Float64, "/xhand/pen_blend", 10)
        # Taratura: l'operatore tiene una penna con le tre dita e pubblica
        # qui, oppure pronuncia la frase sul topic del riconoscitore.
        self.create_subscription(Empty, "/xhand/pen_calibrate", self.calibrate_callback, 10)
        if self.calibrate_phrase:
            self.create_subscription(
                String,
                str(self.get_parameter("voice_tactile_reset_topic").value),
                self.voice_calibrate_callback,
                20,
            )
        self.get_logger().info(
            f"Pen profile: penna da {self.config.pen_diameter_mm:.1f} mm, contatto operatore a "
            "closure pollice/indice/medio "
            + "/".join(f"{value:.2f}" for value in self.config.contact_closures)
            + f"; apertura da {self.config.max_aperture_mm:.0f} a "
            f"-{self.config.squeeze_max_mm:.1f} mm. "
            f"Direct fino a livello {self.config.open_level:.2f}, presa completa a "
            f"{self.config.grasp_blend_full_level:.2f}. "
            f"Taratura: /xhand/pen_calibrate o voce '{self.calibrate_phrase}'."
        )

    def voice_calibrate_callback(self, msg: String) -> None:
        if self.calibrate_phrase in msg.data.strip().lower():
            self.calibrate_callback()

    def calibrate_callback(self, _msg: Empty | None = None) -> None:
        if not all(self.sample_is_fresh(finger) for finger in FINGERS):
            self.get_logger().warning("Taratura penna ignorata: dati WEART assenti o vecchi.")
            return
        closures = {finger: self.samples[finger].closure for finger in FINGERS}
        readings = "/".join(f"{value:.2f}" for value in closures.values())
        if min(closures.values()) < MIN_CALIBRATION_CLOSURE:
            self.get_logger().warning(
                f"Taratura penna ignorata: closure pollice/indice/medio {readings} "
                f"sotto {MIN_CALIBRATION_CLOSURE:.2f}. Tenere la penna con le tre dita."
            )
            return
        self.config = PenConfig(
            **{
                **vars(self.config),
                **{f"{finger}_contact_closure": value for finger, value in closures.items()},
            }
        )
        self.get_logger().info(
            f"Presa penna tarata: contatto a closure pollice/indice/medio {readings}. "
            "Per renderla permanente: "
            + " ".join(f"-p {finger}_contact_closure:={value:.2f}" for finger, value in closures.items())
        )

    def target_from_samples(self) -> np.ndarray:
        level = grasp_level(
            [self.samples[finger].closure for finger in FINGERS], self.config
        )
        blend = grasp_blend_factor(level, self.config)
        aperture_mm = pen_aperture_mm(level, self.config)
        aperture_msg = Float64()
        aperture_msg.data = aperture_mm
        self.aperture_pub.publish(aperture_msg)
        blend_msg = Float64()
        blend_msg.data = blend
        self.blend_pub.publish(blend_msg)
        return pen_target(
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
        node = WeartXHandPenNode()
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
