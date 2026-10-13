#!/usr/bin/env python3
"""WEART -> XHand: avvitare e svitare un tappo con pollice e indice.

Il gesto dell'operatore non viene copiato giunto per giunto: se ne ricavano
due intenzioni, e i sei giunti di pollice e indice (adduzioni comprese) vengono
letti da xhand_cap_twist_table.csv, calcolata per un tappo di diametro
cap_diameter_mm tenuto ai due capi di un diametro.

- Presa: le closure di pollice e indice danno un livello, come nel pinch. Sotto
  contact_level la XHand apre le dita attorno al tappo, sopra lo stringe. Una
  volta in presa la stretta resta al massimo raggiunto anche se le closure
  calano, come succede durante la torsione; si rilascia solo aprendo davvero
  le dita per release_hold_s. Sotto open_level pollice e indice lasciano la
  posa sul tappo e tornano al retargeter diretto: a dita aperte la XHand e'
  tutta aperta. Questo passaggio va fatto lontano dal tappo.
- Rotazione: un colpo fisso a ogni presa, che non dipende da come l'operatore
  muove le dita. A mano aperta la presa si prepara a un capo della corsa in
  tabella: pollice addotto verso il palmo e indice lontano dal medio. Dopo la
  presa ruota di stroke_deg nel verso che avvita e si ferma; al rilascio
  torna al capo di partenza. Avvitare e' quindi: stringere, aprire,
  ristringere. weart_xhand_cap_untwist_retargeter.py parte dal capo opposto
  (pollice all'esterno, indice contro il medio) e ruota nel verso che svita.
  Con follow_adduction la rotazione segue invece gli spostamenti
  dell'adduzione WEART del pollice, come nella prima versione.

Medio, anulare e mignolo seguono il retargeter diretto, con un limite di
flessione che li tiene lontani dal tappo. Filtro, limite di velocita', tattile
e modalita' LeRobot/replay sono ereditati. Avviare un solo retargeter.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import Empty, Float64, String

from weart_xhand_direct_retargeter import LOWER, UPPER, WeartXHandDirectRetargetingNode

CAP_TWIST_TABLE_PATH = Path(__file__).with_name("xhand_cap_twist_table.csv")
# Sotto questa closure una posa non e' una presa e non puo' fare da taratura.
MIN_CALIBRATION_CLOSURE = 0.15


@dataclass(frozen=True)
class CapTwistConfig:
    """Closure e livelli in [0, 1], lunghezze in millimetri, tempi in secondi."""

    # Closure WEART di pollice e indice quando l'operatore stringe il tappo.
    # Dipendono da mano e ditali: si tarano con /xhand/cap_calibrate.
    thumb_contact_closure: float = 0.50
    index_contact_closure: float = 0.40
    # Peso del pollice nel livello di presa; abbassarlo se la sua closure e' rumorosa.
    thumb_weight: float = 0.5

    # Livello 1 = presa dell'operatore. Da 0 a open_level la XHand passa dalla
    # mano aperta del retargeter diretto alla posa sul tappo, dove resta
    # all'apertura massima; a contact_level tocca il tappo ed entra in presa;
    # oltre, stringe.
    open_level: float = 0.15
    contact_level: float = 0.80
    # In presa i cali di closure non allentano: si rilascia solo restando
    # sotto release_level per release_hold_s.
    release_level: float = 0.45
    release_hold_s: float = 0.0
    # Distanza aggiunta fra i polpastrelli a mano aperta, rispetto al tappo.
    max_opening_mm: float = 30.0
    # Compenetrazione comandata a livello 1: determina la forza di presa.
    squeeze_max_mm: float = 4.0

    # Spostamento dell'adduzione WEART del pollice, su [0, 1], che copre
    # l'intera corsa di rotazione. Piu' piccolo = rotazione piu' sensibile.
    twist_adduction_span: float = 0.35

    # Oltre, le altre dita si avvicinano al tappo.
    other_fingers_max_rad: float = 0.6

    def __post_init__(self) -> None:
        if not np.isfinite(tuple(vars(self).values())).all():
            raise ValueError("Tutti i parametri del tappo devono essere finiti")
        for name in ("thumb_contact_closure", "index_contact_closure"):
            if not MIN_CALIBRATION_CLOSURE <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} deve essere in [{MIN_CALIBRATION_CLOSURE}, 1]")
        if not 0.0 <= self.thumb_weight <= 1.0:
            raise ValueError("thumb_weight deve essere in [0, 1]")
        if not 0.0 <= self.open_level < self.contact_level < 1.0:
            raise ValueError("Serve 0 <= open_level < contact_level < 1")
        if not 0.0 <= self.release_level < self.contact_level:
            raise ValueError("Serve 0 <= release_level < contact_level")
        if self.release_hold_s < 0.0:
            raise ValueError("release_hold_s non puo' essere negativo")
        if self.max_opening_mm <= 0.0 or self.squeeze_max_mm < 0.0:
            raise ValueError("max_opening_mm deve essere positivo, squeeze_max_mm non negativo")
        if self.twist_adduction_span <= 0.0:
            raise ValueError("twist_adduction_span deve essere positivo")
        if not 0.0 <= self.other_fingers_max_rad <= UPPER[6]:
            raise ValueError(f"other_fingers_max_rad deve essere in [0, {UPPER[6]}]")


def grip_level(thumb_closure: float, index_closure: float, cfg: CapTwistConfig) -> float:
    """Media pesata delle closure, ciascuna rapportata a quella di presa."""
    if not np.isfinite([thumb_closure, index_closure]).all():
        raise ValueError("Le closure WEART devono essere finite")
    return (
        cfg.thumb_weight * thumb_closure / cfg.thumb_contact_closure
        + (1.0 - cfg.thumb_weight) * index_closure / cfg.index_contact_closure
    )


@dataclass(frozen=True)
class StrokeConfig:
    """Colpo di rotazione a ogni presa: gradi e secondi."""

    # Rotazione del tappo per presa, a partire da un capo della corsa in tabella.
    stroke_deg: float = 20.0
    # Dita ferme dopo la presa, durata del colpo, dita ferme dopo il
    # rilascio, durata del ritorno al capo di partenza.
    grip_settle_s: float = 0.20
    stroke_time_s: float = 0.50
    release_settle_s: float = 0.30
    rewind_time_s: float = 0.30

    def __post_init__(self) -> None:
        if not np.isfinite(tuple(vars(self).values())).all():
            raise ValueError("Tutti i parametri del colpo devono essere finiti")
        if self.stroke_deg <= 0.0:
            raise ValueError("stroke_deg deve essere positivo")
        if min(self.grip_settle_s, self.release_settle_s) < 0.0:
            raise ValueError("grip_settle_s e release_settle_s non possono essere negativi")
        if min(self.stroke_time_s, self.rewind_time_s) <= 0.0:
            raise ValueError("stroke_time_s e rewind_time_s devono essere positivi")


def stroke_twist(
    twist: float,
    gripping: bool,
    phase_elapsed_s: float,
    step_s: float,
    cfg: StrokeConfig,
    *,
    start: float,
    end: float,
) -> float:
    """Frazione di corsa dopo step_s, a phase_elapsed_s dall'inizio della fase.

    In presa va da start a end, a mano aperta torna a start.
    """
    settle_s, travel_s, goal = (
        (cfg.grip_settle_s, cfg.stroke_time_s, end)
        if gripping
        else (cfg.release_settle_s, cfg.rewind_time_s, start)
    )
    if phase_elapsed_s < settle_s:
        return twist
    step = abs(end - start) * step_s / travel_s
    return twist + float(np.clip(goal - twist, -step, step))


class GripLatch:
    """Dal livello di presa all'apertura comandata, con tenuta della stretta."""

    def __init__(self) -> None:
        self.gripping = False
        self.held_level = 0.0
        self.below_release_since: float | None = None

    def opening_mm(self, level: float, now_s: float, cfg: CapTwistConfig) -> float:
        """Distanza oltre il diametro del tappo; negativa quando stringe."""
        if self.gripping:
            if level > cfg.release_level:
                self.below_release_since = None
            elif self.below_release_since is None:
                self.below_release_since = now_s
            elif now_s - self.below_release_since >= cfg.release_hold_s:
                self.gripping = False
        elif level >= cfg.contact_level:
            self.gripping = True
            self.held_level = level
            self.below_release_since = None

        if not self.gripping:
            closing = float(np.clip(
                (level - cfg.open_level) / (cfg.contact_level - cfg.open_level), 0.0, 1.0
            ))
            return cfg.max_opening_mm * (1.0 - closing)
        self.held_level = max(self.held_level, level)
        squeeze = min((self.held_level - cfg.contact_level) / (1.0 - cfg.contact_level), 1.0)
        return -cfg.squeeze_max_mm * squeeze


@dataclass(frozen=True)
class CapTwistTable:
    """Griglia regolare: poses[tappo, apertura, passo] = [rotazione_gradi, 6 giunti]."""

    cap_diameters_mm: np.ndarray
    openings_mm: np.ndarray
    poses: np.ndarray

    def for_cap(self, cap_diameter_mm: float) -> np.ndarray:
        """Interpola fra i due diametri vicini: poses[apertura, passo]."""
        caps = self.cap_diameters_mm
        if not caps[0] <= cap_diameter_mm <= caps[-1]:
            raise ValueError(
                f"cap_diameter_mm deve essere in [{caps[0]:.0f}, {caps[-1]:.0f}] mm"
            )
        upper = int(np.clip(np.searchsorted(caps, cap_diameter_mm), 1, len(caps) - 1))
        weight = (cap_diameter_mm - caps[upper - 1]) / (caps[upper] - caps[upper - 1])
        return (1.0 - weight) * self.poses[upper - 1] + weight * self.poses[upper]


def load_cap_twist_table(path: Path = CAP_TWIST_TABLE_PATH) -> CapTwistTable:
    """Righe [tappo_mm, apertura_mm, rotazione_gradi, sei giunti pollice/indice]."""
    rows = np.loadtxt(path, delimiter=",", ndmin=2)
    if rows.shape[1] != 9 or not np.isfinite(rows).all():
        raise ValueError(f"{path}: attese righe di 9 valori finiti")
    caps, openings = np.unique(rows[:, 0]), np.unique(rows[:, 1])
    steps, remainder = divmod(len(rows), len(caps) * len(openings))
    if len(caps) < 2 or len(openings) < 2 or steps < 2 or remainder:
        raise ValueError(f"{path}: la griglia tappo/apertura/rotazione non e' regolare")
    grid = rows.reshape(len(caps), len(openings), steps, 9)
    if not (
        np.all(grid[..., 0] == caps[:, None, None])
        and np.all(grid[..., 1] == openings[None, :, None])
        and np.all(np.diff(grid[..., 2], axis=2) > 0.0)
    ):
        raise ValueError(f"{path}: righe non ordinate per tappo, apertura, rotazione")
    if np.any(grid[..., 3:] < LOWER[:6]) or np.any(grid[..., 3:] > UPPER[:6]):
        raise ValueError(f"{path}: giunti fuori dai limiti XHand")
    return CapTwistTable(caps, openings, grid[..., 2:])


def cap_twist_pose(
    cap_poses: np.ndarray, openings_mm: np.ndarray, opening_mm: float, twist: float
) -> np.ndarray:
    """[rotazione_gradi, 6 giunti] a una data apertura e frazione di corsa in [0, 1]."""
    steps = cap_poses.shape[1]
    position = float(np.clip(twist, 0.0, 1.0)) * (steps - 1)
    step = min(int(position), steps - 2)
    along_twist = (
        (1.0 - (position - step)) * cap_poses[:, step]
        + (position - step) * cap_poses[:, step + 1]
    )
    return np.array([
        np.interp(opening_mm, openings_mm, along_twist[:, column])
        for column in range(along_twist.shape[1])
    ])


def open_hand_blend(level: float, gripping: bool, cfg: CapTwistConfig) -> float:
    """Quanto pollice e indice seguono il retargeter diretto: 1 a livello 0, 0 da open_level."""
    if gripping or cfg.open_level <= 0.0:
        return 0.0
    return float(np.clip(1.0 - level / cfg.open_level, 0.0, 1.0))


def cap_twist_target(
    direct_target: np.ndarray,
    joints: np.ndarray,
    *,
    joint_offsets_rad: np.ndarray,
    other_fingers_max_rad: float,
    open_hand: float = 0.0,
) -> np.ndarray:
    """Porta q[0:6] sulla posa sul tappo, salvo la quota open_hand, e limita le altre dita."""
    q = np.asarray(direct_target, dtype=float).copy()
    if q.shape != (12,) or not np.isfinite(q).all():
        raise ValueError("direct_target deve contenere 12 valori finiti")
    q[:6] = open_hand * q[:6] + (1.0 - open_hand) * (joints + joint_offsets_rad)
    q[6:] = np.minimum(q[6:], other_fingers_max_rad)
    return np.clip(q, LOWER, UPPER)


class WeartXHandCapTwistNode(WeartXHandDirectRetargetingNode):
    def __init__(
        self,
        *,
        defaults: CapTwistConfig | None = None,
        node_name: str = "weart_xhand_cap_twist_retargeter",
        unscrew: bool = False,
    ):
        # La tabella viene dall'URDF, non dalla mano reale: si parte senza
        # comandare i motori e si abilita l'hardware dopo la prova a vuoto.
        super().__init__(
            default_enable_hardware=True,
            node_name=node_name,
        )
        defaults = defaults or CapTwistConfig()
        for name, value in vars(defaults).items():
            self.declare_parameter(name, value)
        self.config = CapTwistConfig(
            **{name: float(self.get_parameter(name).value) for name in vars(defaults)}
        )
        # Correzioni per giunto se sulla mano reale i polpastrelli non stanno
        # sul tappo: ordine q[0]..q[5], sommate a ogni posa della tabella.
        self.declare_parameter("cap_joint_offsets_rad", [0.0] * 6)
        self.joint_offsets_rad = np.asarray(
            self.get_parameter("cap_joint_offsets_rad").value, dtype=float
        )
        if self.joint_offsets_rad.shape != (6,) or not np.isfinite(self.joint_offsets_rad).all():
            raise ValueError("cap_joint_offsets_rad deve contenere 6 valori finiti")
        # Se sulla mano reale il verso risulta opposto a quello voluto.
        self.declare_parameter("invert_twist", False)
        self.twist_sign = -1.0 if self.get_parameter("invert_twist").value else 1.0
        stroke_defaults = StrokeConfig()
        for name, value in vars(stroke_defaults).items():
            self.declare_parameter(name, value)
        self.stroke = StrokeConfig(
            **{name: float(self.get_parameter(name).value) for name in vars(stroke_defaults)}
        )
        # true = la rotazione segue l'adduzione WEART del pollice invece di
        # fare un colpo fisso a ogni presa.
        self.declare_parameter("follow_adduction", False)
        self.follow_adduction = bool(self.get_parameter("follow_adduction").value)
        self.declare_parameter("voice_cap_calibrate_phrase", "calibra")
        self.calibrate_phrase = str(
            self.get_parameter("voice_cap_calibrate_phrase").value
        ).strip().lower()

        self.table = load_cap_twist_table()
        if not (
            self.table.openings_mm[0] <= -self.config.squeeze_max_mm
            and self.config.max_opening_mm <= self.table.openings_mm[-1]
        ):
            raise ValueError(
                "squeeze_max_mm e max_opening_mm devono stare nella tabella: "
                f"[{self.table.openings_mm[0]:.1f}, {self.table.openings_mm[-1]:.1f}] mm"
            )
        # Modificabile anche a nodo avviato: ros2 param set <nodo> cap_diameter_mm 30.0
        self.declare_parameter("cap_diameter_mm", 90.0)
        self.cap_poses = self.table.for_cap(float(self.get_parameter("cap_diameter_mm").value))
        self.add_on_set_parameters_callback(self.parameters_callback)

        # Registro di ogni ciclo, per capire sulla mano reale cosa e' stato
        # comandato: stringa vuota per disattivarlo.
        self.declare_parameter(
            "cap_trace_path", f"/tmp/{node_name}_{datetime.now():%Y%m%d_%H%M%S}.csv"
        )
        trace_path = str(self.get_parameter("cap_trace_path").value)
        self.trace_file = open(trace_path, "w", buffering=1) if trace_path else None
        if self.trace_file is not None:
            self.trace_file.write(
                "t_s,thumb_closure,index_closure,thumb_adduction,level,gripping,"
                "opening_mm,twist,twist_deg,q0,q1,q2,q3,q4,q5,"
                "thumb_opening_mm,index_opening_mm,thumb_force_n,index_force_n\n"
            )
            self.get_logger().info(f"Registro dei comandi in {trace_path}")

        self.latch = GripLatch()
        # Forza di contatto di pollice e indice, per le varianti che la usano.
        self.contact_forces_n = (0.0, 0.0)
        # Frazione della corsa in tabella. A 0 il pollice e' addotto verso il
        # palmo e l'indice lontano dal medio; a 1 il pollice e' all'esterno e
        # l'indice contro il medio. Crescendo avvita. Il colpo che svita parte
        # da 1, quello che avvita da 0.
        self.stroke_start = 1.0 if unscrew != (self.twist_sign < 0.0) else 0.0
        self.twist = 0.5 if self.follow_adduction else self.stroke_start
        self.last_adduction: float | None = None
        self.was_gripping = False
        self.grip_start_s = 0.0
        self.phase_start_s: float | None = None
        self.last_step_s: float | None = None
        self.step_s = 0.0

        self.phase_pub = self.create_publisher(String, "/xhand/cap_phase", 10)
        self.opening_pub = self.create_publisher(Float64, "/xhand/cap_opening_mm", 10)
        self.twist_pub = self.create_publisher(Float64, "/xhand/cap_twist_deg", 10)
        # Taratura: l'operatore stringe un tappo come quello da svitare e
        # pubblica qui, oppure pronuncia la frase sul topic del riconoscitore.
        self.create_subscription(Empty, "/xhand/cap_calibrate", self.calibrate_callback, 10)
        if self.calibrate_phrase:
            self.create_subscription(
                String,
                str(self.get_parameter("voice_tactile_reset_topic").value),
                self.voice_calibrate_callback,
                20,
            )
        twist_deg = self.cap_poses[0, :, 0]
        self.get_logger().info(
            f"Cap twist profile: tappo da {self.get_parameter('cap_diameter_mm').value:.0f} mm, "
            f"corsa {twist_deg[-1] - twist_deg[0]:.0f} gradi; presa a closure pollice "
            f"{self.config.thumb_contact_closure:.2f} / indice "
            f"{self.config.index_contact_closure:.2f}. "
            f"Taratura: /xhand/cap_calibrate o voce '{self.calibrate_phrase}'."
        )

    def parameters_callback(self, parameters) -> SetParametersResult:
        for parameter in parameters:
            if parameter.name != "cap_diameter_mm":
                continue
            try:
                self.cap_poses = self.table.for_cap(float(parameter.value))
            except (TypeError, ValueError) as error:
                return SetParametersResult(successful=False, reason=str(error))
            twist_deg = self.cap_poses[0, :, 0]
            self.get_logger().info(
                f"Tappo da {float(parameter.value):.0f} mm, "
                f"corsa {twist_deg[-1] - twist_deg[0]:.0f} gradi."
            )
        return SetParametersResult(successful=True)

    def voice_calibrate_callback(self, msg: String) -> None:
        if self.calibrate_phrase in msg.data.strip().lower():
            self.calibrate_callback()

    def calibrate_callback(self, _msg: Empty | None = None) -> None:
        if not (self.sample_is_fresh("thumb") and self.sample_is_fresh("index")):
            self.get_logger().warning("Taratura tappo ignorata: dati WEART assenti o vecchi.")
            return
        thumb = self.samples["thumb"].closure
        index = self.samples["index"].closure
        if min(thumb, index) < MIN_CALIBRATION_CLOSURE:
            self.get_logger().warning(
                f"Taratura tappo ignorata: closure pollice {thumb:.2f} / indice {index:.2f} "
                f"sotto {MIN_CALIBRATION_CLOSURE:.2f}. Stringere il tappo con le due dita."
            )
            return
        self.config = CapTwistConfig(
            **{
                **vars(self.config),
                "thumb_contact_closure": thumb,
                "index_contact_closure": index,
            }
        )
        self.get_logger().info(
            f"Presa tarata a closure pollice {thumb:.2f} / indice {index:.2f}. "
            "Per renderla permanente: -p thumb_contact_closure:="
            f"{thumb:.2f} -p index_contact_closure:={index:.2f}"
        )

    def grip_is_firm(self) -> bool:
        """Il colpo parte solo da qui in poi; le varianti possono aspettare il contatto."""
        return True

    def update_twist(self, adduction: float) -> None:
        """Aggiorna self.twist, la frazione di corsa; self.latch e' gia' aggiornato."""
        if self.follow_adduction:
            # Con il retargeter diretto l'adduzione che cala porta il pollice
            # XHand nel verso che qui svita: l'operatore ritrova lo stesso verso.
            if self.last_adduction is not None:
                self.twist = float(np.clip(
                    self.twist
                    + self.twist_sign
                    * (adduction - self.last_adduction)
                    / self.config.twist_adduction_span,
                    0.0,
                    1.0,
                ))
            self.last_adduction = adduction
            return

        now_s = self.now_s()
        gripping = self.latch.gripping
        if self.phase_start_s is None or gripping != self.was_gripping:
            self.phase_start_s = self.grip_start_s = now_s
            self.was_gripping = gripping
        if gripping and self.twist == self.stroke_start and not self.grip_is_firm():
            self.phase_start_s = now_s
        twist_deg = self.cap_poses[0, :, 0]
        fraction = min(self.stroke.stroke_deg / (twist_deg[-1] - twist_deg[0]), 1.0)
        self.twist = stroke_twist(
            self.twist,
            gripping,
            now_s - self.phase_start_s,
            self.step_s,
            self.stroke,
            start=self.stroke_start,
            end=self.stroke_start + (fraction if self.stroke_start == 0.0 else -fraction),
        )

    def finger_openings_mm(self, opening_mm: float) -> tuple[float, float]:
        """Apertura di pollice e indice; diverse fra loro per un tappo fuori centro."""
        return opening_mm, opening_mm

    def target_from_samples(self) -> np.ndarray:
        thumb = self.samples["thumb"]
        level = grip_level(thumb.closure, self.samples["index"].closure, self.config)
        now_s = self.now_s()
        self.step_s = 0.0 if self.last_step_s is None else now_s - self.last_step_s
        self.last_step_s = now_s
        opening_mm = self.latch.opening_mm(level, now_s, self.config)
        thumb_opening_mm, index_opening_mm = self.finger_openings_mm(opening_mm)
        self.update_twist(thumb.adduction)
        # In tabella pollice e indice sono risolti separatamente: ognuno puo'
        # leggere la propria riga di apertura.
        pose = cap_twist_pose(
            self.cap_poses, self.table.openings_mm, thumb_opening_mm, self.twist
        )
        if index_opening_mm != thumb_opening_mm:
            pose[4:] = cap_twist_pose(
                self.cap_poses, self.table.openings_mm, index_opening_mm, self.twist
            )[4:]

        phase_msg = String()
        phase_msg.data = "grip" if self.latch.gripping else "open"
        self.phase_pub.publish(phase_msg)
        opening_msg = Float64()
        opening_msg.data = opening_mm
        self.opening_pub.publish(opening_msg)
        twist_msg = Float64()
        twist_msg.data = float(pose[0])
        self.twist_pub.publish(twist_msg)
        target = cap_twist_target(
            super().target_from_samples(),
            pose[1:],
            joint_offsets_rad=self.joint_offsets_rad,
            other_fingers_max_rad=self.config.other_fingers_max_rad,
            open_hand=open_hand_blend(level, self.latch.gripping, self.config),
        )
        if self.trace_file is not None:
            values = [
                self.now_s(), thumb.closure, self.samples["index"].closure, thumb.adduction,
                level, float(self.latch.gripping), opening_mm, self.twist, pose[0], *target[:6],
                thumb_opening_mm, index_opening_mm, *self.contact_forces_n,
            ]
            self.trace_file.write(",".join(f"{value:.4f}" for value in values) + "\n")
        return target

    def destroy_node(self):
        if self.trace_file is not None:
            self.trace_file.close()
            self.trace_file = None
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = WeartXHandCapTwistNode()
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
