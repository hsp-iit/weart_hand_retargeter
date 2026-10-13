#!/usr/bin/env python3
"""Genera xhand_cap_twist_table.csv: tappo, apertura e rotazione -> giunti pollice/indice.

Non serve a runtime: il retargeter legge solo il CSV. Va rilanciato se cambia
l'URDF o la presa desiderata:

    pixi run python teleoperation/xhand/generate_xhand_cap_twist_table.py \
        /percorso/Xhand-urdf/xhand_right/urdf/xhand_right.urdf

Il tappo e' un cilindro con asse fisso nel frame della base della mano; i
polpastrelli, approssimati con le stesse sfere del pinch, lo toccano ai due
capi di un diametro. Ruotare il tappo significa ruotare quel diametro attorno
all'asse: per ogni diametro del tappo, apertura e angolo si risolve la
cinematica inversa in posizione delle due dita (tre giunti ciascuna). Le
aperture negative sono compenetrazioni comandate, cioe' forza di presa.

L'indice ha solo 10 gradi di adduzione per lato e li usa sia per ruotare sia
per staccarsi dal tappo: aprendo si allontana quindi al massimo di
INDEX_OPENING_MAX_MM e il resto dell'apertura lo fa il pollice. L'asse e il
centro sono stati scelti cercando la corsa angolare piu' ampia in cui la presa
e' sui polpastrelli e il rilascio resta possibile a ogni angolo.
Angoli positivi attorno a CAP_AXIS avvitano, negativi svitano.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

try:
    import coal as fcl
except ImportError:
    import hppfcl as fcl

# Ordine XHand dei sei giunti in tabella e relativi nomi nell'URDF.
JOINTS = (
    "right_hand_thumb_bend_joint",
    "right_hand_thumb_rota_joint1",
    "right_hand_thumb_rota_joint2",
    "right_hand_index_bend_joint",
    "right_hand_index_joint1",
    "right_hand_index_joint2",
)
# Stesse sfere-polpastrello di generate_xhand_pinch_table.py.
INDEX_CENTER, INDEX_RADIUS = np.array([0.0015, 0.0, 0.034]), 0.0075
THUMB_CENTER, THUMB_RADIUS = np.array([0.0, 0.040, 0.0005]), 0.0075

# Presa nel frame della base della mano [m]: asse del tappo orientato dalla
# mano verso la bottiglia, direzione pollice -> indice ad angolo zero e centro
# del tappo da 50 mm all'altezza dei polpastrelli.
CAP_AXIS = np.array([0.6114, 0.5221, 0.5946])
GRIP_DIRECTION = np.array([-0.1828, -0.6378, 0.7482])
CAP_CENTER_50MM = np.array([0.0623, 0.0490, 0.1252])
# Spostamento del centro per metro di diametro in meno, lungo la direzione di
# presa e lungo la tangente: conserva la corsa anche sui tappi piccoli. Sopra
# i 50 mm serve una legge diversa, altrimenti la corsa si dimezza a 90 mm.
CENTER_SHIFT_SMALL = (0.25, 0.30)
CENTER_SHIFT_LARGE = (0.40, 0.10)

CAP_DIAMETERS_MM = np.arange(20.0, 100.1, 5.0)
# Sotto -6 mm non e' piu' forza di presa: sono le righe che servono a un dito
# per raggiungere un tappo fuori centro mentre l'altro si ferma prima.
OPENINGS_MM = np.array([-24.0, -18.0, -12.0, -6.0, -3.0, 0.0, 5.0, 10.0, 20.0, 30.0])
# I polpastrelli non si avvicinano fra loro piu' di cosi', neanche a vuoto.
MIN_PAD_GAP_M = 0.010
INDEX_OPENING_MAX_MM = 8.0
TWIST_STEPS = 11
# Un angolo e' valido se a contatto l'errore di posizione resta sotto
# MAX_IK_ERROR_MM e la normale di entrambi i polpastrelli punta al tappo almeno
# di MIN_PAD_FACING. Sulle mesh, inoltre: le falangi distali non entrano nel
# tappo oltre MAX_PAD_PENETRATION_MM, all'apertura massima se ne staccano di
# MIN_OPEN_CLEARANCE_MM e il resto della mano ne dista MIN_HAND_CLEARANCE_MM.
MAX_IK_ERROR_MM = 0.5
MIN_PAD_FACING = 0.45
MAX_PAD_PENETRATION_MM = 1.5
MIN_OPEN_CLEARANCE_MM = 5.0
MIN_HAND_CLEARANCE_MM = 2.0
# Solo per la verifica sulle mesh: altezza del tappo, corpo della bottiglia
# (largo almeno quanto il tappo) e flessione delle altre dita (il default other_fingers_max_rad del retargeter).
CAP_HEIGHT_M = 0.016
BOTTLE_RADIUS_M, BOTTLE_LENGTH_M, BOTTLE_START_M = 0.040, 0.120, 0.038
OTHER_FINGERS_RAD = 0.6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("urdf", type=Path, help="xhand_right.urdf")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("xhand_cap_twist_table.csv")
    )
    args = parser.parse_args()

    urdf = str(args.urdf)
    model = pin.buildModelFromUrdf(urdf)
    data = model.createData()
    index_frame = model.getFrameId("right_hand_index_rota_link2")
    thumb_frame = model.getFrameId("right_hand_thumb_rota_link2")
    q_index = [model.idx_qs[model.getJointId(name)] for name in JOINTS]
    lower = model.lowerPositionLimit[q_index]
    upper = model.upperPositionLimit[q_index]

    grip = GRIP_DIRECTION / np.linalg.norm(GRIP_DIRECTION)
    axis = CAP_AXIS - (CAP_AXIS @ grip) * grip
    axis /= np.linalg.norm(axis)
    tangent = np.cross(axis, grip)

    def tips(x):
        q = np.zeros(model.nq)
        q[q_index] = x
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        index, thumb = data.oMf[index_frame], data.oMf[thumb_frame]
        return (
            thumb.act(THUMB_CENTER), thumb.rotation[:, 2].copy(),
            index.act(INDEX_CENTER), index.rotation[:, 0].copy(),
        )

    def solve(cap_m, opening_m, twist_deg, start):
        """Giunti, errore di posizione [mm] e peggior orientamento dei polpastrelli."""
        shift_grip, shift_tangent = CENTER_SHIFT_SMALL if cap_m <= 0.050 else CENTER_SHIFT_LARGE
        center = CAP_CENTER_50MM + (0.050 - cap_m) * (shift_grip * grip + shift_tangent * tangent)
        u = Rotation.from_rotvec(axis * np.radians(twist_deg)).as_matrix() @ grip
        opening_m = max(opening_m, MIN_PAD_GAP_M - cap_m)
        index_opening_m = min(opening_m / 2.0, INDEX_OPENING_MAX_MM * 1e-3)
        thumb_target = center - (cap_m / 2.0 + THUMB_RADIUS + opening_m - index_opening_m) * u
        index_target = center + (cap_m / 2.0 + INDEX_RADIUS + index_opening_m) * u

        def residual(x):
            ct, _, ci, _ = tips(x)
            return np.concatenate([
                (ct - thumb_target) * 1000.0,
                (ci - index_target) * 1000.0,
                # Fuori dallo spazio raggiungibile resta vicino alla posa di partenza.
                (x - start) * 0.02,
            ])

        x = least_squares(residual, start, bounds=(lower, upper), xtol=1e-6, ftol=1e-6).x
        ct, thumb_normal, ci, index_normal = tips(x)
        error_mm = 1e3 * max(
            np.linalg.norm(ct - thumb_target), np.linalg.norm(ci - index_target)
        )
        return x, error_mm, min(u @ thumb_normal, -u @ index_normal), center

    # Verifica sulle mesh: il tappo e la bottiglia contro la mano.
    geometry = pin.buildGeomFromUrdf(
        model, urdf, pin.GeometryType.COLLISION,
        package_dirs=[str(args.urdf.resolve().parents[2])],
    )
    x_axis = np.cross(axis, [0.0, 1.0, 0.0])
    x_axis /= np.linalg.norm(x_axis)
    cap_rotation = np.column_stack([x_axis, np.cross(axis, x_axis), axis])
    other_joints = [
        index for index in range(model.nq) if index not in q_index
    ]

    def clearances(x, cap_m, center):
        """Distanze [mm]: tappo-polpastrelli, tappo-resto della mano, bottiglia-mano."""
        q = np.zeros(model.nq)
        q[other_joints] = OTHER_FINGERS_RAD
        q[q_index] = x
        pin.forwardKinematics(model, data, q)
        geometry_data = pin.GeometryData(geometry)
        pin.updateGeometryPlacements(model, data, geometry, geometry_data)
        cap = fcl.Cylinder(cap_m / 2.0, CAP_HEIGHT_M), fcl.Transform3s(cap_rotation, center)
        bottle = (
            fcl.Cylinder(max(BOTTLE_RADIUS_M, cap_m / 2.0), BOTTLE_LENGTH_M),
            fcl.Transform3s(cap_rotation, center + axis * (BOTTLE_START_M + BOTTLE_LENGTH_M / 2.0)),
        )
        tip_mm, hand_mm, bottle_mm = np.inf, np.inf, np.inf
        for obj, placement in zip(geometry.geometryObjects, geometry_data.oMg):
            transform = fcl.Transform3s(placement.rotation, placement.translation)

            def distance_mm(shape):
                return 1e3 * fcl.distance(
                    obj.geometry, transform, *shape, fcl.DistanceRequest(), fcl.DistanceResult()
                )

            gripping = ("thumb" in obj.name or "index" in obj.name) and any(
                part in obj.name for part in ("rota_link2", "rota_tip", "rotaback_link2")
            )
            if gripping:
                tip_mm = min(tip_mm, distance_mm(cap))
            else:
                hand_mm = min(hand_mm, distance_mm(cap))
            bottle_mm = min(bottle_mm, distance_mm(bottle))
        return tip_mm, hand_mm, bottle_mm

    # Posa di partenza della presa da 50 mm ad angolo zero.
    seed = np.array([0.50, 0.68, 0.92, 0.03, 0.32, 1.54])
    rows = []
    print(
        "tappo_mm  corsa_gradi      polpastrelli_min  presa_mesh_mm  aperto_mesh_mm"
        "  tappo_mano_mm  bottiglia_mano_mm  passo_max_rad"
    )
    for cap_mm in CAP_DIAMETERS_MM:
        cap_m = cap_mm * 1e-3
        # Corsa valida a contatto: si allarga un grado alla volta dai due lati.
        valid = {}
        for direction in (1, -1):
            x = seed
            for twist_deg in range(0, direction * 91, direction):
                x, error_mm, facing, center = solve(cap_m, 0.0, twist_deg, x)
                if error_mm > MAX_IK_ERROR_MM or facing < MIN_PAD_FACING:
                    break
                tip_mm, hand_mm, _ = clearances(x, cap_m, center)
                x_open = solve(cap_m, OPENINGS_MM[-1] * 1e-3, twist_deg, x)[0]
                open_tip_mm, open_hand_mm, _ = clearances(x_open, cap_m, center)
                if (
                    tip_mm < -MAX_PAD_PENETRATION_MM
                    or open_tip_mm < MIN_OPEN_CLEARANCE_MM
                    or min(hand_mm, open_hand_mm) < MIN_HAND_CLEARANCE_MM
                ):
                    break
                valid[twist_deg] = (x, facing)
        if len(valid) < 2:
            raise RuntimeError(f"Tappo da {cap_mm:.0f} mm: nessuna corsa valida")
        seed = valid[0][0]
        twists = np.linspace(min(valid), max(valid), TWIST_STEPS)

        cap_rows = np.empty((len(OPENINGS_MM), TWIST_STEPS, 6))
        contact = int(np.flatnonzero(OPENINGS_MM == 0.0)[0])
        grip_mesh, open_mesh, hand_mesh, bottle_mesh = [], [], np.inf, np.inf
        for k, twist_deg in enumerate(twists):
            start = valid[int(round(twist_deg))][0]
            # Dal contatto verso le due estremita', partendo dalla riga vicina.
            for order in (range(contact, len(OPENINGS_MM)), range(contact - 1, -1, -1)):
                x = start
                for j in order:
                    x, _, _, center = solve(cap_m, OPENINGS_MM[j] * 1e-3, twist_deg, x)
                    cap_rows[j, k] = x
                    tip_mm, hand_mm, bottle_mm = clearances(x, cap_m, center)
                    hand_mesh, bottle_mesh = min(hand_mesh, hand_mm), min(bottle_mesh, bottle_mm)
                    if j == contact:
                        grip_mesh.append(tip_mm)
                    elif j == len(OPENINGS_MM) - 1:
                        open_mesh.append(tip_mm)
        for j, opening_mm in enumerate(OPENINGS_MM):
            for k, twist_deg in enumerate(twists):
                rows.append([cap_mm, opening_mm, twist_deg, *cap_rows[j, k]])
        print(
            f"{cap_mm:8.0f}  {twists[0]:+5.0f} .. {twists[-1]:+4.0f}  "
            f"{min(facing for _, facing in valid.values()):16.2f}  "
            f"{min(grip_mesh):+5.1f} {max(grip_mesh):+5.1f}  {min(open_mesh):14.1f}  "
            f"{hand_mesh:13.1f}  {bottle_mesh:17.1f}  "
            f"{np.abs(np.diff(cap_rows, axis=1)).max():13.2f}"
        )

    np.savetxt(
        args.output,
        np.array(rows),
        fmt="%.4f",
        delimiter=",",
        header=(
            "Generato da generate_xhand_cap_twist_table.py; non modificare a mano.\n"
            "tappo_mm,apertura_mm,rotazione_gradi," + ",".join(JOINTS)
        ),
    )
    print(f"Scritte {len(rows)} righe in {args.output}")


if __name__ == "__main__":
    main()
