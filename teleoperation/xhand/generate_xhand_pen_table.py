#!/usr/bin/env python3
"""Genera xhand_pen_table.csv: diametro e apertura -> giunti pollice/indice/medio XHand.

Non serve a runtime: il retargeter legge solo il CSV. Va rilanciato se cambia
l'URDF o la presa desiderata:

    pixi run python teleoperation/xhand/generate_xhand_pen_table.py \
        teleoperation/xhand/xhand_right/xhand_right.urdf

Presa a tripode: penna o pennarello sono un cilindro che pollice, indice e
medio toccano con i polpastrelli, approssimati con le stesse sfere del pinch.
Per ogni diametro la posa chiusa sceglie insieme giunti e posa del cilindro:
le normali dei tre polpastrelli puntano all'asse e la loro somma e' nulla,
cosi' tre forze uguali si bilanciano e il cilindro non scappa da nessun lato.
Aprendo, ogni polpastrello si allontana dall'asse lungo la propria normale
con l'asse fermo; il medio ha due soli giunti e insegue solo la distanza
dall'asse. Le aperture negative sono compenetrazioni comandate, cioe' forza
di presa. Ogni riga e' verificata sulle mesh di collisione dell'URDF.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares

try:
    import coal as fcl
except ImportError:
    import hppfcl as fcl

# Ordine XHand degli otto giunti in tabella e relativi nomi nell'URDF.
JOINTS = (
    "right_hand_thumb_bend_joint",
    "right_hand_thumb_rota_joint1",
    "right_hand_thumb_rota_joint2",
    "right_hand_index_bend_joint",
    "right_hand_index_joint1",
    "right_hand_index_joint2",
    "right_hand_mid_joint1",
    "right_hand_mid_joint2",
)
# Stesse sfere-polpastrello di generate_xhand_pinch_table.py; la falange
# distale del medio ha la stessa mesh di quella dell'indice. Normale del
# polpastrello: +z per il pollice, +x per indice e medio.
THUMB_CENTER, INDEX_CENTER, PAD_RADIUS = (
    np.array([0.0, 0.040, 0.0005]), np.array([0.0015, 0.0, 0.034]), 0.0075
)
PADS = (
    ("right_hand_thumb_rota_link2", THUMB_CENTER, 2),
    ("right_hand_index_rota_link2", INDEX_CENTER, 0),
    ("right_hand_mid_link2", INDEX_CENTER, 0),
)
# Penne sottili fino ai pennarelli grossi.
DIAMETERS_MM = np.arange(8.0, 20.1, 2.0)
APERTURES_MM = np.concatenate([np.arange(-4.0, 10.0, 1.0), np.arange(10.0, 30.1, 2.5)])
# I punti di contatto restano entro questa distanza lungo l'asse dal loro centro.
MAX_AXIAL_SPREAD_M = 0.012
# Soglie di accettazione della posa chiusa: errore di contatto, scarto dal
# bilancio delle normali (somma dei versori radiali) e allineamento minimo
# della normale di ogni polpastrello con la direzione dell'asse. Come nella
# mano umana, il medio puo' appoggiare la penna col lato del polpastrello.
MAX_CONTACT_ERROR_MM = 0.5
# Dalla posa chiusa ogni polpastrello deve poter entrare nella penna di
# SQUEEZE_CHECK_MM: altrimenti, come il medio quando tocca di lato col giunto
# distale a fine corsa, scivola sulla penna senza stringerla.
SQUEEZE_CHECK_MM, MAX_SQUEEZE_ERROR_MM = 3.0, 0.3
MAX_BALANCE_ERROR = 0.3
MIN_PAD_FACING = np.array([0.8, 0.8, 0.2])
FACING_WEIGHTS = np.array([1.0, 1.0, 0.3])
# Solo per la verifica sulle mesh: la penna sporge di PEN_TIP_M verso la punta
# e di PEN_BACK_M verso il fondo; anulare e mignolo vanno da distesi al
# default other_fingers_max_rad del retargeter.
PEN_TIP_M, PEN_BACK_M = 0.035, 0.110
OTHER_FINGERS_RAD = (0.0, 0.5, 1.0)
MIN_HAND_CLEARANCE_MM = 2.0
MAX_PAD_PENETRATION_MM = 1.5


def unit(v):
    return v / np.linalg.norm(v)


def axis_from_angles(theta, phi):
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("urdf", type=Path, help="xhand_right.urdf")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("xhand_pen_table.csv")
    )
    args = parser.parse_args()

    urdf = str(args.urdf)
    model = pin.buildModelFromUrdf(urdf)
    data = model.createData()
    pad_frames = [model.getFrameId(frame) for frame, _, _ in PADS]
    q_index = [model.idx_qs[model.getJointId(name)] for name in JOINTS]
    other_joints = [index for index in range(model.nq) if index not in q_index]
    lower = model.lowerPositionLimit[q_index].copy()
    upper = model.upperPositionLimit[q_index].copy()

    def full_q(x, other_fingers_rad=0.0):
        q = np.zeros(model.nq)
        q[other_joints] = other_fingers_rad
        q[q_index] = x
        return q

    def pads(x):
        """Centri delle sfere e normali dei polpastrelli: pollice, indice, medio."""
        pin.forwardKinematics(model, data, full_q(x))
        pin.updateFramePlacements(model, data)
        centers, normals = [], []
        for frame, (_, center, normal_axis) in zip(pad_frames, PADS):
            placement = data.oMf[frame]
            centers.append(placement.act(center))
            normals.append(placement.rotation[:, normal_axis].copy())
        return np.array(centers), np.array(normals)

    def radial(centers, center, axis):
        """Vettori dall'asse ai centri delle sfere e loro posizioni lungo l'asse."""
        offsets = centers - center
        axial = offsets @ axis
        return offsets - np.outer(axial, axis), axial

    def closed_residual(z, radius_m):
        x, center, axis = z[:8], z[8:11], axis_from_angles(*z[11:])
        centers, normals = pads(x)
        radials, axial = radial(centers, center, axis)
        distances = np.linalg.norm(radials, axis=1)
        directions = radials / distances[:, None]
        spread = np.maximum(np.abs(axial) - MAX_AXIAL_SPREAD_M, 0.0)
        return np.concatenate([
            (distances - radius_m - PAD_RADIUS) * 3000.0,
            # Ogni polpastrello spinge verso l'asse.
            FACING_WEIGHTS * (1.0 + np.einsum("ij,ij->i", normals, directions)),
            # Tre forze uguali lungo le normali si bilanciano.
            directions.sum(axis=0),
            [axial.mean() * 1000.0],
            spread * 1000.0,
            # Fra le soluzioni equivalenti, la piu' lontana dai fine corsa.
            0.15 * (x - (lower + upper) / 2.0) / (upper - lower),
        ])

    geometry = pin.buildGeomFromUrdf(
        model, urdf, pin.GeometryType.COLLISION, package_dirs=[str(args.urdf.resolve().parent)]
    )
    names = [obj.name for obj in geometry.geometryObjects]
    # Falangi distali delle tre dita della presa, dorso compreso: il medio
    # appoggia la penna di lato.
    pad_meshes = {
        name for name in names
        if any(part in name for part in (
            "thumb_rota_link2", "thumb_rota_tip", "thumb_rotaback_link2",
            "index_rota_link2", "index_rota_tip", "index_rotaback_link2",
            "mid_link2", "mid_tip", "midback_link2",
        ))
    }

    def finger(name):
        for part in ("thumb", "index", "mid", "ring", "pinky"):
            if part in name:
                return part
        return "palm"

    # Fra le dita della presa e contro il resto: niente coppie dentro lo stesso
    # dito ne' contro la base da cui parte.
    finger_pairs = [
        (a, b) for i, a in enumerate(names) for b in names[i + 1:]
        if finger(a) != finger(b) and "palm" not in (finger(a), finger(b))
        and {"thumb", "index", "mid"} & {finger(a), finger(b)}
    ]

    def clearances(x, radius_m, center, axis, back_sign):
        """Distanze minime [mm]: penna-polpastrelli, penna-resto della mano, fra le dita."""
        side = unit(np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0]))
        rotation = np.column_stack([side, np.cross(axis, side), axis])
        middle = center + back_sign * axis * (PEN_BACK_M - PEN_TIP_M) / 2.0
        pen = fcl.Cylinder(radius_m, PEN_TIP_M + PEN_BACK_M), fcl.Transform3s(rotation, middle)
        objects = {obj.name: obj.geometry for obj in geometry.geometryObjects}

        def distance_mm(a, a_tf, b, b_tf):
            return 1e3 * fcl.distance(a, a_tf, b, b_tf, fcl.DistanceRequest(), fcl.DistanceResult())

        tip_mm, hand_mm, fingers_mm = np.inf, np.inf, np.inf
        for other_fingers_rad in OTHER_FINGERS_RAD:
            pin.forwardKinematics(model, data, full_q(x, other_fingers_rad))
            geometry_data = pin.GeometryData(geometry)
            pin.updateGeometryPlacements(model, data, geometry, geometry_data)
            transforms = {
                obj.name: fcl.Transform3s(placement.rotation, placement.translation)
                for obj, placement in zip(geometry.geometryObjects, geometry_data.oMg)
            }
            for name in names:
                d = distance_mm(objects[name], transforms[name], *pen)
                if name in pad_meshes:
                    tip_mm = min(tip_mm, d)
                else:
                    hand_mm = min(hand_mm, d)
            fingers_mm = min(fingers_mm, *(
                distance_mm(objects[a], transforms[a], objects[b], transforms[b])
                for a, b in finger_pairs
            ))
        return tip_mm, hand_mm, fingers_mm

    def aperture_residual(x, targets, axial_targets, center, axis, distance_m, previous):
        centers, _ = pads(x)
        radials, axial = radial(centers, center, axis)
        return np.concatenate([
            # Per la presa conta la distanza dall'asse; dove consentito, pollice
            # e indice si staccano lungo la propria normale e il medio, che ha
            # due soli giunti, resta allo stesso punto dell'asse.
            (np.linalg.norm(radials, axis=1) - distance_m) * 3000.0,
            (centers[:2] - targets).ravel() * 300.0,
            [(axial[2] - axial_targets[2]) * 300.0],
            (x - previous) * 0.05,
        ])

    def open_pose(x, radius_m, center, axis, apertures_mm):
        """Pose lungo apertures_mm, ognuna partendo dalla precedente, e loro errori [mm]."""
        centers, _ = pads(x)
        radials, axial = radial(centers, center, axis)
        directions = radials / np.linalg.norm(radials, axis=1)[:, None]
        poses = []
        for aperture_mm in apertures_mm:
            distance_m = radius_m + PAD_RADIUS + aperture_mm * 1e-3
            targets = center + np.outer(axial, axis)[:2] + distance_m * directions[:2]
            x = least_squares(
                aperture_residual, x, bounds=(lower, upper),
                args=(targets, axial, center, axis, distance_m, x),
            ).x
            new_radials, _ = radial(pads(x)[0], center, axis)
            poses.append((x, 1e3 * np.abs(np.linalg.norm(new_radials, axis=1) - distance_m).max()))
        return poses

    rng = np.random.default_rng(0)
    closed = {}
    print("diametro_mm  errore_contatto_mm  bilancio  normali_pollice/indice/medio  penna_mano_mm  fra_dita_mm")
    previous = None
    for diameter_mm in DIAMETERS_MM:
        radius_m = diameter_mm * 5e-4
        z_lower = np.concatenate([lower, [-0.1, -0.1, -0.1], [0.0, -np.pi]])
        z_upper = np.concatenate([upper, [0.2, 0.2, 0.3], [np.pi, np.pi]])
        starts = [previous] if previous is not None else []
        for _ in range(200 if previous is None else 40):
            x0 = lower + rng.random(8) * (upper - lower)
            centers, _ = pads(x0)
            starts.append(np.concatenate([
                x0, centers.mean(axis=0), [rng.random() * np.pi, (rng.random() * 2 - 1) * np.pi]
            ]))
        best = None
        for z0 in starts:
            z = least_squares(
                closed_residual, np.clip(z0, z_lower, z_upper), bounds=(z_lower, z_upper),
                args=(radius_m,),
            ).x
            x, center, axis = z[:8], z[8:11], axis_from_angles(*z[11:])
            centers, normals = pads(x)
            radials, _ = radial(centers, center, axis)
            distances = np.linalg.norm(radials, axis=1)
            directions = radials / distances[:, None]
            error_mm = 1e3 * np.abs(distances - radius_m - PAD_RADIUS).max()
            balance = np.linalg.norm(directions.sum(axis=0))
            facing = -np.einsum("ij,ij->i", normals, directions)
            if (
                error_mm > MAX_CONTACT_ERROR_MM or balance > MAX_BALANCE_ERROR
                or np.any(facing < MIN_PAD_FACING)
            ):
                continue
            squeeze = open_pose(x, radius_m, center, axis, -np.arange(1.0, SQUEEZE_CHECK_MM + 0.5))
            if squeeze[-1][1] > MAX_SQUEEZE_ERROR_MM:
                continue
            # La penna puo' uscire dalla mano da due lati: si tiene il migliore.
            for back_sign in (1.0, -1.0):
                tip_mm, hand_mm, fingers_mm = clearances(x, radius_m, center, axis, back_sign)
                score = min(hand_mm, fingers_mm)
                if tip_mm < -MAX_PAD_PENETRATION_MM:
                    continue
                if best is None or score > best[0]:
                    best = (score, z, back_sign, error_mm, balance, facing, hand_mm, fingers_mm)
        if best is None:
            raise RuntimeError(f"Diametro {diameter_mm:.0f} mm: nessuna posa chiusa valida")
        score, z, back_sign, error_mm, balance, facing, hand_mm, fingers_mm = best
        if score < MIN_HAND_CLEARANCE_MM:
            raise RuntimeError(
                f"Diametro {diameter_mm:.0f} mm: la penna o le dita toccano la mano ({score:.1f} mm)"
            )
        previous = z
        closed[diameter_mm] = (z, back_sign)
        print(
            f"{diameter_mm:11.0f}  {error_mm:18.2f}  {balance:8.2f}  "
            f"{'/'.join(f'{value:.2f}' for value in facing):>28}  "
            f"{hand_mm:13.1f}  {fingers_mm:11.1f}"
        )

    rows = []
    print("diametro_mm  apertura_mm  errore_mm  polpastrelli_penna_mm  penna_mano_mm  fra_dita_mm")
    for diameter_mm, (z, back_sign) in closed.items():
        radius_m = diameter_mm * 5e-4
        x_closed, center, axis = z[:8], z[8:11], axis_from_angles(*z[11:])
        solved = {}
        # Dal contatto verso le due estremita', partendo ogni volta dalla riga vicina.
        for apertures in (APERTURES_MM[APERTURES_MM >= 0.0], APERTURES_MM[APERTURES_MM < 0.0][::-1]):
            for aperture_mm, (x, error_mm) in zip(
                apertures, open_pose(x_closed, radius_m, center, axis, apertures)
            ):
                tip_mm, hand_mm, fingers_mm = clearances(x, radius_m, center, axis, back_sign)
                solved[float(aperture_mm)] = x
                print(
                    f"{diameter_mm:11.0f}  {aperture_mm:11.1f}  {error_mm:9.2f}  "
                    f"{tip_mm:21.1f}  {hand_mm:13.1f}  {fingers_mm:11.1f}"
                )
        rows += [[diameter_mm, aperture, *solved[aperture]] for aperture in sorted(solved)]

    np.savetxt(
        args.output,
        np.array(rows),
        fmt="%.4f",
        delimiter=",",
        header=(
            "Generato da generate_xhand_pen_table.py; non modificare a mano.\n"
            "diametro_mm,apertura_mm," + ",".join(JOINTS)
        ),
    )
    print(f"Scritte {len(rows)} righe in {args.output}")


if __name__ == "__main__":
    main()
