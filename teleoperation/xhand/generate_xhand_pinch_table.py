#!/usr/bin/env python3
"""Genera xhand_pinch_table.csv: apertura del pinch -> giunti pollice/indice XHand.

Non serve a runtime: il retargeter legge solo il CSV. Va rilanciato se cambia
l'URDF o la geometria di presa desiderata:

    pixi run python teleoperation/xhand/generate_xhand_pinch_table.py \
        /percorso/Xhand-urdf/xhand_right/urdf/xhand_right.urdf

I polpastrelli sono approssimati con due sfere nelle falangi distali. La posa
chiusa mette le sfere a contatto con i polpastrelli affacciati e le punte
rivolte nella stessa direzione ("becco"), cosi' l'oggetto sporge oltre le dita.
Le altre righe aprono lungo la retta di contatto tenendo fermo il punto medio:
chiudendo, le dita convergono sull'oggetto senza spostarlo. Le aperture
negative sono compenetrazioni comandate, cioe' forza di presa. Ogni riga e'
verificata contro le mesh di collisione dell'URDF.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares

# Ordine XHand dei sei giunti in tabella e relativi nomi nell'URDF.
JOINTS = (
    "right_hand_thumb_bend_joint",
    "right_hand_thumb_rota_joint1",
    "right_hand_thumb_rota_joint2",
    "right_hand_index_bend_joint",
    "right_hand_index_joint1",
    "right_hand_index_joint2",
)
# Centro e raggio [m] delle sfere-polpastrello nei frame delle falangi distali
# (asse lungo: z per l'indice, y per il pollice), stimati dalle sezioni mesh.
INDEX_CENTER, INDEX_RADIUS = np.array([0.0015, 0.0, 0.034]), 0.0075
THUMB_CENTER, THUMB_RADIUS = np.array([0.0, 0.040, 0.0005]), 0.0075
# Angolo fra gli assi delle due falangi distali nella posa chiusa.
TIP_AXES_ANGLE_DEG = 40.0
# L'indice non abduce verso il medio: conserva il gioco nominale fra le dita.
INDEX_BEND_MIN_RAD = 0.0
# Passo fitto vicino al contatto, dove la traiettoria dei giunti curva di piu'.
APERTURES_MM = np.concatenate([np.arange(-10.0, 20.0, 2.5), np.arange(20.0, 80.1, 5.0)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("urdf", type=Path, help="xhand_right.urdf")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("xhand_pinch_table.csv")
    )
    args = parser.parse_args()

    urdf = str(args.urdf)
    model = pin.buildModelFromUrdf(urdf)
    data = model.createData()
    index_frame = model.getFrameId("right_hand_index_rota_link2")
    thumb_frame = model.getFrameId("right_hand_thumb_rota_link2")
    q_index = [model.idx_qs[model.getJointId(name)] for name in JOINTS]
    lower = model.lowerPositionLimit[q_index].copy()
    upper = model.upperPositionLimit[q_index].copy()
    lower[3] = INDEX_BEND_MIN_RAD

    def tips(x):
        q = np.zeros(model.nq)
        q[q_index] = x
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        index, thumb = data.oMf[index_frame], data.oMf[thumb_frame]
        return (
            index.act(INDEX_CENTER), index.rotation.copy(),
            thumb.act(THUMB_CENTER), thumb.rotation.copy(),
        )

    def closed_residual(x):
        ci, index_rot, ct, thumb_rot = tips(x)
        distance = np.linalg.norm(ci - ct)
        u = (ci - ct) / distance  # dal pollice verso l'indice
        return np.array([
            (distance - INDEX_RADIUS - THUMB_RADIUS) * 3000.0,
            # Contatto sui polpastrelli: +x per l'indice, +z per il pollice.
            1.0 + u @ index_rot[:, 0],
            1.0 - u @ thumb_rot[:, 2],
            2.0 * (index_rot[:, 2] @ thumb_rot[:, 1] - np.cos(np.radians(TIP_AXES_ANGLE_DEG))),
            # Fra le soluzioni equivalenti, la piu' lontana dai fine corsa.
            *(0.15 * (x - (lower + upper) / 2.0) / (upper - lower)),
        ])

    rng = np.random.default_rng(0)
    closed = min(
        (
            least_squares(closed_residual, lower + rng.random(6) * (upper - lower),
                          bounds=(lower, upper))
            for _ in range(60)
        ),
        key=lambda solution: solution.cost,
    ).x
    ci, _, ct, _ = tips(closed)
    direction = (ci - ct) / np.linalg.norm(ci - ct)
    pinch_point = (ci + ct) / 2.0

    def aperture_residual(x, aperture_m, previous):
        ci, _, ct, _ = tips(x)
        span = INDEX_RADIUS + THUMB_RADIUS + aperture_m
        return np.concatenate([
            (ci - ct - span * direction) * 3000.0,
            ((ci + ct) / 2.0 - pinch_point) * 1000.0,
            (x - previous) * 0.05,
        ])

    # Dal contatto verso le due estremita', partendo ogni volta dalla riga vicina.
    rows = {}
    for apertures in (APERTURES_MM[APERTURES_MM >= 0.0], APERTURES_MM[APERTURES_MM < 0.0][::-1]):
        x = closed
        for aperture_mm in apertures:
            x = least_squares(
                aperture_residual, x, bounds=(lower, upper), args=(aperture_mm * 1e-3, x)
            ).x
            rows[float(aperture_mm)] = x
    table = np.array([[aperture, *rows[aperture]] for aperture in sorted(rows)])

    # Verifica sulle mesh: distanza reale fra le falangi distali e gioco minimo
    # del pollice e dell'indice rispetto al resto della mano, altre dita aperte.
    package_dir = str(args.urdf.resolve().parents[2])
    geometry = pin.buildGeomFromUrdf(
        model, urdf, pin.GeometryType.COLLISION, package_dirs=[package_dir]
    )
    names = [obj.name for obj in geometry.geometryObjects]
    tip_pair = ("right_hand_thumb_rota_link2_0", "right_hand_index_rota_link2_0")
    pinching = [n for n in names if "thumb_rota" in n or "index_rota" in n]
    rest = [n for n in names if "thumb" not in n and "index" not in n]
    for a, b in [tip_pair] + [(a, b) for a in pinching for b in rest]:
        geometry.addCollisionPair(pin.CollisionPair(names.index(a), names.index(b)))
    geometry_data = pin.GeometryData(geometry)
    print("apertura_mm  distanza_mesh_mm  gioco_altre_parti_mm  deriva_punto_presa_mm")
    for aperture_mm, *x in table:
        q = np.zeros(model.nq)
        q[q_index] = x
        pin.computeDistances(model, data, geometry, geometry_data, q)
        distances = [result.min_distance * 1e3 for result in geometry_data.distanceResults]
        ci, _, ct, _ = tips(np.array(x))
        drift_mm = np.linalg.norm((ci + ct) / 2.0 - pinch_point) * 1e3
        print(f"{aperture_mm:11.1f}  {distances[0]:16.1f}  {min(distances[1:]):20.1f}  {drift_mm:21.1f}")

    np.savetxt(
        args.output,
        table,
        fmt="%.4f",
        delimiter=",",
        header=(
            "Generato da generate_xhand_pinch_table.py; non modificare a mano.\n"
            "apertura_mm," + ",".join(JOINTS)
        ),
    )
    print(f"Scritte {len(table)} righe in {args.output}")


if __name__ == "__main__":
    main()
