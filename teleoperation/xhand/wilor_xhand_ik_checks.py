"""Deterministic forward-kinematics -> inverse-kinematics check for XHand."""

import sys

import numpy as np
import pinocchio as pin

sys.path.insert(0, "teleoperation/xhand")
from wilor_xhand_ik_retargeter import DEFAULT_URDF, FEATURE_KEYPOINTS, PIN_FROM_XHAND, XHandIK


def main() -> None:
    solver = XHandIK(DEFAULT_URDF, regularization=1e-4, max_nfev=100)
    expected = np.array([0.60, 0.50, 0.70, 0.05, 0.50, 0.70, 0.40, 0.70, 0.50, 0.70, 0.40, 0.70])
    # Make a synthetic WiLoR layout from XHand's own forward kinematics. A
    # correct IK solution must recover the configuration despite the rigid
    # palm alignment performed by the retargeter.
    points = np.zeros((21, 3))
    points[FEATURE_KEYPOINTS] = solver._forward_points(expected)
    pin.forwardKinematics(solver.model, solver.data, expected[PIN_FROM_XHAND])
    pin.updateFramePlacements(solver.model, solver.data)
    points[5] = solver.data.oMf[solver.model.getFrameId("right_hand_index_bend_link")].translation
    points[17] = solver.data.oMf[solver.model.getFrameId("right_hand_pinky_link1")].translation
    recovered, rmse_m = solver.solve(points)
    np.testing.assert_allclose(recovered, expected, atol=2e-3)
    assert rmse_m < 1e-4
    print("WiLoR-to-XHand IK forward/inverse check passed")


if __name__ == "__main__":
    main()
