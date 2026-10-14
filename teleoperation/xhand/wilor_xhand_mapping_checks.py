"""Small deterministic checks for the WiLoR-to-XHand geometry mapping."""

import numpy as np

from wilor_xhand_retargeter import LOWER, UPPER, retarget_keypoints


def open_hand():
    points = np.zeros((21, 3), dtype=float)
    points[5:9] = [[0.03, 0, 0], [0.03, 0.04, 0], [0.03, 0.07, 0], [0.03, 0.10, 0]]
    points[9:13] = [[0, 0.01, 0], [0, 0.05, 0], [0, 0.09, 0], [0, 0.12, 0]]
    points[13:17] = [[-0.025, 0, 0], [-0.025, 0.04, 0], [-0.025, 0.07, 0], [-0.025, 0.10, 0]]
    points[17:21] = [[-0.05, -0.005, 0], [-0.05, 0.03, 0], [-0.05, 0.06, 0], [-0.05, 0.085, 0]]
    points[1:5] = [[-0.025, 0.005, 0], [-0.045, 0.025, 0], [-0.06, 0.045, 0], [-0.07, 0.06, 0]]
    return points


def main():
    opened = open_hand()
    q_open = retarget_keypoints(opened)
    assert q_open.shape == (12,) and np.all(q_open >= LOWER) and np.all(q_open <= UPPER)
    closed = opened.copy()
    closed[7] = closed[6] + [0, 0.005, 0.03]
    closed[8] = closed[7] + [0, -0.005, 0.025]
    assert retarget_keypoints(closed)[5] > q_open[5]
    print("WiLoR-to-XHand mapping checks passed")


if __name__ == "__main__":
    main()
