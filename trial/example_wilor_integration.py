"""Integration snippet. Adapt variable names to your existing RealSense+WiLoR loop.
Do not actuate a robot from this demo without safety checks and frame validation.
"""
import numpy as np
import pyrealsense2 as rs
from wilor_retarget_filter import WiLoRRetargetFilter


def wrist_from_depth(depth_aligned_to_color, color_intrinsics, wrist_uv,
                     patch_radius=3, min_depth_m=0.15, max_depth_m=1.5):
    """Return wrist 3D camera-optical coordinates in meters, or None.

    Requires depth frame aligned to COLOR pixel coordinates, and color intrinsics.
    RealSense frames typically report depth in meters via get_distance().
    """
    u, v = np.rint(wrist_uv).astype(int)
    width, height = depth_aligned_to_color.get_width(), depth_aligned_to_color.get_height()
    values = []
    for yy in range(max(0, v-patch_radius), min(height, v+patch_radius+1)):
        for xx in range(max(0, u-patch_radius), min(width, u+patch_radius+1)):
            z = depth_aligned_to_color.get_distance(xx, yy)
            if np.isfinite(z) and min_depth_m <= z <= max_depth_m:
                values.append(z)
    if len(values) < 5:
        return None
    z = float(np.median(values))
    return np.asarray(rs.rs2_deproject_pixel_to_point(color_intrinsics, [float(u),float(v)], z))


# Set this from the ACTUAL measured, safe starting Panda EE pose.
T_base_ee0 = np.eye(4)
# R_map maps camera optical displacement to Panda-base displacement.
# This is an identity PLACEHOLDER: calibrate before attempting robot motion!
R_map = np.eye(3)
retarget = WiLoRRetargetFilter(T_base_ee0, R_map=R_map)


def handle_frame(wilor_3d_joints, wilor_wrist_uv, aligned_depth_frame,
                 color_intrinsics, timestamp_seconds):
    """Call once for a new valid inference (same RGB/depth capture timestamp)."""
    wrist_xyz = wrist_from_depth(aligned_depth_frame, color_intrinsics, wilor_wrist_uv)
    if wrist_xyz is None:
        return None  # HOLD/STOP if controlling robot; do not substitute stale depth
    result = retarget.update(wilor_3d_joints, wrist_xyz, timestamp_seconds)
    if result is None or not result.valid:
        return None  # invalid means no new control command
    # For visualization or a downstream safety controller:
    panda_pose_target = result.ee_target              # homogeneous 4x4
    xhand_tip_targets = result.fingertips_palm         # 5x3 local, WiLoR meters
    xhand_normalized = result.fingertips_normalized   # 5x3 normalized
    return panda_pose_target, xhand_tip_targets, xhand_normalized


# Example placeholders inside your EXISTING capture/inference loop:
# inference = your_wilor_inference(color_frame)
# joints = inference['pred_keypoints_3d'][0]   # (21,3), verify hand sign/mirroring
# wrist_uv = ...  # wrist P[0] pixel coordinates in FULL color image (not 256 crop)
# timestamp_s = color_frame.get_timestamp() / 1000.0  # frame timestamp, ms -> s
# out = handle_frame(joints, wrist_uv, aligned_depth, color_intrinsics, timestamp_s)
# if out is not None: print(out[0], out[1])
