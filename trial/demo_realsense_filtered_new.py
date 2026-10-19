#!/usr/bin/env python3
"""Run official WiLoR on a live Intel RealSense RGB stream."""

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

# The WiLoR checkout supplies the ``wilor`` Python package and model assets.
# This demo intentionally lives in this repository, beside the retargeting
# code, so resolve that checkout instead of requiring the caller's cwd to be
# the WiLoR directory.
WILOR_ROOT = Path(os.environ.get(
    "WILOR_ROOT", Path(__file__).resolve().parents[2] / "WiLoR"
)).expanduser().resolve()
if not (WILOR_ROOT / "wilor").is_dir():
    raise SystemExit(
        f"WiLoR checkout not found at {WILOR_ROOT}. "
        "Set WILOR_ROOT to the directory containing the wilor package."
    )
sys.path.insert(0, str(WILOR_ROOT))
# Upstream WiLoR resolves MANO data and a few model files relative to cwd.
os.chdir(WILOR_ROOT)

import cv2
import numpy as np
import pyrealsense2 as rs
import torch
from ultralytics import YOLO

from wilor.datasets.vitdet_dataset import ViTDetDataset
from wilor.models import load_wilor
from wilor.utils import recursive_to
from wilor.utils.renderer import cam_crop_to_full

from wilor_retarget_filter import WiLoRRetargetFilter
from example_wilor_integration import wrist_from_depth
from wilor_retarget_filter import palm_rotation


MESH_COLOR = (168, 70, 64)  # BGR, purple


def extract_mano_global_orientation(output, index, is_right):
    """Return optional MANO root orientation as a 3x3 rotation matrix.

    IMPORTANT: this matrix is diagnostic only. Coordinate convention must be
    verified against palm_rotation before any use for Panda commands.
    """
    params = output.get("pred_mano_params")
    if not isinstance(params, dict) or "global_orient" not in params:
        return None
    value = params["global_orient"][index]
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    value = np.asarray(value, dtype=float).squeeze()
    if value.shape == (3, 3):
        matrix = value.copy()
    elif value.shape == (3,):
        from scipy.spatial.transform import Rotation
        matrix = Rotation.from_rotvec(value).as_matrix()
    else:
        return None
    # Original WiLoR code mirrors the left-hand estimates. We record ONLY
    # explicitly right-hand detections, and do not guess further axis flips.
    if not np.isfinite(matrix).all():
        return None
    if (not np.allclose(matrix.T @ matrix, np.eye(3), atol=2e-2)
            or np.linalg.det(matrix) < 0.9):
        return None
    return matrix.tolist()


class WristMeasurementStabilizer:
    """Reject implausible depth outliers and bridge very short depth holes.

    WiLoR inference is slower than the RGB stream.  A single invalid aligned
    depth patch must not reset the retargeter, while a long loss is still
    reported as invalid so the Panda bridge holds its target.
    """
    def __init__(self, hold_s, max_speed_m_s):
        self.hold_s = hold_s
        self.max_speed_m_s = max_speed_m_s
        self.last_xyz = None
        self.last_timestamp = None

    def update(self, measurement, timestamp):
        timestamp = float(timestamp)
        if measurement is not None:
            measurement = np.asarray(measurement, dtype=float).reshape(3)
            if self.last_xyz is not None:
                dt = max(timestamp - self.last_timestamp, 1e-3)
                if np.linalg.norm(measurement - self.last_xyz) / dt > self.max_speed_m_s:
                    measurement = None
            if measurement is not None:
                self.last_xyz = measurement.copy()
                self.last_timestamp = timestamp
                return measurement, False
        if self.last_xyz is not None and timestamp - self.last_timestamp <= self.hold_s:
            return self.last_xyz.copy(), True
        return None, False


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", help="RealSense serial number; auto-select if only one is connected")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--hand-conf", type=float, default=0.3)
    parser.add_argument("--fast", action="store_true", help="Use FP16 and WiLoR depth pruning")
    parser.add_argument("--cpu", action="store_true", help="Disable CUDA")
    parser.add_argument("--udp-host", default="127.0.0.1", help="Host receiving WiLoR 21-joint packets")
    parser.add_argument("--udp-port", type=int, default=5005, help="UDP port; set 0 to disable publishing")
    parser.add_argument("--diagnostic-udp-port", type=int, default=0,
                        help="Optional second UDP port receiving the same packets (for diagnostics)")
    parser.add_argument("--analysis-udp-port", type=int, default=0,
                        help="Separate UDP port for EE diagnostic logger; default disabled")
    parser.add_argument("--ee-start-pose-json", type=Path, help="JSON 4x4 starting Panda EE pose in base frame; without it, outputs are diagnostics only")
    parser.add_argument("--camera-to-panda-rotation-json", type=Path,
                        help="JSON 3x3 rotation mapping RealSense optical-frame displacements to Panda base")
    parser.add_argument("--position-deadband-mm", type=float, default=0.0,
                        help="Soft radial deadband in mm after Kalman; 0 disables it")
    parser.add_argument("--calibration-seconds", type=float, default=7.0)
    parser.add_argument("--adaptive-deadband-max-mm", type=float, default=20.0)
    parser.add_argument("--adaptive-omega-start-deg-s", type=float, default=20.0)
    parser.add_argument("--adaptive-omega-full-deg-s", type=float, default=100.0)
    parser.add_argument("--position-scale", type=float, default=1.0, help="Camera displacement to Panda displacement scale")
    parser.add_argument("--depth-hold-s", type=float, default=0.20,
                        help="Hold last reliable wrist depth through a short dropout")
    parser.add_argument("--max-wrist-speed-m-s", type=float, default=2.0,
                        help="Reject a depth-derived wrist jump faster than this speed")
    parser.add_argument("--kalman-measurement-std-m", type=float, default=0.016,
                        help="Larger = smoother wrist target, with more lag")
    parser.add_argument("--kalman-acceleration-std-m-s2", type=float, default=0.4,
                        help="Smaller = smoother, more conservative wrist motion")
    parser.add_argument("--orientation-filter-hz", type=float, default=1.0,
                        help="Palm-orientation low-pass cutoff; smaller = smoother")
    return parser.parse_args()


def require_assets():
    missing = [
        path for path in (
            Path("pretrained_models/detector.pt"),
            Path("pretrained_models/wilor_final.ckpt"),
            Path("mano_data/MANO_RIGHT.pkl"),
        ) if not path.exists()
    ]
    if missing:
        paths = "\n  ".join(str(path) for path in missing)
        raise SystemExit(
            "Missing WiLoR model asset(s):\n  " + paths
            + "\nFollow the download instructions in README.md. MANO_RIGHT.pkl requires the MANO licence."
        )


def draw_mesh(frame, verts, cam_t, faces, focal, width, height):
    """Project MANO triangles and blend their silhouette onto a BGR frame."""
    vertices = verts + cam_t[None]
    z = vertices[:, 2]
    valid = np.isfinite(vertices).all(axis=1) & (z > 1e-4)
    projected = np.empty((len(vertices), 2), dtype=np.float32)
    projected[:, 0] = focal * vertices[:, 0] / z + width / 2
    projected[:, 1] = focal * vertices[:, 1] / z + height / 2
    triangles = faces[valid[faces].all(axis=1)]
    triangles = triangles[np.argsort(z[triangles].mean(axis=1))[::-1]]
    overlay = frame.copy()
    for triangle in triangles:
        points = np.rint(projected[triangle]).astype(np.int32)
        if np.abs(points).max() <= 10000:
            cv2.fillConvexPoly(overlay, points, MESH_COLOR, lineType=cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)


def main():
    args = parse_args()
    if (args.position_deadband_mm < 0 or args.position_deadband_mm > args.adaptive_deadband_max_mm
            or not 0 <= args.adaptive_omega_start_deg_s < args.adaptive_omega_full_deg_s
            or args.calibration_seconds <= 0 or args.depth_hold_s < 0 or args.max_wrist_speed_m_s <= 0
            or args.kalman_measurement_std_m <= 0
            or args.kalman_acceleration_std_m_s2 <= 0
            or args.orientation_filter_hz <= 0):
        raise SystemExit("depth hold may be zero; speed and filter parameters must be positive")
    require_assets()
    if args.serial is None:
        devices = list(rs.context().query_devices())
        if len(devices) != 1:
            available = "\n  ".join(
                f"{device.get_info(rs.camera_info.name)}: "
                f"{device.get_info(rs.camera_info.serial_number)}"
                for device in devices
            ) or "(none)"
            raise SystemExit(
                f"Found {len(devices)} RealSense cameras; pass --serial SERIAL.\n"
                f"Available:\n  {available}"
            )
        args.serial = devices[0].get_info(rs.camera_info.serial_number)
    camera = rs.pipeline()
    config = rs.config()
    config.enable_device(args.serial)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    try:
        profile = camera.start(config)
    except RuntimeError as error:
        raise SystemExit(f"Cannot start RealSense {args.serial}: {error}") from error

    align_to_color = rs.align(rs.stream.color)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    focal = (intr.fx + intr.fy) / 2 * 256 / max(args.width, args.height)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"RealSense {args.serial}: {args.width}x{args.height}@{args.fps}; device={device}")
    print("Loading official WiLoR. Press q or Esc to quit.")
    model, model_cfg = load_wilor(
        "pretrained_models/wilor_final.ckpt",
        "pretrained_models/model_config.yaml",
        init_renderer=False,
    )
    model_cfg.defrost()
    model_cfg.EXTRA.FOCAL_LENGTH = focal
    model_cfg.freeze()
    if args.fast and device.type == "cuda":
        model = model.half()
        model.backbone.skip_blocks = True
    model = model.eval().to(device)
    detector = YOLO("pretrained_models/detector.pt").to(device)
    faces = model.mano.faces.astype(np.int32)
    if args.ee_start_pose_json:
        T_start = np.asarray(json.loads(args.ee_start_pose_json.read_text()), dtype=float).reshape(4, 4)
    else:
        T_start = np.eye(4)
        print("WARNING: No calibrated EE starting pose supplied; published poses are DIAGNOSTIC ONLY")
    # Camera optical axes -> Panda base must be calibrated before physical robot motion.
    if args.camera_to_panda_rotation_json:
        R_map = np.asarray(json.loads(args.camera_to_panda_rotation_json.read_text()), dtype=float).reshape(3, 3)
        if not np.allclose(R_map.T @ R_map, np.eye(3), atol=1e-3) or np.linalg.det(R_map) <= 0:
            raise SystemExit("--camera-to-panda-rotation-json must contain a proper 3x3 rotation matrix")
    else:
        R_map = np.eye(3)
    filter_pipeline = WiLoRRetargetFilter(T_base_ee0=T_start, R_map=R_map,
                                          position_scale=args.position_scale,
                                          max_wrist_speed=args.max_wrist_speed_m_s,
                                          orientation_cutoff_hz=args.orientation_filter_hz,
                                          kalman_acceleration_std=args.kalman_acceleration_std_m_s2,
                                          kalman_measurement_std=args.kalman_measurement_std_m,
                                          position_deadband_m=args.position_deadband_mm / 1000.0,
                                          adaptive_deadband_max_m=args.adaptive_deadband_max_mm / 1000.0,
                                          adaptive_omega_start_deg_s=args.adaptive_omega_start_deg_s,
                                          adaptive_omega_full_deg_s=args.adaptive_omega_full_deg_s,
                                          calibration_seconds=args.calibration_seconds)
    wrist_stabilizer = WristMeasurementStabilizer(
        hold_s=args.depth_hold_s, max_speed_m_s=args.max_wrist_speed_m_s
    )
    print("WiLoR smoothing: "
          f"Kalman measurement={args.kalman_measurement_std_m:.3f} m, "
          f"acceleration={args.kalman_acceleration_std_m_s2:.2f} m/s², "
          f"orientation={args.orientation_filter_hz:.1f} Hz, "
          f"position deadband={args.position_deadband_mm:.1f} mm")
    publisher = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if (args.udp_port or args.diagnostic_udp_port or args.analysis_udp_port) else None
    if publisher:
        if args.udp_port:
            print(f"Publishing right-hand 21-joint packets to udp://{args.udp_host}:{args.udp_port}")
        if args.diagnostic_udp_port:
            print(f"Publishing diagnostic copy to udp://{args.udp_host}:{args.diagnostic_udp_port}")

    try:
        while True:
            aligned = align_to_color.process(camera.wait_for_frames())
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            frame = np.asanyarray(color_frame.get_data())
            start = time.perf_counter()
            detections = detector(frame, conf=args.hand_conf, verbose=False)[0]
            boxes, right = [], []
            for detection in detections:
                box = detection.boxes.data.cpu().squeeze().numpy()
                boxes.append(box[:4])
                right.append(detection.boxes.cls.cpu().squeeze().item())
            rendered = frame
            if boxes:
                dataset = ViTDetDataset(model_cfg, frame, np.stack(boxes), np.asarray(right),
                                        rescale_factor=2.0, fp16=args.fast and device.type == "cuda")
                batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=16, num_workers=0)))
                batch = recursive_to(batch, device)
                with torch.no_grad():
                    output = model(batch)
                pred_cam = output["pred_cam"]
                pred_cam[:, 1] *= 2 * batch["right"] - 1
                cam_t = cam_crop_to_full(pred_cam, batch["box_center"].float(), batch["box_size"].float(),
                                         batch["img_size"].float(), focal).cpu().numpy()
                right_indices = [i for i in range(output["pred_vertices"].shape[0])
                                 if bool(batch["right"][i].item())]
                # Do not silently jump between different right hands in view.
                safe_single_right = len(right_indices) == 1
                for index in range(output["pred_vertices"].shape[0]):
                    verts = output["pred_vertices"][index].cpu().numpy()
                    is_right = bool(batch["right"][index].item())
                    verts[:, 0] *= 2 * is_right - 1
                    rendered = draw_mesh(rendered, verts, cam_t[index], faces, focal, args.width, args.height)
                    # XHand is a right hand.  Do not command it from a
                    # mirrored left-hand estimate.
                    if is_right and safe_single_right:
                        joints = output["pred_keypoints_3d"][index].cpu().numpy().copy()
                        joints[:, 0] *= 2 * is_right - 1
                        # WiLoR hand joints are root-relative; camera translation
                        # is estimated separately. Project the wrist into full RGB.
                        wrist_cam_est = joints[0] + cam_t[index]
                        if np.isfinite(wrist_cam_est).all() and wrist_cam_est[2] > 1e-4:
                            u = focal * wrist_cam_est[0] / wrist_cam_est[2] + args.width / 2
                            v = focal * wrist_cam_est[1] / wrist_cam_est[2] + args.height / 2
                            wrist_xyz = wrist_from_depth(depth_frame, intr, (u, v))
                        else:
                            wrist_xyz = None
                        timestamp_s = float(color_frame.get_timestamp()) / 1000.0
                        wrist_xyz_unheld = wrist_xyz.copy() if wrist_xyz is not None else None
                        wrist_xyz, depth_held = wrist_stabilizer.update(wrist_xyz, timestamp_s)
                        if wrist_xyz is not None:
                            result = filter_pipeline.update(joints, wrist_xyz,
                                timestamp_s, calibration_eligible=(not depth_held and len(boxes) == 1))
                        else:
                            result = None
                        # This packet is for visualization/retargeting only; no robot commands.
                        payload = {
                            "frame": int(color_frame.get_frame_number()),
                            "timestamp_ms": float(color_frame.get_timestamp()),
                            "keypoints_3d": joints.tolist(),
                            "wrist_camera_xyz": wrist_xyz.tolist() if wrist_xyz is not None else None,
                            "depth_held": depth_held,
                            "wrist_camera_xyz_unheld": wrist_xyz_unheld.tolist() if wrist_xyz_unheld is not None else None,
                            "palm_rotation_raw": palm_rotation(joints).tolist(),
                            "mano_global_orient_raw": extract_mano_global_orientation(output, index, is_right),
                            "valid": bool(result is not None and result.valid),
                            "teleop_ready": bool(filter_pipeline.calibrated and result is not None and result.valid),
                            "calibration_status": filter_pipeline.calibration_status,
                            "calibration_diagnostics": dict(filter_pipeline.calibration_diagnostics),
                            "adaptive_deadband_mm": float(filter_pipeline.deadband_effective_m * 1000),
                            "angular_speed_filtered_deg_s": float(filter_pipeline.angular_speed_deg_s),
                            "translation_command_cam": filter_pipeline.translation_output.tolist(),
                            "pose_calibrated": bool(args.ee_start_pose_json),
                            "robot_frame_calibrated": bool(
                                args.ee_start_pose_json and args.camera_to_panda_rotation_json
                            ),
                        }
                        if result is not None:
                            payload.update({
                                "ee_target": result.ee_target.tolist(),
                                "fingertips_palm": result.fingertips_palm.tolist(),
                                "fingertips_normalized": result.fingertips_normalized.tolist(),
                                # Panda teleop consumes these rather than the
                                # raw wrist/landmark orientation.  Keep raw
                                # fields too, for Rerun diagnostics.
                                "wrist_camera_xyz_filtered": result.wrist_camera_filtered.tolist(),
                                "palm_rotation_filtered": result.palm_rotation_filtered.tolist(),
                                "status": "Depth held briefly" if depth_held else result.status,
                            })
                        else:
                            payload["status"] = filter_pipeline.calibration_status if wrist_xyz is not None else "No valid depth / tracking measurement"
                        if publisher:
                            packet = json.dumps(payload, separators=(",", ":")).encode()
                            if args.udp_port:
                                publisher.sendto(packet, (args.udp_host, args.udp_port))
                            if args.diagnostic_udp_port:
                                publisher.sendto(packet, (args.udp_host, args.diagnostic_udp_port))
                            if args.analysis_udp_port:
                                publisher.sendto(packet, (args.udp_host, args.analysis_udp_port))
                        if result is not None and result.valid:
                            xyz = result.ee_target[:3, 3]
                            cv2.putText(rendered, f"EE diagnostic: {xyz[0]:+.2f} {xyz[1]:+.2f} {xyz[2]:+.2f} m",
                                        (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(rendered, filter_pipeline.calibration_status[:75],
                        (12, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1, cv2.LINE_AA)
            elapsed = time.perf_counter() - start
            cv2.putText(rendered, f"Official WiLoR  {1 / max(elapsed, 1e-6):.1f} FPS  hands: {len(boxes)}",
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Official WiLoR | RealSense", rendered)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    except KeyboardInterrupt:
        print("RealSense demo stopped.")
    finally:
        if publisher:
            publisher.close()
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()