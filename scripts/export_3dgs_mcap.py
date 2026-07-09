#!/usr/bin/env python3
"""Export an Oxford Spires sequence to a ROS2 MCAP bag for an incremental 3DGS mapper.

For each frame (~target_hz) the bag contains, all stamped at the same time so they are
trivially associable:

  * ``/cam{i}/image_rect``  (sensor_msgs/Image, rgb8)   — rectified pinhole image
  * ``/cam{i}/camera_info`` (sensor_msgs/CameraInfo)     — pinhole intrinsics (plumb_bob, D=0)
  * ``/points_deskewed``    (sensor_msgs/PointCloud2)    — motion-compensated LiDAR (frame ``lidar``)
  * ``/tf``                 (tf2_msgs/TFMessage)         — map->base at the frame time (dynamic)
  * ``/tf_static``          (tf2_msgs/TFMessage)         — base->lidar, base->cam{i} (written once)

T_W_C is therefore ``T(map->base) @ T(base->cam{i})``, recoverable by any tf consumer.

The heavy lifting reuses internal tooling:
  * pose densification / deskew  -> oxspires_tools.lidar_undistortion
  * intrinsics + extrinsics      -> oxspires_tools.sensor / configs/sensor.yaml
  * fisheye->pinhole rectify     -> same maps as scripts/rectify_images.py
  * path / timestamp handling    -> oxspires_tools.dataset

Pose source (``--pose_source``):
  * ``dense_gt``   GTSAM-fuse processed/trajectory/gt-tum.txt + raw/imu.csv -> IMU-rate T_WB (best; needs GT)
  * ``dense_slam`` same, anchored on processed/vilens-slam/slam-poses.csv (no GT needed)
  * ``tum``        external dense trajectory (e.g. FAST-LIVO2 output) via --pose_tum / --pose_frame

The bag is written with ``rosbags`` (pure python, no ROS install) as a canonical rosbag2
MCAP directory: ``<output>/metadata.yaml`` + ``<output>/<name>.mcap``.

Example:
    python scripts/export_3dgs_mcap.py \
        --seq_dir data/sequences/2024-03-18-christ-church-01 \
        --output outputs/christ-church-01 \
        --cameras cam0 --target_hz 10 --pose_source dense_gt
"""

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import yaml
from ros2_bag_writer import Ros2BagWriter
from tqdm import tqdm

from oxspires_tools.dataset import OxfordSpiresDataset
from oxspires_tools.lidar_undistortion.core import PoseBuffer, make_T, undistort_cloud
from oxspires_tools.lidar_undistortion.io import read_imu, read_pcd_binary
from oxspires_tools.point_cloud import filter_by_range
from oxspires_tools.sensor import Sensor
from oxspires_tools.trajectory.file_interfaces.timestamp import TimeStamp

logger = logging.getLogger(__name__)

_DEFAULT_SENSOR_YAML = Path(__file__).parent.parent / "configs" / "sensor.yaml"

# Undistortion IMU noise defaults (same values as scripts/undistort_sequence.py).
ACC_NOISE = 0.0011002607647952406
GYR_NOISE = 0.00022632861789099884
ACC_BIAS_RW = 3.390710627779767e-05
GYR_BIAS_RW = 8.252445860125436e-06

NS = 1_000_000_000


# ─────────────────────────── trajectory building ───────────────────────────
def _sanitize(ts_list, poses_list):
    """Return strictly-increasing (ts_ns list, poses list) required by Slerp/PoseBuffer."""
    order = np.argsort(np.asarray(ts_list, dtype=np.int64))
    ts_sorted = np.asarray(ts_list, dtype=np.int64)[order]
    keep_ts, keep_poses, last = [], [], None
    for i, t in zip(order, ts_sorted):
        if last is not None and t <= last:
            continue
        keep_ts.append(int(t))
        keep_poses.append(poses_list[int(i)])
        last = t
    return keep_ts, keep_poses


def _traj_to_ns_and_poses(traj):
    # External TUM timestamps are float seconds; round to integer ns (sub-µs error, fine for interpolation).
    ts_ns = [int(round(float(t) * 1e9)) for t in traj.timestamps]
    return ts_ns, list(traj.poses_se3)


def build_dense_wb(args, dataset: OxfordSpiresDataset, sensor: Sensor):
    """Build a dense T_WB trajectory as (ts_ns list, T_WB list) for the chosen pose source."""
    if args.pose_source == "tum":
        from oxspires_tools.trajectory.file_interfaces.tum import TUMTrajReader  # noqa: PLC0415

        if args.pose_tum is None:
            raise ValueError("--pose_tum is required when --pose_source tum")
        traj = TUMTrajReader(str(args.pose_tum), tum_reader_type="evo").read_file()
        ts_ns, poses = _traj_to_ns_and_poses(traj)

        T_BL = sensor.T_base_lidar
        T_BI = sensor.tf.get_transform("imu", "base")
        if args.pose_frame == "base":
            wb = poses
        elif args.pose_frame == "lidar":
            wb = [T @ np.linalg.inv(T_BL) for T in poses]
        elif args.pose_frame == "imu":
            wb = [T @ np.linalg.inv(T_BI) for T in poses]
        else:
            raise ValueError(f"unknown --pose_frame {args.pose_frame}")
        logger.info(f"Loaded external trajectory: {len(wb)} poses (frame={args.pose_frame})")
        return _sanitize(ts_ns, wb)

    # dense_gt / dense_slam: internal GTSAM densification (needs gtsam)
    from oxspires_tools.lidar_undistortion.gtsam_opt import (  # noqa: PLC0415
        build_dense_trajectory,
        build_factor_graph,
        build_gt_anchored_trajectory,
        build_preint_params,
        extract_results,
        load_sensor_transforms,
        optimize,
    )

    imu_df = read_imu(dataset.get_filepath("raw_imu"))

    if args.pose_source == "dense_gt":
        anchor = dataset.load_gt_poses()
        offset = make_T(args.gt_frame_offset)
        if not np.allclose(offset, np.eye(4)):
            anchor.transform(offset)
        logger.info(f"Anchor: GT ({anchor.num_poses} poses)")
    else:  # dense_slam
        anchor = dataset.load_slam_poses()
        logger.info(f"Anchor: VILENS-SLAM ({anchor.num_poses} poses)")

    T_BI_mat, T_BI_list, T_BL_list = load_sensor_transforms(args.sensor_yaml)
    graph, values, _ = build_factor_graph(
        anchor,
        imu_df,
        build_preint_params(args.acc_noise, args.gyr_noise),
        state_df=None,
        T_base_imu=T_BI_mat,
        acc_bias_rw=args.acc_bias_rw,
        gyr_bias_rw=args.gyr_bias_rw,
        T_BL=T_BL_list,
    )
    result = optimize(graph, values)
    result_df = extract_results(result, anchor)

    gt_states = []
    for i in range(anchor.num_poses):
        ts = TimeStamp(t_float128=anchor.timestamps[i])
        row = result_df.iloc[i]
        gt_states.append(
            (
                ts.sec * NS + ts.nsec,
                anchor.poses_se3[i],
                np.array([row.vel_x, row.vel_y, row.vel_z]),
                np.array([row.ba_x, row.ba_y, row.ba_z]),
                np.array([row.bg_x, row.bg_y, row.bg_z]),
            )
        )

    if args.undistort_method == "gt_anchored":
        dense_ts, dense_wb = build_gt_anchored_trajectory(gt_states, imu_df, T_BI_mat)
    else:
        dense_ts, dense_wb = build_dense_trajectory(gt_states, imu_df, T_BI_mat)
    logger.info(f"Dense trajectory: {len(dense_ts)} poses (~{_estimate_hz(dense_ts):.0f} Hz)")
    return _sanitize(dense_ts, dense_wb)


def _estimate_hz(ts_ns):
    if len(ts_ns) < 2:
        return 0.0
    span = (ts_ns[-1] - ts_ns[0]) * 1e-9
    return (len(ts_ns) - 1) / span if span > 0 else 0.0


# ─────────────────────────── image / camera helpers ───────────────────────────
class RectifiedCamera:
    """Precomputed fisheye->pinhole rectification for one camera (same maps as rectify_images.py)."""

    def __init__(self, sensor: Sensor, cam_label: str, balance: float):
        K, D, h, w, _, _ = sensor.get_params_for_depth(cam_label, "vilens_slam", None)
        self.K_rect = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (w, h), np.eye(3), balance=balance)
        self.map1, self.map2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), self.K_rect, (w, h), cv2.CV_16SC2)
        self.w, self.h = w, h

    def rectify_rgb(self, path: Path):
        bgr = cv2.imread(str(path))
        if bgr is None:
            return None
        rect = cv2.remap(bgr, self.map1, self.map2, interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(rect, cv2.COLOR_BGR2RGB)


def _load_cam_index(dataset: OxfordSpiresDataset, cam_id: int):
    """Return (sorted ns array, {ns: path}) for raw/cam{cam_id} JPEGs."""
    cam_dir = dataset.get_filepath(f"raw_cam{cam_id}")
    by_ns = {}
    for p in sorted(cam_dir.glob("*.jpg")):
        try:
            ts = TimeStamp(t_string=p.stem)
        except (AssertionError, ValueError):
            continue
        by_ns[ts.sec * NS + ts.nsec] = p
    return np.array(sorted(by_ns), dtype=np.int64), by_ns


def _nearest(sorted_ns: np.ndarray, t_ns: int, tol_ns: int):
    """Nearest value in sorted_ns to t_ns within tol_ns, else None."""
    if len(sorted_ns) == 0:
        return None
    idx = int(np.searchsorted(sorted_ns, t_ns))
    best, best_diff = None, tol_ns + 1
    for j in (idx - 1, idx):
        if 0 <= j < len(sorted_ns):
            diff = abs(int(sorted_ns[j]) - t_ns)
            if diff < best_diff:
                best, best_diff = int(sorted_ns[j]), diff
    return best


def _decimate(sorted_ns: np.ndarray, t_min: int, t_max: int, target_hz: float):
    """Greedily pick frame times ~target_hz from the anchor camera's real capture times."""
    period = NS / target_hz
    picked, last = [], None
    for t in sorted_ns:
        t = int(t)
        if t < t_min or t > t_max:
            continue
        if last is None or (t - last) >= period * 0.9:
            picked.append(t)
            last = t
    return picked


# ─────────────────────────── main pipeline ───────────────────────────
def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq_dir", type=Path, required=True, help="Sequence root (contains raw/ and processed/)")
    p.add_argument("--output", type=Path, required=True, help="Output rosbag2 directory (metadata.yaml + .mcap)")
    p.add_argument("--overwrite", action="store_true", help="Replace --output if it already exists")
    p.add_argument("--cameras", nargs="+", default=None, help="Cameras to include e.g. cam0 cam1 cam2 (default: all present)")  # fmt: skip
    p.add_argument("--target_hz", type=float, default=10.0, help="Target frame rate (anchored on real image times)")  # fmt: skip
    p.add_argument("--pose_source", choices=["dense_gt", "dense_slam", "tum"], default="dense_gt")
    p.add_argument("--pose_tum", type=Path, default=None, help="External dense TUM trajectory (FAST-LIVO2 etc.)")  # fmt: skip
    p.add_argument("--pose_frame", choices=["imu", "lidar", "base"], default="imu", help="Frame the --pose_tum poses are expressed in")  # fmt: skip
    p.add_argument("--undistort_method", choices=["dense", "gt_anchored"], default="dense", help="Dense-trajectory builder for internal pose sources")  # fmt: skip
    p.add_argument("--sensor_yaml", type=Path, default=_DEFAULT_SENSOR_YAML)
    p.add_argument("--rectify_balance", type=float, default=0.0, help="cv2.fisheye rectification balance (0=crop, 1=keep all)")  # fmt: skip
    p.add_argument("--max_cam_sync_ms", type=float, default=None, help="Max image<->frame gap for non-anchor cams (default: sensor.max_time_diff_camera_and_pose)")  # fmt: skip
    p.add_argument("--max_img_lidar_diff_ms", type=float, default=50.0, help="Max frame<->raw-cloud gap for deskew")  # fmt: skip
    p.add_argument("--no_compress", action="store_true", help="Disable MCAP zstd chunk compression")
    p.add_argument("--max_frames", type=int, default=-1, help="Limit number of frames (debug)")
    p.add_argument("--gt_frame_offset", type=float, nargs=7, default=[0, 0, 0, 0, 0, 0, 1], metavar=("tx", "ty", "tz", "qx", "qy", "qz", "qw"))  # fmt: skip
    p.add_argument("--acc_noise", type=float, default=ACC_NOISE)
    p.add_argument("--gyr_noise", type=float, default=GYR_NOISE)
    p.add_argument("--acc_bias_rw", type=float, default=ACC_BIAS_RW)
    p.add_argument("--gyr_bias_rw", type=float, default=GYR_BIAS_RW)
    return p.parse_args()


def _resolve_cameras(args, sensor: Sensor, dataset: OxfordSpiresDataset):
    """Return list of (cam_id, cam_label, frame_id) for the requested cameras."""
    if args.cameras is None:
        ids = [i for i in OxfordSpiresDataset.RAW_CAM_IDS if dataset.get_filepath(f"raw_cam{i}").is_dir()]
    else:
        ids = []
        for tok in args.cameras:
            digits = "".join(ch for ch in tok if ch.isdigit())
            if digits == "":
                raise ValueError(f"cannot parse camera '{tok}' (use cam0/cam1/cam2)")
            ids.append(int(digits))
    out = []
    for i in ids:
        if i >= len(sensor.cameras):
            raise ValueError(f"camera index {i} not in sensor.yaml ({len(sensor.cameras)} cameras)")
        out.append((i, sensor.cameras[i].label, f"cam{i}"))
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = get_args()
    dataset = OxfordSpiresDataset(args.seq_dir)

    with open(args.sensor_yaml) as f:
        sensor = Sensor(**yaml.safe_load(f)["sensor"])

    cameras = _resolve_cameras(args, sensor, dataset)
    logger.info(f"Cameras: {[c[2] for c in cameras]}")
    cam_sync_ns = int((args.max_cam_sync_ms if args.max_cam_sync_ms is not None
                       else sensor.max_time_diff_camera_and_pose * 1e3) * 1e6)
    lidar_tol_ns = int(args.max_img_lidar_diff_ms * 1e6)

    # 1. Dense world trajectory (T_WB) and lidar-frame trajectory (T_WL) for deskew.
    dense_ts, dense_wb = build_dense_wb(args, dataset, sensor)
    if len(dense_ts) < 2:
        raise RuntimeError("Trajectory has < 2 poses; cannot interpolate")
    T_BL_mat = sensor.T_base_lidar  # maps lidar -> base
    dense_wl = [T @ T_BL_mat for T in dense_wb]
    buf_wb = PoseBuffer(dense_ts, dense_wb)
    buf_wl = PoseBuffer(dense_ts, dense_wl)
    t_min, t_max = dense_ts[0], dense_ts[-1]

    # 2. Rectification maps + per-camera image indices.
    rect = {c[0]: RectifiedCamera(sensor, c[1], args.rectify_balance) for c in cameras}
    cam_index = {c[0]: _load_cam_index(dataset, c[0]) for c in cameras}
    for cam_id, label, frame in cameras:
        logger.info(f"  {frame} ({label}): {len(cam_index[cam_id][0])} images")

    # 3. Frame times: decimate the anchor (first) camera's real capture times to target_hz.
    anchor_id = cameras[0][0]
    frame_times = _decimate(cam_index[anchor_id][0], t_min, t_max, args.target_hz)
    if args.max_frames >= 0:
        frame_times = frame_times[: args.max_frames]
    logger.info(f"Frames: {len(frame_times)} @ ~{args.target_hz} Hz "
                f"(trajectory span {(t_max - t_min) * 1e-9:.1f}s)")

    # 4. Static transforms (base->lidar, base->cam{i}); tf represents child pose in parent.
    static_tfs = [(sensor.T_base_lidar, "base", "lidar")]
    for cam_id, label, frame in cameras:
        T_base_cam = sensor.tf.get_transform(label, "base")  # maps cam -> base = pose of cam in base
        static_tfs.append((T_base_cam, "base", frame))

    # 5. Write the bag (rosbag2 MCAP directory).
    writer = Ros2BagWriter(args.output, compress=not args.no_compress, overwrite=args.overwrite)
    stats = {"frames": 0, "images": 0, "clouds": 0, "no_cloud": 0, "no_image": 0}
    try:
        # tf_static once, just before the first frame.
        writer.write_tf(
            "/tf_static",
            [writer.transform_stamped(T, par, ch, frame_times[0]) for T, par, ch in static_tfs],
            frame_times[0],
        )

        for t in tqdm(frame_times, desc="Writing frames"):
            # 5a. Pose: map->base at exactly t.
            T_wb = buf_wb.interpolate_batch(np.array([t]))[0]
            writer.write_tf("/tf", [writer.transform_stamped(T_wb, "map", "base", t)], t)

            # 5b. Images (+ camera_info) per camera.
            wrote_image = False
            for cam_id, label, frame in cameras:
                sorted_ns, by_ns = cam_index[cam_id]
                img_ns = t if cam_id == anchor_id else _nearest(sorted_ns, t, cam_sync_ns)
                if img_ns is None or img_ns not in by_ns:
                    stats["no_image"] += 1
                    continue
                rgb = rect[cam_id].rectify_rgb(by_ns[img_ns])
                if rgb is None:
                    stats["no_image"] += 1
                    continue
                writer.write_image(f"/cam{cam_id}/image_rect", rgb, t, frame)
                writer.write_camera_info(
                    f"/cam{cam_id}/camera_info", rect[cam_id].K_rect, rect[cam_id].w, rect[cam_id].h, t, frame
                )
                stats["images"] += 1
                wrote_image = True

            # 5c. Deskewed cloud (in lidar frame at t).
            raw_path = dataset.find_raw_cloud(t, tol_ns=lidar_tol_ns)
            if raw_path is not None:
                raw_cloud, _ = read_pcd_binary(raw_path)
                raw_cloud = filter_by_range(raw_cloud)
                corrected = undistort_cloud(raw_cloud, buf_wl, t)
                names = corrected.dtype.names
                inten = (corrected["intensity"].astype(np.float32) if "intensity" in names
                         else np.zeros(len(corrected), dtype=np.float32))
                xyzi = np.column_stack([corrected["x"], corrected["y"], corrected["z"], inten]).astype(np.float32)
                writer.write_pointcloud("/points_deskewed", xyzi, t, "lidar")
                stats["clouds"] += 1
            else:
                stats["no_cloud"] += 1

            if wrote_image:
                stats["frames"] += 1
    finally:
        writer.close()

    logger.info(
        f"\nDone -> {args.output}\n"
        f"  frames with >=1 image: {stats['frames']}\n"
        f"  images: {stats['images']}, clouds: {stats['clouds']}\n"
        f"  frames missing a cloud: {stats['no_cloud']}, missing a camera image: {stats['no_image']}"
    )


if __name__ == "__main__":
    main()
