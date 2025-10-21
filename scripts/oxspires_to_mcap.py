#!/usr/bin/env python3
import re
import shutil
from pathlib import Path

import open3d as o3d
import yaml
from huggingface_hub import snapshot_download
from tqdm.auto import tqdm


from oxspires_tools.depth.main import get_depth_from_cloud
from oxspires_tools.depth.utils import save_projection_outputs
from oxspires_tools.sensor import Sensor
from oxspires_tools.utils import get_image_pcd_sync_pair, unzip_files, get_transforms

import numpy as np
from decimal import Decimal, ROUND_FLOOR
from foxglove_schemas_protobuf.CompressedImage_pb2 import CompressedImage
from foxglove_schemas_protobuf.PackedElementField_pb2 import PackedElementField
from foxglove_schemas_protobuf.PointCloud_pb2 import PointCloud
from google.protobuf.timestamp_pb2 import Timestamp
from mcap_protobuf.writer import Writer

def to_ns(sec: Decimal) -> int:
    return int(sec * Decimal(1_000_000_000))

def timestamp(time_ns: int) -> Timestamp:
    return Timestamp(seconds=time_ns // 1_000_000_000, nanos=time_ns % 1_000_000_000)

def project_lidar_to_fisheye(
    sensor,
    project_dir: str,
    depth_dir: str,
    normal_dir: str,
    camera_topics_labelled: dict,
    image_folder_path: str,
    image_folder_name: str,
    depth_pose_format: str,
    slam_individual_clouds_new_path: str,
    is_euclidean: bool,
    accum_length: int,
    max_time_diff_camera_and_pose: float,
    depth_pose_path: str = None,
    image_ext: str = ".jpg",  # image extension
    depth_factor: float = 256.0,  # depth encoding factor: (depth*depth_encode_factor).astype(np.uint16)",
    save_overlay: bool = True,
    save_normal_map: bool = True,
    pose_scale_factor: float = 1.0,  # not 1 if colmap pose
    camera_model: str = "OPENCV_FISHEYE",
):
    # args = get_args()
    # Project dir
    proj_dir = Path(project_dir).expanduser()

    if is_euclidean:
        print("Depth is euclidean: L2 distance between points and camera")
    else:
        print("Depth is not euclidean: z_value")
    # Path settings
    # pcd_dir = proj_dir / "individual_clouds"
    # image_dir = proj_dir / "images"
    overlay_dir = proj_dir / (depth_dir + "_overlay")
    output_depth_dir = proj_dir / depth_dir
    if output_depth_dir.exists():
        shutil.rmtree(output_depth_dir)
    if save_overlay and overlay_dir.exists():
        shutil.rmtree(overlay_dir)
    output_depth_dir.mkdir(parents=True)

    if save_normal_map:
        output_normal_dir = proj_dir / normal_dir
        if output_normal_dir.exists():
            shutil.rmtree(output_normal_dir)
        output_normal_dir.mkdir(parents=True)

    image_ext = image_ext if image_ext[0] == "." else f".{image_ext}"
    cam_subdirs = list(camera_topics_labelled.values())
    target_cam_names = list(camera_topics_labelled.keys())

    # Loop over each camera
    for subdir, cam_name in zip(cam_subdirs, target_cam_names):
        print(f"Processing {cam_name} in {subdir} ...")
        # Transformation from base to camera (clouds in individual_clouds are base coordinates)
        # T_cam_lidar = np.linalg.inv(Ts[f"base_{cam_name}"]) @ Ts[f"base_{lidar_name}"]
        K, D, h, w, fov_deg, _ = sensor.get_params_for_depth(cam_name, depth_pose_format, depth_pose_path)
        T_cam_base = sensor.tf.get_transform("base", cam_name)

        # Setup input dir
        target_image_subdir = Path(image_folder_path) / subdir
        target_depth_subdir = Path(output_depth_dir) / subdir
        target_depth_subdir.mkdir(parents=True, exist_ok=True)
        if save_normal_map:
            target_normal_subdir = Path(output_normal_dir) / subdir
            target_normal_subdir.mkdir(parents=True, exist_ok=True)
        if save_overlay:
            target_overlay_subdir = Path(overlay_dir) / subdir
            target_overlay_subdir.mkdir(parents=True, exist_ok=True)

        # Project lidar points on images and  save as 16 bit depth
        print(f"Target image directory: {target_image_subdir}")
        print(f"Target depth directory: {target_depth_subdir}")

        # Get image and pcd sync pairs
        image_pcd_pairs = get_image_pcd_sync_pair(
            target_image_subdir,
            slam_individual_clouds_new_path,
            image_ext,
            max_time_diff_camera_and_pose,
        )

        # Loop for one camera
        print(f"Fov: {fov_deg}")
        # load all lidar poses as T_WB, so assume vilens-processed lidar in base frame
        # T_base_cam = np.linalg.inv(T_cam_base)
        # T_WBs = get_transforms(
        #     depth_pose_path,
        #     depth_pose_format,
        #     pose_scale_factor,
        #     T_base_cam,
        #     subdir,
        #     image_folder_name,
        #     frame="base",
        #     visualise=False,
        # )
        for image_path, pcd_path, diff in tqdm(image_pcd_pairs):
            print(f"Processing {image_path} and {pcd_path} with diff={diff:.3f} sec")
            # Load pointclouds
            pcd = o3d.io.read_point_cloud(pcd_path.as_posix())
            # pcd = get_accumulated_pcd(
            #     pcd_path,
            #     T_WBs,
            #     accumulation_length=accum_length,
            #     max_time_diff_camera_and_pose=max_time_diff_camera_and_pose,
            # )
            if pcd is None:
                if accum_length == 0:
                    print(f"{pcd_path} pose not found")
                    continue
                else:
                    raise RuntimeError(f"{pcd_path} pose not found")
            # check if point cloud is empty
            if len(pcd.points) == 0:
                print(f"{pcd_path} is empty")
                continue
            # Transform points into camera coordinates
            pcd.transform(T_cam_base)  # transform lidar points from base to camera frame
            depth, normal = get_depth_from_cloud(pcd, K, D, w, h, fov_deg, camera_model, depth_factor, is_euclidean)
            save_projection_outputs(
                depth,
                normal,
                image_path,
                save_depth_path=(target_depth_subdir / (image_path.stem + ".png")).as_posix(),
                save_normal_path=(target_normal_subdir / (image_path.stem + ".png")).as_posix(),
                save_overlay_path=(target_overlay_subdir / (image_path.stem + ".jpg")).as_posix(),
            )

def image_dir_to_mcap(image_dir: str,
                      camera_topics_labelled: dict, 
                      out_dir: str,
                      image_ext: str = ".jpg",  # image extension
                      ):
    """Image path should be the dir to folder containing all 3 alphasense image directories (i.e .../colmap)"""

    image_ext = image_ext if image_ext[0] == "." else f".{image_ext}"
    cam_subdirs = list(camera_topics_labelled.values())
    target_cam_names = list(camera_topics_labelled.keys())
    
    for subdir, cam_name in zip(cam_subdirs, target_cam_names):

        print(f"\n[Oxspires-MCAP] Processing images for {cam_name} in {subdir} ...")

        target_image_subdir = Path(image_dir) / subdir
        print(f"Target image directory: {target_image_subdir}")

        output_mcap_path = Path(out_dir) / f"{cam_name}.mcap"
        print(f"Output MCAP path: {output_mcap_path}")

        with open(output_mcap_path, "wb") as f, Writer(f) as mcap_writer:
            imgs = sorted(target_image_subdir.glob(f"*{image_ext}"),
                  key=lambda p: Decimal(p.stem))  # numeric sort
            for img in tqdm(imgs):
                img_data = img.read_bytes()
                ts_s = Decimal(img.stem)
                ts_ns = to_ns(ts_s)

                img_msg = CompressedImage(
                    timestamp=timestamp(ts_ns),
                    frame_id=cam_name,
                    data=img_data,
                    format="jpeg",
                )

                mcap_writer.write_message(
                    topic=f"/{cam_name}/image/compressed",
                    message=img_msg,
                    log_time=ts_ns,
                    publish_time=ts_ns,
                )

def depth_dir_to_mcap(depth_dir: str, 
                      out_dir: str):
    # TODO handle all cameras
    pass

def parse_pcd_header(file_handle):
    """
    Parse PCD header and return metadata.
    
    Returns:
        dict: Contains 'num_points' and 'header_end_pos'
    """
    header_info = {}
    
    while True:
        pos = file_handle.tell()
        line = file_handle.readline().decode('utf-8').strip()
        
        if line.startswith('WIDTH'):
            header_info['num_points'] = int(line.split()[1])
        elif line.startswith('DATA'):
            # DATA line marks end of header
            header_info['header_end_pos'] = file_handle.tell()
            break
    
    return header_info

def pcd_dir_to_mcap(pcd_dir: str,
                    out_dir: str):
    print(f"\n[Oxspires-MCAP] Processing PCDs in {pcd_dir} ...")
    
    output_mcap_path = Path(out_dir) / f"pcd.mcap"
    output_mcap_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Output MCAP path: {output_mcap_path}")

    # Handle fields
    f32 = PackedElementField.FLOAT32
    fields = [
        PackedElementField(name="x", offset=0*4, type=f32),
        PackedElementField(name="y", offset=1*4, type=f32),
        PackedElementField(name="z", offset=2*4, type=f32),
        PackedElementField(name="intensity", offset=3*4, type=f32),
        PackedElementField(name="normal_x", offset=4*4, type=f32),
        PackedElementField(name="normal_y", offset=5*4, type=f32),
        PackedElementField(name="normal_z", offset=6*4, type=f32),
        PackedElementField(name="curvature", offset=7*4, type=f32),
    ]

    point_stride = 8 * 4  # 8 fields, each 4 bytes (float32)

    with open(output_mcap_path, "wb") as f, Writer(f) as mcap_writer:
        pcds = sorted(list(Path(pcd_dir).glob("*pcd")))
        for pcd in tqdm(pcds):
            ret = re.findall(r"\d+", pcd.name)
            if len(ret) < 2:
                raise ValueError(f"Could not extract timestamp from {pcd}")
            ts_s = Decimal(".".join(ret))
            ts_ns = to_ns(ts_s)

            with open(pcd, "rb") as f:
                # Parse header to get number of points
                header_info = parse_pcd_header(f)
                num_points = header_info['num_points']
                
                # Handle corrupt data
                data = f.read()
                actual_bytes = len(data)
                actual_num_points = actual_bytes // point_stride

                if actual_bytes == 0:
                    print(f"Warning: no binary point data found in {pcd.name}")
                    continue
                if actual_bytes % point_stride != 0:
                    print(
                        f"Warning: binary size {actual_bytes} is not a multiple of point stride {point_stride} in {pcd.name}; truncating to whole points"
                    )
                if actual_num_points != num_points:
                    print(
                        f"Warning: header num_points={num_points} but actual points based on data={actual_num_points} in {pcd.name}; using actual"
                    )
                    num_points = actual_num_points

                data = data[: num_points * point_stride]

                msg = PointCloud(
                    timestamp=timestamp(ts_ns),
                    frame_id="base",
                    pose=None,
                    fields=fields,
                    point_stride=point_stride,
                    data=data,
                )

                mcap_writer.write_message(
                    topic="/lidar/points",
                    message=msg,
                    log_time=ts_ns,
                    publish_time=ts_ns,
                )

def poses_to_mcap(
        vilens_path: str,
        image_ext: str = ".jpg",  # image extension
        camera_topics_labelled = dict,
        depth_pose_format = str, # 
        out_dir = str,
        ):

    output_mcap_path = Path(out_dir) / f"poses.mcap"
    output_mcap_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Output MCAP path: {output_mcap_path}")

    image_ext = image_ext if image_ext[0] == "." else f".{image_ext}"
    cam_subdirs = list(camera_topics_labelled.values())
    target_cam_names = list(camera_topics_labelled.keys())

    # Loop over cameras, converting poses to mcap
    for subdir, cam_name in zip(cam_subdirs, target_cam_names):
        print(f"[Oxspires-MCAP] Processing poses for {cam_name} in {subdir} ...")

        T_cam_base = sensor.tf.get_transform("base", cam_name)
        T_base_cam = np.linalg.inv(T_cam_base)
        T_WBs = get_transforms(
            vilens_path,
            depth_pose_format,
            1.0,  # scale_factor not 1 if colmap pose,
            T_base_cam,
            subdir,
            "images",
            frame="base",
            visualise=False,
        )     

        T_WCs = {}
        for ts_s, T_WB in T_WBs.items():
            T_WC = T_WB @ T_cam_base
            T_WCs[ts_s] = T_WC

    

def create_and_combine_mcap_files(
        sensor = Sensor,
        project_dir = str, 
        image_dir = str, 
        pcd_dir = str, 
        depth_dir = str,
        ):
    # combine depth, pcd, poses mcap files into one

    proj_dir = Path(project_dir).expanduser()
    mcap_dir = proj_dir / "mcap"
    if mcap_dir.exists():
        print(f"Removing existing mcap dir: {mcap_dir}")
        shutil.rmtree(mcap_dir)
    mcap_dir.mkdir(parents=True)

    vilens_path = proj_dir.parent / "trajectory/slam-poses.csv" # TODO move out of trajectory to vilens-slam
    if vilens_path.exists():
        print(f"Found vilens file: {vilens_path}")
    else:
        print(f"Vilens file not found (expected at): {vilens_path}")

    # image_dir_to_mcap(image_dir=image_dir,
    #                   camera_topics_labelled=sensor.camera_topics_labelled,
    #                   out_dir=mcap_dir)
    # depth_dir_to_mcap(depth_dir, mcap_dir)
    # pcd_dir_to_mcap(pcd_dir, mcap_dir)
    poses_to_mcap(
        vilens_path=vilens_path,
        image_ext = ".jpg",
        camera_topics_labelled=sensor.camera_topics_labelled,
        depth_pose_format="vilens_slam",
        out_dir = mcap_dir
    )
    pass


if __name__ == "__main__":
    config_yaml_path = Path("/home/docker_dev/oxford_spires_dataset/config/sensor.yaml")
    with open(config_yaml_path, "r") as f:
        yaml_data = yaml.safe_load(f)
    sensor = Sensor(**yaml_data["sensor"])

    hf_repo_id = "ori-drs/oxford_spires_dataset"
    download_patterns = [
        "sequences/2024-03-18-christ-church-01/processed/vilens-slam/undist-clouds.zip",
        "sequences/2024-03-18-christ-church-01/processed/colmap/images.zip",
        "sequences/2024-03-18-christ-church-01/processed/trajectory/vilens-slam-tum.txt",
    ]
    local_dir = Path(__file__).parent.parent / "data" / "hf"
    # for pattern in download_patterns:
    #     snapshot_download(
    #         repo_id=hf_repo_id,
    #         allow_patterns=pattern,
    #         local_dir=local_dir,
    #         repo_type="dataset",
    #         use_auth_token=False,
    #     )
    # zip_files = list(Path(local_dir).rglob("*.zip"))
    # unzip_files(zip_files)
    # # remove the zip files after unzipping
    # for zip_file in zip_files:
    #     zip_file.unlink()

    # project_lidar_to_fisheye(
    #     sensor=sensor,
    #     project_dir=str(local_dir/ "sequences/2024-03-18-christ-church-01/processed/oxspires_tools_outputs"),
    #     depth_dir="depths_euc_accum_0",
    #     normal_dir="normals_euc_accum_0",
    #     camera_topics_labelled=sensor.camera_topics_labelled,
    #     image_folder_path=str(local_dir / "sequences/2024-03-18-christ-church-01/processed/colmap"),
    #     image_folder_name="images",
    #     # depth_pose_path=str(local_dir / "sequences/2024-03-18-christ-church-01/processed/colmap/transforms_colmap_scaled.json"),
    #     depth_pose_format="vilens_slam",
    #     slam_individual_clouds_new_path=str(local_dir / "sequences/2024-03-18-christ-church-01/processed/vilens-slam/undist-clouds"),
    #     is_euclidean=True,
    #     accum_length=0,
    #     max_time_diff_camera_and_pose=0.025,
    #     image_ext=".jpg",  # image extension
    #     depth_factor=256.0,  # depth encoding factor: (depth*depth_encode_factor).astype(np.uint16)
    #     save_overlay=True,
    #     save_normal_map=True,
    #     pose_scale_factor=1.0,  # not 1 if colmap pose
    #     camera_model="OPENCV_FISHEYE",
    # )  # fmt: skip

    # TODO unhardcode any paths
    create_and_combine_mcap_files(
        sensor=sensor,
        project_dir=str(local_dir/ "sequences/2024-03-18-christ-church-01/processed/oxspires_tools_outputs"),
        image_dir=str(local_dir / "sequences/2024-03-18-christ-church-01/processed/colmap"),
        pcd_dir=str(local_dir / "sequences/2024-03-18-christ-church-01/processed/vilens-slam/undist-clouds"),
        depth_dir=str(local_dir/ "sequences/2024-03-18-christ-church-01/processed/oxspires_tools_outputs/depths_euc_accum_0"),
    )