"""
Integrate depth images into a TSDF volume for a set of synthetic view
poses based on each key frame's camera pose.
Fit a surface mesh to each integrated TSDF volume by optimising a loss function.

This is one stage of the processing pipeline for https://github.com/mcmhsieh/Smile

SPDX-FileCopyrightText: 2026 Mark Hsieh
SPDX-License-Identifier: MIT
"""

import sys
import builtins
import warnings
import time
import datetime
import argparse
import pathlib
import shutil
import pickle
import shelve
import fractions
import collections
import itertools

import numpy as np
import scipy
import sklearn.cluster
import sklearn.mixture
import rsatoolbox
import skimage
import networkx
import cv2
import open3d as o3d
import torch

# Windows 11 25H2 removed WMIC, so joblib.externals.loky.backend.context.cpu_count() issues
# UserWarning: Could not find the number of physical cores for the following reason: [WinError 2] The system cannot find the file specified
# Workaround by using psutil to set physical_cores_cache
import joblib.externals.loky.backend.context
import psutil
joblib.externals.loky.backend.context.physical_cores_cache = psutil.cpu_count(logical=False)

import IPython
ipython_env = IPython.get_ipython() is not None
spyder_ide = IPython.get_ipython().__class__.__name__ == 'SpyderShell'

import matplotlib
matplotlib.use('qt5agg')
import matplotlib.pyplot as plt
if not spyder_ide:
    # TODO: check whether the system display scaling setting needs to be taken into account
    plt.rcParams['figure.dpi'] = 80.0
    if hasattr(IPython.get_ipython(), 'run_line_magic'):
        IPython.get_ipython().run_line_magic('matplotlib', 'qt')

from cameras import geometric_intrinsic
from image_filtering import rgb_to_gray
from weighting_functions import cauchy, gamma_softplus
from fig_paging import setup_new_fig_page, stash_fig_page

from pipeline_server import start_pipeline_server, post_to_pipeline_server, get_queue_from_pipeline_server


if __name__ == '__main__':

    torch.set_default_device(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

    # %%

    parser = argparse.ArgumentParser()
    parser.add_argument('--working_subdir')
    args = parser.parse_args()
    working_subdir = args.working_subdir
    if working_subdir is None:
        working_subdir_config_path = pathlib.Path(r'../pipeline-workspace/working_subdir.txt')
        with open(working_subdir_config_path, 'r') as config_file:
            working_subdir = config_file.read().rstrip('\n')

    workspace_dirpath = pathlib.Path(r'../pipeline-workspace') / working_subdir
    image_source_dirpath = workspace_dirpath / 'calc_sequential_flow_and_blur'
    input_source_dirpath = workspace_dirpath / 'compute_depth_images'
    output_dirpath = workspace_dirpath / 'integrate_depth_images'

    if output_dirpath.exists():
        shutil.rmtree(output_dirpath)

    start_pipeline_server()
    post_to_pipeline_server((f'{working_subdir} / {output_dirpath.name}', 'waiting'))
    while True:
        pipeline_queue = get_queue_from_pipeline_server()
        print(pipeline_queue)
        if f'{working_subdir} / {input_source_dirpath.name}' not in pipeline_queue:
            break
        time.sleep(10)
    post_to_pipeline_server((f'{working_subdir} / {output_dirpath.name}', 'running'))
    print(get_queue_from_pipeline_server())

    # %%

    input_path = workspace_dirpath / 'stitch_key_frames' / 'stitched_key_frames.pickle'
    with open(input_path, 'rb') as pickle_file:
        data = pickle.load(pickle_file)
        key_frame_indices = data['key_frame_indices']
        key_frame_motion_blurs = data['key_frame_motion_blurs']
        triangulated_idxs_weights = data['triangulated_idxs_weights']
        key_frame_image_sample_points = data['key_frame_image_sample_points']
        key_frame_image_triangulated_point_idxs = data['key_frame_image_triangulated_point_idxs']
        cross_stitch_disparity_confidence_maps = data['cross_stitch_disparity_confidence_maps']
        camera_extrinsics = data['camera_extrinsics']
        camera_intrinsic = data['camera_intrinsic']
        model_triangulated_points = data['model_triangulated_points']
        post_optimise_triangulated_idxs_mask = data['post_optimise_triangulated_idxs_mask']

    # %%

    frame_images = []
    filtered_frame_images = []
    frame_img_masks = []
    for frame_index, frame_time in key_frame_indices:
        filename = f'{frame_time.strftime("%Y%m%d-%H%M%S%f")}.{frame_index:03d}.resized.png'
        frame_images.append(cv2.cvtColor(cv2.imread(image_source_dirpath / filename, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH), cv2.COLOR_BGR2RGB))

        filename = f'{frame_time.strftime("%Y%m%d-%H%M%S%f")}.{frame_index:03d}.filtered.png'
        filtered_frame_images.append(cv2.cvtColor(cv2.imread(image_source_dirpath / filename, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH), cv2.COLOR_BGR2RGB))

        filename = f'{frame_time.strftime("%Y%m%d-%H%M%S%f")}.{frame_index:03d}.mask.png'
        frame_img_masks.append(cv2.imread(image_source_dirpath / filename, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH).astype(bool))

    image_sizes = set([img.shape[1::-1] for img in frame_images])
    assert len(image_sizes) == 1
    image_size = image_sizes.pop()

    # %%

    depth_images_input_path = input_source_dirpath / 'depth_images'
    with shelve.open(depth_images_input_path) as depth_images:
        depth_image_frame_idxs = set(map(int, depth_images.keys()))

    for rgbd_frame_idx in depth_image_frame_idxs:
        with shelve.open(depth_images_input_path) as depth_images:
            frame_depth_images = depth_images[str(rgbd_frame_idx)]
        for depth_img, normal_img, confidence_map in frame_depth_images.values():
            assert np.sum(depth_img <= 0) == 0
            assert np.sum(depth_img > 30) == 0

    # %%

    def visualise_geometries(geometries):
        vis = o3d.visualization.Visualizer()
        vis.create_window(width=1024, height=768, left=200, top=200)

        axes_geometry = o3d.geometry.LineSet(o3d.utility.Vector3dVector([[0, 0, 0],
                                                                         [1, 0, 0],
                                                                         [0, 1, 0],
                                                                         [0, 0, 1]]),
                                             o3d.utility.Vector2iVector([[0, 1], [0, 2], [0, 3]]))
        axes_geometry.scale(20, [0, 0, 0])
        axes_geometry.colors = o3d.utility.Vector3dVector([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        vis.add_geometry(axes_geometry, reset_bounding_box=True)

        ctr = vis.get_view_control()
        ctr.set_lookat([0, 0, 0])
        ctr.set_up([0, -1, 0])
        # vector from the lookat point to the camera
        # make gaze from the camera to lookat point left-ward and down-ward
        ctr.set_front([0.5, -0.5, -0.5])
        ctr.set_zoom(1.0)
        ctr.set_constant_z_far(200.0)

        for prev_camera_extrinsic, camera_extrinsic in zip([None] + camera_extrinsics[:-1], camera_extrinsics):
            # The extrinsic matrix transforms from world coordinates to camera coordinates
            camera_lines = o3d.geometry.LineSet.create_camera_visualization(view_width_px=image_size[0], view_height_px=image_size[1],
                                                                            intrinsic=geometric_intrinsic(camera_intrinsic),
                                                                            extrinsic=camera_extrinsic)
            camera_lines.paint_uniform_color([0, 0.5, 1])
            if prev_camera_extrinsic is not None:
                camera_lines.points = o3d.utility.Vector3dVector(np.vstack([camera_lines.points,
                                                                            np.linalg.inv(prev_camera_extrinsic)[:3, 3],
                                                                            np.linalg.inv(camera_extrinsic)[:3, 3]]))
                camera_lines.lines = o3d.utility.Vector2iVector(np.vstack([camera_lines.lines,
                                                                           [len(camera_lines.points) - 2, len(camera_lines.points) - 1]]))
                camera_lines.colors = o3d.utility.Vector3dVector(np.vstack([camera_lines.colors,
                                                                            [1, 0, 0.5]]))
            vis.add_geometry(camera_lines, reset_bounding_box=False)

        for geometry in geometries:
            if isinstance(geometry, (o3d.geometry.PointCloud, o3d.geometry.TriangleMesh)):
                geometry = geometry.crop(o3d.geometry.AxisAlignedBoundingBox([-100, -100, -100], [100, 100, 100]))
            vis.add_geometry(geometry, reset_bounding_box=False)

        view_status = vis.get_view_status()
        view_status_time = time.monotonic()
        visualisation_idle_timeout = 60
        while True:
            close_vis = not vis.poll_events()
            vis.update_renderer()
            new_view_status = vis.get_view_status()
            if new_view_status != view_status:
                view_status = new_view_status
                view_status_time = time.monotonic()
            elif time.monotonic() > view_status_time + visualisation_idle_timeout:
                close_vis = True
            if close_vis:
                break

        vis.destroy_window()

    # %%

    """
    # TODO: select representative triangulated points using octree

    valid_mask = np.all(np.isfinite(model_triangulated_points[:3, :]), axis=0)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(model_triangulated_points[:3, valid_mask].T))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=64))
    #pcd.orient_normals_to_align_with_direction(orientation_reference=np.array([0, 0, -1]))
    # https://github.com/isl-org/Open3D/blob/v0.18.0/cpp/open3d/geometry/PointCloud.h
    # Function to consistently orient estimated normals based on consistent tangent planes as described in Hoppe et al.,
    # "Surface Reconstruction from Unorganized Points", 1992.
    # Further details on parameters are described in Piazza, Valentini, Varetti, "Mesh Reconstruction from Point Cloud", 2023.
    #  - k: k nearest neighbour for graph reconstruction for normal propagation.
    #  - lambda: penalty constant on the distance of a point from the tangent plane
    #  - cos_alpha_tol: threshold that defines the amplitude of the cone spanned by the reference normal
    # pcd.orient_normals_consistent_tangent_plane tends to invert normals for points not fully aligned with the primary surface
    #pcd.orient_normals_consistent_tangent_plane(**{'k': 30, 'lambda': 0.0, 'cos_alpha_tol': 1.0})
    #if np.mean(np.array(pcd.normals)[:, 2]) > 0:
    #    pcd.normals = o3d.utility.Vector3dVector(-np.array(pcd.normals))
    pcd_points = np.array(pcd.points).T
    pcd_normals = np.array(pcd.normals).T
    normal_ray_alignment = np.zeros((np.sum(valid_mask),), dtype=np.float32)
    for image_to_triangulated_point_idxs, camera_extrinsic in zip(key_frame_image_triangulated_point_idxs,
                                                                  camera_extrinsics):
        triangulated_image_idxs = np.where(image_to_triangulated_point_idxs >= 0)[0]
        triangulated_point_idxs = image_to_triangulated_point_idxs[triangulated_image_idxs]
        image_points_weights = np.zeros((model_triangulated_points.shape[1],), dtype=np.float32)
        image_points_weights[triangulated_point_idxs] = 1

        R = camera_extrinsic[:3, :3]
        t = camera_extrinsic[:3, 3:]
        object_points = R @ pcd_points + t
        object_normals = R @ pcd_normals

        object_point_ray = object_points / np.clip(np.linalg.norm(object_points, axis=0), 1e-6, np.inf)
        normal_ray_alignment += np.sum(object_point_ray * object_normals, axis=0) * image_points_weights[valid_mask]
    pcd.normals = o3d.utility.Vector3dVector((pcd_normals * -np.sign(normal_ray_alignment)).T)
    assert np.allclose(np.linalg.norm(np.array(pcd.normals), axis=1), 1)

    model_triangulated_normals = np.full((3, model_triangulated_points.shape[1]), fill_value=np.nan, dtype=np.float32)
    model_triangulated_normals[:, valid_mask] = np.array(pcd.normals).T

    ray_normal_loss = []
    for camera_extrinsic in camera_extrinsics:
        triangulated_points = camera_extrinsic[:3, :3] @ model_triangulated_points[:3, :] + camera_extrinsic[:3, 3:]
        triangulated_normals = camera_extrinsic[:3, :3] @ model_triangulated_normals
        camera_rays = triangulated_points / np.clip(np.linalg.norm(triangulated_points, axis=0), 1e-6, np.inf)
        ray_normal_angles = np.arccos(np.clip(np.sum(-triangulated_normals * camera_rays, axis=0), -1, 1))
        ray_normal_loss.append(0.5 * (1 + scipy.special.erf((ray_normal_angles - 8 / 12 * np.pi) / (np.pi / 12))))
    ray_normal_loss = np.array(ray_normal_loss)
    """

    # %%

    """
    interframe_angles = []
    interframe_normal_loss = []
    interframe_triangulated_overlap = []
    for primary_frame_idx, primary_frame_camera_extrinsic in enumerate(camera_extrinsics):
        interframe_angles.append([])
        interframe_normal_loss.append([])
        interframe_triangulated_overlap.append([])
        for secondary_frame_idx, secondary_frame_camera_extrinsic in enumerate(camera_extrinsics):
            camera_transform = secondary_frame_camera_extrinsic @ np.linalg.inv(primary_frame_camera_extrinsic)

            rvec, _ = cv2.Rodrigues(camera_transform[:3, :3])
            # Ignore rotation around the z-axis (in the primary frame of reference)
            interframe_angles[-1].append(np.linalg.norm(rvec[:2]))

            # Extract the indices of the common set of triangulated points between the primary and secondary frames
            xsc, ysc = key_frame_image_sample_points[primary_frame_idx]
            primary_image_points = np.vstack([xsc, ysc])
            primary_image_to_triangulated_point_idxs = key_frame_image_triangulated_point_idxs[primary_frame_idx]
            primary_triangulated_image_idxs = np.where(primary_image_to_triangulated_point_idxs >= 0)[0]
            primary_triangulated_idxs = primary_image_to_triangulated_point_idxs[primary_triangulated_image_idxs]
            valid_mask = np.all(np.isfinite(model_triangulated_points[:3, primary_triangulated_idxs]), axis=0)
            primary_triangulated_image_idxs = primary_triangulated_image_idxs[valid_mask]
            primary_triangulated_idxs = primary_triangulated_idxs[valid_mask]
            primary_triangulated_idxs_to_image_idxs = dict(zip(primary_triangulated_idxs, primary_triangulated_image_idxs))

            secondary_image_to_triangulated_point_idxs = key_frame_image_triangulated_point_idxs[secondary_frame_idx]
            secondary_triangulated_image_idxs = np.where(secondary_image_to_triangulated_point_idxs >= 0)[0]
            secondary_triangulated_idxs = secondary_image_to_triangulated_point_idxs[secondary_triangulated_image_idxs]

            common_triangulated_idxs = np.array(list(set(list(primary_triangulated_idxs)) & set(list(secondary_triangulated_idxs))), dtype=int)

            if len(common_triangulated_idxs) > 0:
                interframe_normal_loss[-1].append(np.sqrt(np.mean(np.power(np.maximum(ray_normal_loss[secondary_frame_idx, common_triangulated_idxs]
                                                                                      - ray_normal_loss[primary_frame_idx, common_triangulated_idxs], 0), 2))))
            else:
                interframe_normal_loss[-1].append(np.nan)

            primary_triangulated_image_idxs = list(map(primary_triangulated_idxs_to_image_idxs.get, common_triangulated_idxs))
            primary_triangulated_image_points = primary_image_points[:, primary_triangulated_image_idxs].T

            pad_width = 16
            image_mask = np.full(np.array(image_size[::-1]) + pad_width * 2, fill_value=0, dtype=np.uint8)
            image_points = np.round(primary_triangulated_image_points).astype(int) + pad_width
            image_mask[image_points[:, 1], image_points[:, 0]] = 1

            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
            image_mask = cv2.morphologyEx(image_mask, op=cv2.MORPH_CLOSE, kernel=kernel,
                                          iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0)

            image_mask_idxs = np.where(image_mask[pad_width:-pad_width, pad_width:-pad_width])

            interframe_triangulated_overlap[-1].append(np.array(image_mask_idxs).shape[1] / np.prod(image_size))

    interframe_angles = np.array(interframe_angles)
    interframe_normal_loss = np.array(interframe_normal_loss)
    interframe_triangulated_overlap = np.array(interframe_triangulated_overlap)

    plt.figure('Interframe dissimilarities', figsize=(16, 10))
    plt.clf()
    ax = plt.subplot(2, 3, 1)
    plt.imshow(interframe_angles)
    plt.title('interframe_angles')
    ax = plt.subplot(2, 3, 2, sharex=ax, sharey=ax)
    vmaxabs = np.max(np.abs(interframe_normal_loss))
    plt.imshow(interframe_normal_loss, vmin=-vmaxabs, vmax=vmaxabs, cmap='seismic')
    plt.title('interframe_normal_loss')
    ax = plt.subplot(2, 3, 3, sharex=ax, sharey=ax)
    plt.imshow(interframe_triangulated_overlap, vmin=0, vmax=1, cmap='jet', interpolation='none')
    plt.title('interframe_triangulated_overlap')
    plt.subplot(2, 3, 3)
    plt.tight_layout()
    """

    # %%

    interframe_angles = []
    interframe_orbit_arc_curvature = []
    interframe_triangulated_overlap = []
    for primary_frame_idx, primary_frame_camera_extrinsic in enumerate(camera_extrinsics):
        interframe_angles.append([])
        interframe_orbit_arc_curvature.append([])
        interframe_triangulated_overlap.append([])
        for secondary_frame_idx, secondary_frame_camera_extrinsic in enumerate(camera_extrinsics):
            camera_transform = secondary_frame_camera_extrinsic @ np.linalg.inv(primary_frame_camera_extrinsic)

            rvec, _ = cv2.Rodrigues(camera_transform[:3, :3])
            # Ignore rotation around the z-axis (in the primary frame of reference)
            interframe_angles[-1].append(np.linalg.norm(rvec[:2]))

            R = camera_transform[:3, :3]
            t = camera_transform[:3, 3:]
            # The primary image plane origin is located in the secondary frame at R @ [0, 0, 0] + t = t.
            # In the secondary frame, the z = t plane (parallel to secondary image plane) intersects the z axis at [0, 0, t[2]].
            # Transform [0, 0, t[2]] back to the primary frame where positive z / depth values correspond to
            # the degree of curvature of camera arc movement in orbit around the object in view.
            # Conversely, zero and negative z / depth values correspond to panoramic sweep / pan camera movement.
            interframe_orbit_arc_curvature[-1].append((R.T @ np.array([[0, 2, t[2, 0]]]).T - R.T @ t)[2, 0])

            # Extract the indices of the common set of triangulated points between the primary and secondary frames
            xsc, ysc = key_frame_image_sample_points[primary_frame_idx]
            primary_image_points = np.vstack([xsc, ysc])
            primary_image_to_triangulated_point_idxs = key_frame_image_triangulated_point_idxs[primary_frame_idx]
            primary_triangulated_image_idxs = np.where(primary_image_to_triangulated_point_idxs >= 0)[0]
            primary_triangulated_idxs = primary_image_to_triangulated_point_idxs[primary_triangulated_image_idxs]
            valid_mask = np.all(np.isfinite(model_triangulated_points[:3, primary_triangulated_idxs]), axis=0)
            primary_triangulated_image_idxs = primary_triangulated_image_idxs[valid_mask]
            primary_triangulated_idxs = primary_triangulated_idxs[valid_mask]
            primary_triangulated_idxs_to_image_idxs = dict(zip(primary_triangulated_idxs, primary_triangulated_image_idxs))

            secondary_image_to_triangulated_point_idxs = key_frame_image_triangulated_point_idxs[secondary_frame_idx]
            secondary_triangulated_image_idxs = np.where(secondary_image_to_triangulated_point_idxs >= 0)[0]
            secondary_triangulated_idxs = secondary_image_to_triangulated_point_idxs[secondary_triangulated_image_idxs]

            common_triangulated_idxs = np.array(list(set(list(primary_triangulated_idxs)) & set(list(secondary_triangulated_idxs))), dtype=int)

            primary_triangulated_image_idxs = list(map(primary_triangulated_idxs_to_image_idxs.get, common_triangulated_idxs))
            primary_triangulated_image_points = primary_image_points[:, primary_triangulated_image_idxs].T

            pad_width = 16
            image_mask = np.full(np.array(image_size[::-1]) + pad_width * 2, fill_value=0, dtype=np.uint8)
            image_points = np.round(primary_triangulated_image_points).astype(int) + pad_width
            image_mask[image_points[:, 1], image_points[:, 0]] = 1

            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
            image_mask = cv2.morphologyEx(image_mask, op=cv2.MORPH_CLOSE, kernel=kernel,
                                          iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0)

            image_mask_idxs = np.where(image_mask[pad_width:-pad_width, pad_width:-pad_width])

            interframe_triangulated_overlap[-1].append(np.array(image_mask_idxs).shape[1] / np.prod(image_size))

    interframe_angles = np.array(interframe_angles)
    interframe_orbit_arc_curvature = np.array(interframe_orbit_arc_curvature)
    interframe_triangulated_overlap = np.array(interframe_triangulated_overlap)

    if ipython_env:
        plt.figure('Interframe dissimilarities', figsize=(16, 10))
        plt.clf()
        ax = plt.subplot(2, 3, 1)
        plt.imshow(interframe_angles)
        plt.title('interframe_angles')
        ax = plt.subplot(2, 3, 2, sharex=ax, sharey=ax)
        vmaxabs = np.max(np.abs(interframe_orbit_arc_curvature))
        plt.imshow(interframe_orbit_arc_curvature, vmin=-vmaxabs, vmax=vmaxabs, cmap='seismic')
        plt.title('interframe_orbit_arc_curvature')
        ax = plt.subplot(2, 3, 3, sharex=ax, sharey=ax)
        plt.imshow(interframe_triangulated_overlap, vmin=0, vmax=1, cmap='jet', interpolation='none')
        plt.title('interframe_triangulated_overlap')
        plt.subplot(2, 3, 3)
        plt.tight_layout()

    # %%

    symmetric_interframe_orbit_arc_curvature = 0.5 * (interframe_orbit_arc_curvature + interframe_orbit_arc_curvature.T)
    symmetric_interframe_triangulated_overlap = 0.5 * (interframe_triangulated_overlap + interframe_triangulated_overlap.T)

    # On inspecting a sample dataset, an orbit arc curvature value of ~2.2 is observed between a pair of frames where the camera
    # poses are oriented towards the lingual and buccal surfaces respectively, and the integration of their depth images results in
    # a canvas that produces a synthesised view with a prominent disjoint at the interface between the mapped frames.
    # Based on this observation, map orbit arc curvature values above 1.5 to mutually exclusive integration frame weights.
    # First map orbit arc curvature = 1.5 to interframe_dissimilarities = 0.5 (the mid level of the sigmoid function, so that there is
    # still headroom for larger orbit arc curvature values to be mapped by MDS into embedding_costs), then map embedding_costs
    # above 0.5 to diminished integration frame weights.
    # TODO: Consider separating the frame camera extrinsic from the canvas integration frame weights so that the integration frame weights
    # do not have to be symmetrically centred around the target frame in the embedded space. For example, if frames 8 and 27 should be
    # exclusive, then a canvas for frame 16 could be constructed around frames 16 & 8, e.g. based / centred at some mid-way location.
    # Also consider multiple candidate canvasses, e.g. both 16 & 8 and 16 & 27 by finding groups/sets of component frames where each member
    # is consistent/compatible with all the other members perhaps using sampling (e.g. Monte Carlo) to evaluate group dissimilarities
    # directly rather than relying on the embedding space (especially if the MDS residual errors / stress are high).
    interframe_dissimilarities = 0.5 * (1 + scipy.special.erf((symmetric_interframe_orbit_arc_curvature - 1.5) / (1.0 / 1.5)))
    np.fill_diagonal(interframe_dissimilarities, 0)
    interframe_dissimilarity_weights = np.sqrt(symmetric_interframe_triangulated_overlap)
    np.fill_diagonal(interframe_dissimilarity_weights, 1)

    embedding_frame_idxs = np.where(np.sum(interframe_dissimilarity_weights, axis=0) > 1)[0]
    embedding_dissimilarities = interframe_dissimilarities[embedding_frame_idxs[:, None], embedding_frame_idxs]
    embedding_weights = interframe_dissimilarity_weights[embedding_frame_idxs[:, None], embedding_frame_idxs]

    non_diag_mask = ~np.identity(len(embedding_frame_idxs), dtype=bool)
    if np.mean(embedding_dissimilarities) < 1e-8:
        embedding_dissimilarities[non_diag_mask] = 1e-8
    if np.mean(embedding_weights[non_diag_mask]) < 1e-8:
        embedding_weights[non_diag_mask] = 1e-8

    # Higher n_components should converge to an embedding that fits dissimilarities with lower residual errors / stress,
    # but may not generalise well to missing dissimilarities?
    # Also the variance of distances (such as Euclidean or Manhattan) between points converges to zero as the number of
    # dimensions increases https://towardsdatascience.com/curse-of-dimensionality-an-intuitive-exploration-1fbf155e1411/
    for n_components in [2, 3, 6]:
        embedding, stress, n_iter = rsatoolbox.util.vis_utils.smacof(embedding_dissimilarities, metric=True, n_components=n_components, n_init=8, n_jobs=-1,
                                                                     max_iter=300, random_state=0, return_n_iter=True, weight=embedding_weights)

        embedding_costs = np.full((len(key_frame_indices), len(key_frame_indices)), fill_value=np.nan, dtype=np.float32)
        embedding_costs[embedding_frame_idxs[:, None], embedding_frame_idxs] = sklearn.metrics.euclidean_distances(embedding)

        embedding_cost_values = embedding_costs[~np.identity(embedding_costs.shape[0], dtype=bool)]
        embedding_cost_values = embedding_cost_values[np.isfinite(embedding_cost_values)]

        gm = sklearn.mixture.GaussianMixture(n_components=2, covariance_type='diag', random_state=0)
        gm.fit(embedding_cost_values[:, None])
        component_idxs = np.argsort(gm.means_[:, 0])

        # Locate the intersection point between the two Gaussian Mixture component means (if it exists).
        # There may be no such intersection point if the distribution is fundamentally unimodal - this
        # commonly arises when the number of key frames is small.
        # https://stackoverflow.com/questions/22579434/python-finding-the-intersection-point-of-two-gaussian-curves
        a = 1 / (2 * gm.covariances_[component_idxs[0], 0]) - 1 / (2 * gm.covariances_[component_idxs[1], 0])
        b = (gm.means_[component_idxs[1], 0] / gm.covariances_[component_idxs[1], 0]
             - gm.means_[component_idxs[0], 0] / gm.covariances_[component_idxs[0], 0])
        c = (np.power(gm.means_[component_idxs[0], 0], 2) / (2 * gm.covariances_[component_idxs[0], 0])
             - np.power(gm.means_[component_idxs[1], 0], 2) / (2 * gm.covariances_[component_idxs[1], 0])
             - np.log(gm.covariances_[component_idxs[1], 0] / gm.covariances_[component_idxs[0], 0]) / 2
             - np.log(gm.weights_[component_idxs[0]] / gm.weights_[component_idxs[1]]))
        gm_intersections = np.roots([a, b, c])
        inter_idxs = np.where((gm.means_[component_idxs[0], 0] < gm_intersections) & (gm_intersections < gm.means_[component_idxs[1], 0]))[0]
        gm_component_intersection = gm_intersections[inter_idxs[0]] if len(inter_idxs) == 1 else np.nan

        print('GMM n_components, stress, n_iter, gm_component_intersection',
              n_components, stress, n_iter, gm_component_intersection)

        if ipython_env:
            colour_sequence = itertools.cycle(matplotlib.color_sequences['tab10'])
            marker_sequence = itertools.cycle([marker for marker in matplotlib.lines.Line2D.filled_markers if marker not in ['.']])
            if n_components == 2:
                plt.figure('Interframe dissimilarity embedding', figsize=(16, 10))
                setup_new_fig_page()
                plt.suptitle(f'n_components: {n_components}')
                ax = plt.subplot(1, 1, 1)
                plt.plot(*embedding.T, 'o-', alpha=0.5)
                for frame_idx, xy in zip(embedding_frame_idxs, embedding):
                    plt.text(*xy, f'{frame_idx}')
                ax.set_aspect('equal', adjustable='datalim')
                plt.tight_layout()
                stash_fig_page()
            elif n_components >= 3:
                if n_components > 3:
                    mds = sklearn.manifold.MDS(n_components=3, metric=True, random_state=0)
                    mds.fit(embedding)
                    embedding_3d = mds.embedding_
                else:
                    embedding_3d = embedding
                plt.figure('Interframe dissimilarity embedding', figsize=(16, 10))
                setup_new_fig_page()
                plt.suptitle(f'n_components: {n_components}')
                ax3 = plt.subplot(1, 1, 1, projection='3d')
                ax3.plot(*embedding_3d.T, 'o-', alpha=0.5)
                for frame_idx, xyz in zip(embedding_frame_idxs, embedding_3d):
                    ax3.text(*xyz, f'{frame_idx}')
                ax3.set_aspect('equal', adjustable='datalim')
                ax3.set_xlabel('X')
                ax3.set_ylabel('Y')
                ax3.set_zlabel('Z')
                plt.tight_layout()
                stash_fig_page()

            plt.figure('Embedding costs', figsize=(16, 10))
            setup_new_fig_page()
            plt.suptitle(f'n_components: {n_components}')
            ax = plt.subplot(2, 3, 1)
            plt.imshow(interframe_dissimilarities, cmap='jet', interpolation='none')
            plt.title('interframe_dissimilarities')
            ax = plt.subplot(2, 3, 2, sharex=ax, sharey=ax)
            plt.imshow(interframe_dissimilarity_weights, cmap='jet', interpolation='none')
            plt.title('interframe_dissimilarity_weights')
            ax = plt.subplot(2, 3, 4, sharex=ax, sharey=ax)
            plt.imshow(embedding_costs, cmap='jet', interpolation='none')
            plt.title('embedding_costs')
            ax = plt.subplot(2, 3, 5, sharex=ax, sharey=ax)
            plt.imshow(embedding_costs / np.maximum(interframe_dissimilarities, 1e-8), vmin=0.2, vmax=5, cmap='jet', interpolation='none')
            plt.title('embedding_costs / interframe_dissimilarities')
            plt.subplot(2, 3, 6)
            bins = np.linspace(0, 1, 51)
            plt.hist(embedding_cost_values, bins=bins, density=True)
            for component_idx in np.argsort(gm.means_[:, 0]):
                plt.plot(bins, gm.weights_[component_idx] * scipy.stats.norm.pdf(bins, loc=gm.means_[component_idx, 0],
                                                                                 scale=np.sqrt(gm.covariances_[component_idx, 0])))
            plt.axvline(gm_component_intersection, color='blue', linestyle='--')
            plt.plot(gm_component_intersection,
                     gm.weights_[component_idxs[0]] * scipy.stats.norm.pdf(gm_component_intersection,
                                                                           loc=gm.means_[component_idxs[0], 0],
                                                                           scale=np.sqrt(gm.covariances_[component_idxs[0], 0])),
                     'bo')
            plt.title('embedding_cost_values')
            plt.tight_layout()
            stash_fig_page()

    # %%

    # Perspective distortion is directly associated with camera to object proximity, and is not directly connected to
    # the values of fx & fy (the pinhole camera focal lengths). However, when fx & fy have smaller values, the zoom is lower
    # and angle of view is wider, so the camera is typically positioned closer to the object,
    # which means that perspective distortion tends to be is indirectly influenced by the values of fx & fy.
    # Reduce the perspective distortion in the synthetic view by positioning the camera further away from the target,
    # and preserve the field of view of the camera as it recedes (akin to a dolly zoom).
    # As the camera gets further away, projection lines become more parallel and the view approaches isometric projection.
    camera_pull_back_z = 10
    synthetic_camera_zoom = 0.5 * 360 / np.mean(np.diag(camera_intrinsic)[:2]) * (camera_pull_back_z / 8 + 1)
    camera_intrinsic_synthetic = np.block([[camera_intrinsic[:2, :2] * synthetic_camera_zoom,
                                            (camera_intrinsic[:2, 2:] + 0.5) * synthetic_camera_zoom - 0.5],
                                           [0, 0, 1]])
    synthetic_camera_extrinsics = [np.block([[np.identity(3), np.array([0, 0, camera_pull_back_z])[:, None]], [0, 0, 0, 1]]) @ camera_extrinsic
                                   for camera_extrinsic in camera_extrinsics]

    # %%

    combined_rgbd_pcd = o3d.geometry.PointCloud()
    combined_rgbd_pcd_confidences = []
    for rgbd_frame_idx in depth_image_frame_idxs:
        with shelve.open(depth_images_input_path) as depth_images:
            frame_depth_images = depth_images[str(rgbd_frame_idx)]
        for depth_img, normal_img, confidence_map in frame_depth_images.values():
            # Depth values larger than depth_trunc are truncated to 0
            rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(filtered_frame_images[rgbd_frame_idx]),
                                                                            o3d.geometry.Image(depth_img),
                                                                            depth_scale=1.0, depth_trunc=np.inf,
                                                                            convert_rgb_to_intensity=False)
            rgbd_pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_image,
                                                                      o3d.camera.PinholeCameraIntrinsic(depth_img.shape[1],
                                                                                                        depth_img.shape[0],
                                                                                                        geometric_intrinsic(camera_intrinsic)),
                                                                      camera_extrinsics[rgbd_frame_idx])

            voxel_size = 0.5
            output_pcd, cubic_id, original_indices = rgbd_pcd.voxel_down_sample_and_trace(voxel_size=voxel_size,
                                                                                          min_bound=rgbd_pcd.get_min_bound()-voxel_size*0.5,
                                                                                          max_bound=rgbd_pcd.get_max_bound()+voxel_size*0.5)

            assert np.all(np.isfinite(confidence_map) == np.isfinite(depth_img))
            confidence_map_values = confidence_map[np.isfinite(confidence_map)]
            assert len(confidence_map_values) == len(rgbd_pcd.points)
            for idxs in original_indices:
                combined_rgbd_pcd_confidences.append(np.mean(confidence_map_values[idxs]))

            combined_rgbd_pcd += output_pcd

    combined_rgbd_pcd_confidences = np.array(combined_rgbd_pcd_confidences)

    #if ipython_env:
    #    visualise_geometries([combined_rgbd_pcd])

    # %%

    if False:
        frame_projected_points = []
        for ref_frame_idx in range(len(key_frame_indices)):
            print('Computing integration rays ref_frame_idx', ref_frame_idx)

            octree_pcd = o3d.geometry.PointCloud(combined_rgbd_pcd)
            octree_pcd.transform(synthetic_camera_extrinsics[ref_frame_idx])

            octree_xyz = np.array(octree_pcd.points, dtype=np.float32) / 30
            octree_xyz[:, :2] /= octree_xyz[:, 2:]

            bounding_box = o3d.geometry.AxisAlignedBoundingBox([-2, -2, 0], [2, 2, 2])
            octree_xyz[np.any(octree_xyz <= bounding_box.min_bound, axis=1), :] = np.nan
            octree_xyz[np.any(octree_xyz >= bounding_box.max_bound, axis=1), :] = np.nan

            octree_pcd.points = o3d.utility.Vector3dVector(octree_xyz)
            octree_pcd.remove_non_finite_points()

            bounding_box_pcd = o3d.geometry.PointCloud(bounding_box.get_box_points())
            bounding_box_pcd.colors = o3d.utility.Vector3dVector(np.zeros((8, 3)))
            octree_pcd += bounding_box_pcd

            node_confidences = np.pad(combined_rgbd_pcd_confidences[np.all(np.isfinite(octree_xyz), axis=1)], (0, 8))
            assert len(node_confidences) == len(octree_pcd.points)

            octree = o3d.geometry.Octree(max_depth=6)
            octree.convert_from_point_cloud(octree_pcd, size_expand=0.0)

            #if ipython_env:
            #    visualise_geometries([octree])

            node_sum_confidences = []
            def traverse_fn(node, node_info):
                assert isinstance(node, (o3d.geometry.OctreeInternalPointNode, o3d.geometry.OctreePointColorLeafNode))

                if isinstance(node, o3d.geometry.OctreePointColorLeafNode):
                    assert node_info.depth == octree.max_depth
                    node_sum_confidences.append((np.sum(node_confidences[node.indices]), node_info.origin[:2] + node_info.size / 2, node.color))

                return False

            octree.traverse(traverse_fn)
            node_sum_confidences.sort(key=lambda item: item[0], reverse=True)

            node_sum_confidence_values = np.array([node_sum_confidence for node_sum_confidence, xy, colour in node_sum_confidences])
            node_sum_confidence_threshold = np.mean(node_sum_confidence_values[node_sum_confidence_values >= 5]) / 2
            print('node_sum_confidence_threshold', node_sum_confidence_threshold)

            peak_node_sum_confidences = {}
            for node_sum_confidence, xy, colour in node_sum_confidences:
                if node_sum_confidence < node_sum_confidence_threshold:
                    break
                xy_key = tuple(xy)
                if xy_key not in peak_node_sum_confidences:
                    peak_node_sum_confidences[xy_key] = (node_sum_confidence, colour)

            projected_points = camera_intrinsic_synthetic[:2, :2] @ np.array(list(peak_node_sum_confidences.keys())).T + camera_intrinsic_synthetic[:2, 2:]
            frame_projected_points.append(projected_points)

            if ipython_env:
                projected_points_sizes = [node_sum_confidence for node_sum_confidence, colour in peak_node_sum_confidences.values()]
                projected_points_colours = [colour for node_sum_confidence, colour in peak_node_sum_confidences.values()]

                plt.figure('Projected point confidences', figsize=(16, 10))
                setup_new_fig_page()
                plt.suptitle(f'frame idx: {ref_frame_idx}')
                plt.scatter(*projected_points, s=projected_points_sizes, c=projected_points_colours)
                plt.ylim(plt.ylim()[::-1])
                plt.axis('equal')
                plt.tight_layout()
                stash_fig_page()

    elif False:
        combined_rgbd_pcd_points = np.array(combined_rgbd_pcd.points)
        combined_rgbd_pcd_colors = np.array(combined_rgbd_pcd.colors)

        frame_projected_points = []
        for ref_frame_idx in range(len(key_frame_indices)):
            print('Computing integration rays ref_frame_idx', ref_frame_idx)

            camera_transform = synthetic_camera_extrinsics[ref_frame_idx]
            pcd_points = camera_transform[:3, :3] @ combined_rgbd_pcd_points.T + camera_transform[:3, 3:]

            scaled_xyz = pcd_points.T / 30
            scaled_xyz[:, :2] /= scaled_xyz[:, 2:]

            voxel_size = 4 / 64
            voxel_origin = np.array([-2, -2, 0])

            voxel_indices = np.floor((scaled_xyz - voxel_origin) / voxel_size).astype(int)

            unique_voxels, unique_inverse, unique_counts = np.unique(voxel_indices, axis=0, return_inverse=True, return_counts=True)

            voxel_sum_confidence = np.zeros((unique_voxels.shape[0],), dtype=np.float32)
            np.add.at(voxel_sum_confidence, unique_inverse, combined_rgbd_pcd_confidences)

            voxel_sum_colour = np.zeros((unique_voxels.shape[0], 3), dtype=np.float32)
            np.add.at(voxel_sum_colour, unique_inverse, combined_rgbd_pcd_colors)
            voxel_mean_colour = voxel_sum_colour / unique_counts[:, None]

            voxel_sum_confidence_threshold = np.mean(voxel_sum_confidence[voxel_sum_confidence >= 5]) / 2
            print('voxel_sum_confidence_threshold', voxel_sum_confidence_threshold)

            peak_voxel_sum_confidences = {}
            voxel_xyz = voxel_origin + (unique_voxels + 0.5) * voxel_size
            inlier_mask = ((voxel_xyz[:, 0] > -2) & (voxel_xyz[:, 0] < 2)
                           & (voxel_xyz[:, 1] > -2) & (voxel_xyz[:, 1] < 2)
                           & (voxel_xyz[:, 2] > 0) & (voxel_xyz[:, 2] < 2))
            for idx in np.argsort(voxel_sum_confidence)[::-1]:
                sum_confidence = voxel_sum_confidence[idx]
                if sum_confidence < voxel_sum_confidence_threshold:
                    break
                xy_key = tuple(voxel_xyz[idx, :2])
                if inlier_mask[idx] and xy_key not in peak_voxel_sum_confidences:
                    peak_voxel_sum_confidences[xy_key] = (sum_confidence, voxel_mean_colour[idx, :])

            projected_points = camera_intrinsic_synthetic[:2, :2] @ np.array(list(peak_voxel_sum_confidences.keys())).T + camera_intrinsic_synthetic[:2, 2:]
            frame_projected_points.append(projected_points)

            if ipython_env:
                projected_points_sizes = [voxel_sum_confidence for voxel_sum_confidence, colour in peak_voxel_sum_confidences.values()]
                projected_points_colours = [colour for voxel_sum_confidence, colour in peak_voxel_sum_confidences.values()]

                plt.figure('Projected point confidences', figsize=(16, 10))
                setup_new_fig_page()
                plt.suptitle(f'frame idx: {ref_frame_idx}')
                plt.scatter(*projected_points, s=projected_points_sizes, c=projected_points_colours)
                plt.ylim(plt.ylim()[::-1])
                plt.axis('equal')
                plt.tight_layout()
                stash_fig_page()

    elif False:
        combined_rgbd_pcd_points = torch.tensor(np.array(combined_rgbd_pcd.points), dtype=torch.float32)
        combined_rgbd_pcd_colors = torch.tensor(np.array(combined_rgbd_pcd.colors), dtype=torch.float32)
        combined_rgbd_pcd_confidences_tensor = torch.tensor(combined_rgbd_pcd_confidences)

        frame_projected_points = []
        for ref_frame_idx in range(len(key_frame_indices)):
            print('Computing integration rays ref_frame_idx', ref_frame_idx)

            camera_transform = torch.tensor(synthetic_camera_extrinsics[ref_frame_idx], dtype=torch.float32)
            pcd_points = camera_transform[:3, :3] @ combined_rgbd_pcd_points.T + camera_transform[:3, 3:]

            scaled_xyz = pcd_points.T / 30
            scaled_xyz[:, :2] /= scaled_xyz[:, 2:]

            voxel_size = 4 / 64
            voxel_origin = torch.tensor([-2, -2, 0], dtype=torch.float32)

            voxel_indices = torch.floor((scaled_xyz - voxel_origin) / voxel_size).to(torch.int32)

            unique_voxels, unique_inverse, unique_counts = torch.unique(voxel_indices, sorted=False, return_inverse=True, return_counts=True, dim=0)

            voxel_sum_confidence = torch.zeros((unique_voxels.shape[0],), dtype=torch.float32)
            voxel_sum_colour = torch.zeros((unique_voxels.shape[0], 3), dtype=torch.float32)

            # torch.Tensor.index_add_() behaves non-deterministically for floating point tensors on a CUDA device
            # due to indeterminate ordering of parallel additions.
            # https://docs.pytorch.org/docs/2.3/generated/torch.Tensor.index_add_.html
            torch.use_deterministic_algorithms(True)
            voxel_sum_confidence.index_add_(dim=0, index=unique_inverse, source=combined_rgbd_pcd_confidences_tensor)
            voxel_sum_colour.index_add_(dim=0, index=unique_inverse, source=combined_rgbd_pcd_colors)
            torch.use_deterministic_algorithms(False)

            voxel_origin = voxel_origin.numpy(force=True)
            unique_voxels = unique_voxels.numpy(force=True)
            voxel_sum_confidence = voxel_sum_confidence.numpy(force=True)
            voxel_mean_colour = (voxel_sum_colour / unique_counts[:, None]).numpy(force=True)

            voxel_sum_confidence_threshold = np.mean(voxel_sum_confidence[voxel_sum_confidence >= 5]) / 2
            print('voxel_sum_confidence_threshold', voxel_sum_confidence_threshold)

            peak_voxel_sum_confidences = {}
            voxel_xyz = voxel_origin + (unique_voxels + 0.5) * voxel_size
            inlier_mask = ((voxel_xyz[:, 0] > -2) & (voxel_xyz[:, 0] < 2)
                           & (voxel_xyz[:, 1] > -2) & (voxel_xyz[:, 1] < 2)
                           & (voxel_xyz[:, 2] > 0) & (voxel_xyz[:, 2] < 2))
            for idx in np.argsort(voxel_sum_confidence)[::-1]:
                sum_confidence = voxel_sum_confidence[idx]
                if sum_confidence < voxel_sum_confidence_threshold:
                    break
                xy_key = tuple(voxel_xyz[idx, :2])
                if inlier_mask[idx] and xy_key not in peak_voxel_sum_confidences:
                    peak_voxel_sum_confidences[xy_key] = (sum_confidence, voxel_mean_colour[idx, :])

            projected_points = camera_intrinsic_synthetic[:2, :2] @ np.array(list(peak_voxel_sum_confidences.keys())).T + camera_intrinsic_synthetic[:2, 2:]
            frame_projected_points.append(projected_points)

            if ipython_env:
                projected_points_sizes = [voxel_sum_confidence for voxel_sum_confidence, colour in peak_voxel_sum_confidences.values()]
                projected_points_colours = [colour for voxel_sum_confidence, colour in peak_voxel_sum_confidences.values()]

                plt.figure('Projected point confidences', figsize=(16, 10))
                setup_new_fig_page()
                plt.suptitle(f'frame idx: {ref_frame_idx}')
                plt.scatter(*projected_points, s=projected_points_sizes, c=projected_points_colours)
                plt.ylim(plt.ylim()[::-1])
                plt.axis('equal')
                plt.tight_layout()
                stash_fig_page()

    else:
        # Use fixed point arithmetic for voxel accumulation since torch.Tensor.index_add_() behaves non-deterministically for
        # floating point tensors on a CUDA device due to indeterminate ordering of parallel additions.
        # https://docs.pytorch.org/docs/2.3/generated/torch.Tensor.index_add_.html

        combined_rgbd_pcd_points = torch.tensor(np.array(combined_rgbd_pcd.points), dtype=torch.float32)
        combined_rgbd_pcd_colors = torch.tensor(np.round(np.array(combined_rgbd_pcd.colors) * 2**32), dtype=torch.int64)
        combined_rgbd_pcd_confidences_tensor = torch.tensor(np.round(combined_rgbd_pcd_confidences * 2**32), dtype=torch.int64)

        frame_projected_points = []
        for ref_frame_idx in range(len(key_frame_indices)):
            print('Computing integration rays ref_frame_idx', ref_frame_idx)

            camera_transform = torch.tensor(synthetic_camera_extrinsics[ref_frame_idx], dtype=torch.float32)
            pcd_points = camera_transform[:3, :3] @ combined_rgbd_pcd_points.T + camera_transform[:3, 3:]

            scaled_xyz = pcd_points.T / 30
            scaled_xyz[:, :2] /= scaled_xyz[:, 2:]

            voxel_size = 4 / 64
            voxel_origin = torch.tensor([-2, -2, 0], dtype=torch.float32)

            voxel_indices = torch.floor((scaled_xyz - voxel_origin) / voxel_size).to(torch.int32)

            unique_voxels, unique_inverse, unique_counts = torch.unique(voxel_indices, sorted=False, return_inverse=True, return_counts=True, dim=0)

            voxel_sum_confidence = torch.zeros((unique_voxels.shape[0],), dtype=torch.int64)
            voxel_sum_confidence.index_add_(dim=0, index=unique_inverse, source=combined_rgbd_pcd_confidences_tensor)

            voxel_sum_colour = torch.zeros((unique_voxels.shape[0], 3), dtype=torch.int64)
            voxel_sum_colour.index_add_(dim=0, index=unique_inverse, source=combined_rgbd_pcd_colors)

            voxel_origin = voxel_origin.numpy(force=True)
            unique_voxels = unique_voxels.numpy(force=True)
            voxel_sum_confidence = voxel_sum_confidence.numpy(force=True).astype(np.float32) / 2**32
            voxel_sum_colour = voxel_sum_colour.numpy(force=True).astype(np.float32) / 2**32
            voxel_mean_colour = voxel_sum_colour / unique_counts[:, None].numpy(force=True)

            voxel_sum_confidence_threshold = np.mean(voxel_sum_confidence[voxel_sum_confidence >= 5]) / 2
            print('voxel_sum_confidence_threshold', voxel_sum_confidence_threshold)

            peak_voxel_sum_confidences = {}
            voxel_xyz = voxel_origin + (unique_voxels + 0.5) * voxel_size
            inlier_mask = ((voxel_xyz[:, 0] > -2) & (voxel_xyz[:, 0] < 2)
                           & (voxel_xyz[:, 1] > -2) & (voxel_xyz[:, 1] < 2)
                           & (voxel_xyz[:, 2] > 0) & (voxel_xyz[:, 2] < 2))
            for idx in np.argsort(voxel_sum_confidence)[::-1]:
                sum_confidence = voxel_sum_confidence[idx]
                if sum_confidence < voxel_sum_confidence_threshold:
                    break
                xy_key = tuple(voxel_xyz[idx, :2])
                if inlier_mask[idx] and xy_key not in peak_voxel_sum_confidences:
                    peak_voxel_sum_confidences[xy_key] = (sum_confidence, voxel_mean_colour[idx, :])

            projected_points = camera_intrinsic_synthetic[:2, :2] @ np.array(list(peak_voxel_sum_confidences.keys())).T + camera_intrinsic_synthetic[:2, 2:]
            frame_projected_points.append(projected_points)

            if ipython_env:
                projected_points_sizes = [voxel_sum_confidence for voxel_sum_confidence, colour in peak_voxel_sum_confidences.values()]
                projected_points_colours = [colour for voxel_sum_confidence, colour in peak_voxel_sum_confidences.values()]

                plt.figure('Projected point confidences', figsize=(16, 10))
                setup_new_fig_page()
                plt.suptitle(f'frame idx: {ref_frame_idx}')
                plt.scatter(*projected_points, s=projected_points_sizes, c=projected_points_colours)
                plt.ylim(plt.ylim()[::-1])
                plt.axis('equal')
                plt.tight_layout()
                stash_fig_page()

    # %%

    frame_projected_point_bounds = np.array([np.vstack([np.min(projected_points, axis=1), np.max(projected_points, axis=1)])
                                             for projected_points in frame_projected_points])

    # Set image_size_granularity to the least common multiple of:
    #   grid_step=8 used in TSDF integration
    #   grid_step=5 used to compute interframe_projection_errors in view_synthesis.py
    #   grid_step=15 used to compute interframe_canvas_projection_errors in view_synthesis.py
    #   gray_step=2 used to optimise the grayscale intensity in view_synthesis.py
    image_size_granularity = 120
    synthetic_image_size = tuple(np.ceil(np.max(frame_projected_point_bounds[:, 1, :] - frame_projected_point_bounds[:, 0, :], axis=0) / image_size_granularity + 1).astype(int) * image_size_granularity)
    print('synthetic_image_size', synthetic_image_size)

    synthetic_camera_intrinsics = [camera_intrinsic_synthetic + np.pad(camera_intrinsic_centre_adjustment[:, None], ((0, 1), (2, 0)))
                                   for camera_intrinsic_centre_adjustment in 0.5 * (np.array(synthetic_image_size) - 1) - np.mean(frame_projected_point_bounds, axis=1)]

    # %%

    # TODO: Consider if other acceleration options might be better e.g. CuPy, JAX, PyCUDA, Numba. An example approach to consider:
    #  - https://github.com/andyzeng/tsdf-fusion-python/blob/master/fusion.py
    #  - https://github.com/andyzeng/tsdf-fusion-python/blob/master/demo.py

    def integrate_tsdf_rgbd(vox_coords, tsdf_weight_colour, tsdf_threshold, rgb_img, depth_imgs, confidence_maps,
                            camera_intrinsic, camera_extrinsic):
        assert depth_imgs.shape == confidence_maps.shape
        if depth_imgs.shape[0] == 0:
            return

        xyz = camera_intrinsic @ (camera_extrinsic[:3, :3] @ vox_coords + camera_extrinsic[:3, 3:])
        xyz[:, xyz[2, :] <= 0] = torch.nan
        uv = xyz[:2, :] / xyz[2, :]

        h, w = depth_imgs.shape[1:]
        view_mask = (uv[0, :] > -0.5) & (uv[0, :] < w - 0.5) & (uv[1, :] > -0.5) & (uv[1, :] < h - 0.5)

        uv[:, ~view_mask] = 0
        view_uv = torch.round(uv).to(torch.int32)
        view_z = xyz[2, :]

        view_uv_depth = depth_imgs[:, view_uv[1, :], view_uv[0, :]]
        view_confidence = confidence_maps[:, view_uv[1, :], view_uv[0, :]]
        view_rgb = rgb_img[view_uv[1, :], view_uv[0, :], :].T

        if True:
            # The TSDF signed distance value is linear with depth and ranges from [1, -1] between depths [-tsdf_threshold, +tsdf_threshold]
            # Interior values are negative, exterior values are positive
            signed_distance = (view_uv_depth - view_z) / tsdf_threshold

            # The TSDF weight is normally distributed with tail values of torch.exp(-4.5) = 0.011 at depths [-tsdf_threshold, +tsdf_threshold]
            tsdf_weight = torch.exp(-4.5 * torch.pow(signed_distance, 2))

            obs_tsdf_weight = view_confidence * tsdf_weight

            tsdf_mask = view_mask & (view_uv_depth > 0) & torch.isfinite(obs_tsdf_weight)
            obs_tsdf_weight[~tsdf_mask] = 0
            signed_distance[~tsdf_mask] = 0

            tsdf_weight_colour[:, :] += torch.sum(torch.cat([(obs_tsdf_weight * signed_distance)[:, None, :],
                                                             obs_tsdf_weight[:, None, :],
                                                             obs_tsdf_weight[:, None, :] * view_rgb[None, :, :]], dim=1), dim=0)
        else:
            # TODO: port to PyTorch
            view_tsdf_weight = np.zeros((len(view_idxs),), dtype=np.float32)

            view_obs = []
            for depth_img, confidence_map in zip(depth_imgs, confidence_maps):
                view_uv_depth = depth_img[view_uv[1, :], view_uv[0, :]]
                # Interior values are negative, exterior values are positive
                signed_distance = (view_uv_depth - view_z) / tsdf_threshold

                # The TSDF weight is normally distributed with tail values of np.exp(-2.25) = 0.11 at [-tsdf_threshold, +tsdf_threshold]
                # Since the weights are summed and squared for each view, the weight is effectively
                # normally distributed with tail values of np.exp(-4.5) = 0.011 at [-tsdf_threshold, +tsdf_threshold]
                # The TSDF signed distance value is linear from [1, -1] between [-tsdf_threshold, +tsdf_threshold]
                tsdf_mask = (np.abs(signed_distance) < 1) & (view_uv_depth > 0)
                tsdf_uv = view_uv[:, tsdf_mask]
                tsdf_dist = signed_distance[tsdf_mask]
                tsdf_weight = np.exp(-2.25 * np.power(tsdf_dist, 2))

                obs_tsdf_weight = confidence_map[tsdf_uv[1, :], tsdf_uv[0, :]] * tsdf_weight
                obs_tsdf_weight[~np.isfinite(obs_tsdf_weight)] = 0

                view_tsdf_weight[tsdf_mask] += obs_tsdf_weight

                view_obs.append((tsdf_mask, tsdf_dist, tsdf_uv))

            view_tsdf_weight = np.power(view_tsdf_weight / len(view_obs), 2)

            for tsdf_mask, tsdf_dist, tsdf_uv in view_obs:
                obs_tsdf_weight = view_tsdf_weight[tsdf_mask]
                tsdf_idxs = view_idxs[tsdf_mask]
                tsdf_weight_colour[:, tsdf_idxs] += np.vstack([obs_tsdf_weight * tsdf_dist,
                                                               obs_tsdf_weight,
                                                               obs_tsdf_weight * rgb_img[tsdf_uv[1, :], tsdf_uv[0, :], :].T])

    # %%

    # TSDF distance threshold
    tsdf_threshold = 5.0

    frustum_sample_zs = np.arange(0, 30, 0.5) + camera_pull_back_z

    integrated_weighted_depth_kernels = []
    for ref_frame_idx in range(len(key_frame_indices)):
        print('Integrating TSDF ref_frame_idx', ref_frame_idx)

        synthetic_camera_extrinsic = synthetic_camera_extrinsics[ref_frame_idx]
        synthetic_camera_intrinsic = synthetic_camera_intrinsics[ref_frame_idx]

        grid_step = 8
        camera_intrinsic_stepped = np.block([[synthetic_camera_intrinsic[:2, :2] / grid_step, (synthetic_camera_intrinsic[:2, 2:] + 0.5) / grid_step - 0.5], [0, 0, 1]])

        assert np.all(np.array(synthetic_image_size) % grid_step == 0)
        ws, hs = np.array(synthetic_image_size) // grid_step

        uvs = np.vstack([uv.flatten() for uv in np.mgrid[0:hs, 0:ws][::-1]])
        uvcs = uvs - camera_intrinsic_stepped[:2, 2:]
        xys = np.linalg.inv(camera_intrinsic_stepped[:2, :2]) @ uvcs
        xyzs = np.vstack([xys, np.ones(xys.shape[1],)])
        frustum_sample_points = np.hstack([xyzs * z for z in frustum_sample_zs])

        tsdf_vox_coords = torch.tensor(frustum_sample_points, dtype=torch.float32)
        camera_transform = torch.tensor(np.linalg.inv(synthetic_camera_extrinsic), dtype=torch.float32)
        tsdf_vox_coords = camera_transform[:3, :3] @ tsdf_vox_coords + camera_transform[:3, 3:]

        # Initialize voxel volume array for accumulating the observations (TSDF, weight, R, G, B) over each voxel
        tsdf_weight_colour = torch.zeros((5, frustum_sample_points.shape[1]), dtype=torch.float32)
        # Interior values are negative, exterior values are positive
        tsdf_weight_colour[0, :] = 1e-3
        tsdf_weight_colour[1, :] = 1e-6

        w, h = image_size
        v, u = np.mgrid[0:h, 0:w]
        uv_grid = np.stack([u, v], axis=-1)
        xy_grid = (np.linalg.inv(camera_intrinsic[:2, :2]) @ (uv_grid - camera_intrinsic[:2, 2])[:, :, :, None])[:, :, :, 0]
        xy1_grid = torch.tensor(np.concatenate([xy_grid, np.ones(xy_grid.shape[:2] + (1,))], axis=-1), dtype=torch.float32)

        for rgbd_frame_idx in depth_image_frame_idxs:
            # interframe_dissimilarities = 0.5 has been mapped from orbit arc curvature = 1.5 which represents a threshold beyond
            # which frame weights for integration should be mutually exclusive.
            # cauchy(0.5, 1 / 3) ~ 0.047
            frame_weight = cauchy(embedding_costs[ref_frame_idx, rgbd_frame_idx], 1 / 3)
            #frame_weight = 0.5 * (1 - scipy.special.erf((embedding_costs[ref_frame_idx, rgbd_frame_idx] - 0.25) / (0.2 / 1.5)))
            print(rgbd_frame_idx, np.round(np.rad2deg(interframe_angles[ref_frame_idx, rgbd_frame_idx]), 1), np.round(frame_weight, 3))
            if frame_weight >= 0.01:
                with shelve.open(depth_images_input_path) as depth_images:
                    frame_depth_images = depth_images[str(rgbd_frame_idx)]
                rgbd_img = torch.tensor(filtered_frame_images[rgbd_frame_idx], dtype=torch.float32)
                depth_imgs = torch.zeros((len(frame_depth_images),) + image_size[::-1], dtype=torch.float32)
                confidence_maps = torch.zeros((len(frame_depth_images),) + image_size[::-1], dtype=torch.float32)
                for depth_frame_idx, (depth_img, normal_img, confidence_map) in enumerate(frame_depth_images.values()):
                    xyz_grid = xy1_grid * torch.tensor(depth_img[:, :, None], dtype=torch.float32)

                    inv_camera_extrinsic = torch.tensor(np.linalg.inv(camera_extrinsics[rgbd_frame_idx]), dtype=torch.float32)
                    R = inv_camera_extrinsic[:3, :3]
                    t = inv_camera_extrinsic[:3, 3]
                    rgbd_points = (R @ xyz_grid[:, :, :, None])[:, :, :, 0] + t
                    rgbd_normals = (R @ torch.tensor(normal_img[:, :, :, None], dtype=torch.float32))[:, :, :, 0]

                    ref_camera_origin = torch.tensor(np.linalg.inv(synthetic_camera_extrinsic)[:3, 3], dtype=torch.float32)
                    ref_camera_rays = rgbd_points - ref_camera_origin
                    ref_camera_rays = ref_camera_rays / torch.clamp(torch.norm(ref_camera_rays, dim=-1), 1e-6, np.inf)[:, :, None]

                    if True:
                        ray_normal_angles = torch.arccos(torch.clamp(torch.sum(-rgbd_normals * ref_camera_rays, dim=-1), -1, 1))

                        ray_normal_weight = 0.5 * (1 - torch.special.erf((ray_normal_angles - 8 / 12 * torch.pi) / (torch.pi / 12)))

                        depth_imgs[depth_frame_idx, :, :] = torch.tensor(depth_img, dtype=torch.float32)
                        confidence_maps[depth_frame_idx, :, :] = torch.tensor(confidence_map * frame_weight, dtype=torch.float32) * ray_normal_weight

                    else:
                        # TODO: port to PyTorch
                        normal_ray_alignment = np.sum(ref_camera_rays * rgbd_normals, axis=-1)
                        camera_ray_to_object_plane = ref_camera_rays / np.clip(-normal_ray_alignment, 1e-8, 1)[:, :, None]
                        camera_ray_to_image_plane = ref_camera_rays * -rgbd_normals[:, :, 2:] / ref_camera_rays[:, :, 2:]

                        object_to_image_ratio = (np.linalg.norm(normal_img + camera_ray_to_object_plane, axis=-1)
                                                 / np.clip(np.linalg.norm(normal_img + camera_ray_to_image_plane, axis=-1), 1e-8, np.inf))
                        perspective_distortion = 1 - np.min(np.stack([object_to_image_ratio,
                                                                      np.clip(1 / object_to_image_ratio, 1e-8, np.inf)]), axis=0)

                        perspective_distortion_scores = 0.5 * (1 - scipy.special.erf((perspective_distortion - 0.4) / 0.15))
                        perspective_distortion_scores[normal_ray_alignment >= 0] = 0

                        depth_imgs.append(np.nan_to_num(depth_img, nan=0))
                        confidence_maps.append(confidence_map * frame_weight * perspective_distortion_scores)

                # Integrate observations into voxel volume
                integrate_tsdf_rgbd(tsdf_vox_coords, tsdf_weight_colour, tsdf_threshold,
                                    rgbd_img, depth_imgs, confidence_maps,
                                    torch.tensor(camera_intrinsic, dtype=torch.float32),
                                    torch.tensor(camera_extrinsics[rgbd_frame_idx], dtype=torch.float32))

        tsdf_weight_colour = tsdf_weight_colour.numpy(force=True)

        depth_kernels = []
        depth_img = []
        color_img = []
        for pix_idx in range(ws * hs):
            tsdf = tsdf_weight_colour[0, pix_idx::ws*hs]
            weights = tsdf_weight_colour[1, pix_idx::ws*hs]
            colors = tsdf_weight_colour[2:, pix_idx::ws*hs] / weights
            # Interior values are negative, exterior values are positive
            surface_idxs = np.where((tsdf[:-1] >= 0) & (tsdf[1:] < 0) & (weights[:-1] >= 0.5))[0]
            surface_weights = weights[surface_idxs]
            interp_fraction = -tsdf[surface_idxs + 1] / (tsdf[surface_idxs] - tsdf[surface_idxs + 1])
            interp_zs = interp_fraction * frustum_sample_zs[surface_idxs] + (1 - interp_fraction) * frustum_sample_zs[surface_idxs + 1]
            for z, weight in zip(interp_zs, surface_weights):
                depth_kernels.append((pix_idx % ws, pix_idx // ws, z, weight))
            if len(surface_idxs) > 0:
                sort_idxs = np.argsort(surface_weights)
                if len(sort_idxs) == 1 or surface_weights[sort_idxs[-1]] >= surface_weights[sort_idxs[-2]] * 2:
                    depth_img.append(interp_zs[sort_idxs[-1]])
                    color_img.append(colors[:, surface_idxs[sort_idxs[-1]]])
                else:
                    depth_img.append(np.nan)
                    color_img.append(np.full((3,), fill_value=np.nan))
            else:
                depth_img.append(np.nan)
                color_img.append(np.full((3,), fill_value=np.nan))
        depth_img = np.array(depth_img, dtype=np.float32).reshape((hs, ws))
        color_img = np.clip(np.array(color_img, dtype=np.float32).reshape((hs, ws, -1)), 0, 255)

        integrated_weighted_depth_kernels.append((synthetic_camera_extrinsic, camera_intrinsic_stepped, depth_kernels, color_img, depth_img))

    # %%

    if ipython_env:
        vis = o3d.visualization.Visualizer()
        vis.create_window(width=1024, height=768, left=200, top=200)

        axes_geometry = o3d.geometry.LineSet(o3d.utility.Vector3dVector([[0, 0, 0],
                                                                         [1, 0, 0],
                                                                         [0, 1, 0],
                                                                         [0, 0, 1]]),
                                             o3d.utility.Vector2iVector([[0, 1], [0, 2], [0, 3]]))
        axes_geometry.scale(20, [0, 0, 0])
        axes_geometry.colors = o3d.utility.Vector3dVector([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        vis.add_geometry(axes_geometry, reset_bounding_box=True)

        ctr = vis.get_view_control()
        ctr.set_lookat([0, 0, 0])
        ctr.set_up([0, -1, 0])
        # vector from the lookat point to the camera
        # make gaze from the camera to lookat point left-ward and down-ward
        ctr.set_front([0.5, -0.5, -0.5])
        ctr.set_zoom(1.0)
        ctr.set_constant_z_far(200.0)

        view_status = vis.get_view_status()
        view_status_time = time.monotonic()
        visualisation_idle_timeout = 60
        while True:
            close_vis = False
            geometries = []
            for rgbd_frame_idx, (prev_camera_extrinsic, camera_extrinsic) in enumerate(zip([None] + camera_extrinsics[:-1], camera_extrinsics)):
                # The extrinsic matrix transforms from world coordinates to camera coordinates
                camera_lines = o3d.geometry.LineSet.create_camera_visualization(view_width_px=image_size[0], view_height_px=image_size[1],
                                                                                intrinsic=geometric_intrinsic(camera_intrinsic),
                                                                                extrinsic=camera_extrinsic)
                camera_lines.paint_uniform_color([0, 0.5, 1])
                if prev_camera_extrinsic is not None:
                    camera_lines.points = o3d.utility.Vector3dVector(np.vstack([camera_lines.points,
                                                                                np.linalg.inv(prev_camera_extrinsic)[:3, 3],
                                                                                np.linalg.inv(camera_extrinsic)[:3, 3]]))
                    camera_lines.lines = o3d.utility.Vector2iVector(np.vstack([camera_lines.lines,
                                                                               [len(camera_lines.points) - 2, len(camera_lines.points) - 1]]))
                    camera_lines.colors = o3d.utility.Vector3dVector(np.vstack([camera_lines.colors,
                                                                                [1, 0, 0.5]]))
                vis.add_geometry(camera_lines, reset_bounding_box=False)
                geometries.append(camera_lines)

                synthetic_camera_extrinsic, camera_intrinsic_stepped, depth_kernels, color_img, depth_img = integrated_weighted_depth_kernels[rgbd_frame_idx]

                # Depth values larger than depth_trunc are truncated to 0
                rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.nan_to_num(color_img, nan=127).astype(np.uint8)),
                                                                                o3d.geometry.Image(depth_img),
                                                                                depth_scale=1.0, depth_trunc=np.inf,
                                                                                convert_rgb_to_intensity=False)

                rgbd_pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_image,
                                                                          o3d.camera.PinholeCameraIntrinsic(np.array(rgbd_image.depth).shape[1],
                                                                                                            np.array(rgbd_image.depth).shape[0],
                                                                                                            geometric_intrinsic(camera_intrinsic_stepped)),
                                                                          synthetic_camera_extrinsic)

                vis.add_geometry(rgbd_pcd, reset_bounding_box=False)

                start_time = time.monotonic()
                while True:
                    close_vis = not vis.poll_events()
                    vis.update_renderer()
                    new_view_status = vis.get_view_status()
                    if new_view_status != view_status:
                        view_status = new_view_status
                        view_status_time = time.monotonic()
                    elif time.monotonic() > view_status_time + visualisation_idle_timeout:
                        close_vis = True
                    if close_vis or time.monotonic() > start_time + 0.05:
                        break

                vis.remove_geometry(rgbd_pcd, reset_bounding_box=False)

                if close_vis:
                    break

            if close_vis:
                break

            for geometry in geometries:
                vis.remove_geometry(geometry, reset_bounding_box=False)

        vis.destroy_window()

    # %%

    # Optimise integrated weighted depths with surface gradient regularisation, batched over all frames

    plt.close('Optimised integrated weighted depth')

    depth_img_shape = set(depth_img.shape for _, _, _, _, depth_img in integrated_weighted_depth_kernels)
    assert len(depth_img_shape) == 1
    depth_img_shape = depth_img_shape.pop()

    frame_count = len(integrated_weighted_depth_kernels)
    model_depths = torch.full((frame_count,) + depth_img_shape, fill_value=np.mean(frustum_sample_zs), dtype=torch.float32, requires_grad=True)

    depth_kernel_fuv = []
    depth_kernel_z = []
    depth_kernel_weights = []
    for ref_frame_idx, (synthetic_camera_extrinsic, camera_intrinsic_stepped, depth_kernels, color_img, depth_img) in enumerate(integrated_weighted_depth_kernels):
        depth_kernels_array = np.array(depth_kernels)
        depth_kernel_fuv.append(np.hstack([np.full((len(depth_kernels), 1), fill_value=ref_frame_idx), depth_kernels_array[:, :2]]))
        depth_kernel_z.append(depth_kernels_array[:, 2])
        depth_kernel_frame_weights = depth_kernels_array[:, 3]
        depth_kernel_weights.append(depth_kernel_frame_weights / np.sum(depth_kernel_frame_weights))
    depth_kernel_fuv = torch.tensor(np.vstack(depth_kernel_fuv), dtype=torch.int32)
    depth_kernel_z = torch.tensor(np.hstack(depth_kernel_z), dtype=torch.float32)
    depth_kernel_weights = torch.tensor(np.hstack(depth_kernel_weights), dtype=torch.float32)

    gamma_softplus_alpha = torch.tensor(2, dtype=torch.float32)

    laplacian_kernel_2d = torch.tensor(cv2.Laplacian(np.pad([[1]], 1).astype(np.float32), ddepth=cv2.CV_32F, borderType=cv2.BORDER_CONSTANT), dtype=torch.float32)[None, None, :, :]
    laplacian_kernel_1d = torch.tensor([1, -2, 1], dtype=torch.float32)[None, None, :]

    model_spring_depths = torch.zeros((frame_count,) + depth_img_shape, dtype=torch.float32)

    # If model_depths is not included as an argument then torch.cuda.make_graphed_callables(loss_fn, sample_args=...) raises
    # ValueError: grad requires non-empty inputs.
    # when executing the backward pass
    def loss_fn(model_depths, temperature, spring_constant):
        depth_samples = model_depths[depth_kernel_fuv[:, 0], depth_kernel_fuv[:, 2], depth_kernel_fuv[:, 1]]

        depth_err = depth_samples - depth_kernel_z

        threshold = 3.0 * (1 - temperature) + 30.0 * temperature
        depth_err_losses = gamma_softplus(depth_err, threshold=threshold, alpha=gamma_softplus_alpha, relative_outer_gradient=0.01)
        #depth_err_losses = 1 - 1 / torch.sqrt(1 + torch.pow(depth_err * 3.0 / threshold, 2))

        # torch.nn.functional.pad(mode='replicate') is non-deterministic.
        # This can be resolved with torch.use_deterministic_algorithms(True) but not in conjunction with torch.cuda.make_graphed_callables()
        # as it raises RuntimeError: CUDA error: operation not permitted when stream is capturing

        # Compute 1D Laplacian for border pixels instead.

        # Either of the following may be required if torch.nn.functional.conv2d() produces non-deterministic results:
        #   torch.backends.cudnn.deterministic = True
        #   with torch.backends.cudnn.flags(enabled=True, deterministic=True):
        if False:
            # torch.nn.functional.pad() pad parameter is specified as left, right pairs in from the last dimension to the first dimension
            # for constant padding, or to the second dimension for circular, replicate and reflection padding
            depth_laplacian = torch.nn.functional.conv2d(torch.nn.functional.pad(model_depths, (1, 1, 1, 1), mode='replicate')[:, None, :, :],
                                                         laplacian_kernel_2d, padding='valid')
        else:
            if True:
                depth_laplacian_2d = torch.nn.functional.conv2d(model_depths[:, None, :, :], laplacian_kernel_2d, padding='valid')
            else:
                depth_laplacian_2d = (model_depths[:, 2:, 1:-1] + model_depths[:, :-2, 1:-1]
                                      + model_depths[:, 1:-1, 2:] + model_depths[:, 1:-1, :-2]
                                      - 4 * model_depths[:, 1:-1, 1:-1])
            depth_laplacian_borders = [torch.nn.functional.conv1d(model_depths[:, :1, :], laplacian_kernel_1d, padding='valid'),
                                       torch.nn.functional.conv1d(model_depths[:, -1:, :], laplacian_kernel_1d, padding='valid'),
                                       torch.nn.functional.conv1d(model_depths[:, :, :1].transpose(1, 2), laplacian_kernel_1d, padding='valid'),
                                       torch.nn.functional.conv1d(model_depths[:, :, -1:].transpose(1, 2), laplacian_kernel_1d, padding='valid')]
            depth_laplacian = torch.cat([depth_laplacian_borders.flatten() for depth_laplacian_borders in depth_laplacian_borders]
                                        + [depth_laplacian_2d.flatten()])

        return (torch.sum(depth_err_losses * depth_kernel_weights)
                + 0.5 * torch.mean(torch.pow(depth_laplacian, 2)) * frame_count
                + spring_constant * torch.mean(torch.pow(model_depths - model_spring_depths, 2)) * frame_count)

    graphed_loss_fn = torch.cuda.make_graphed_callables(loss_fn, sample_args=(model_depths, torch.tensor(0, dtype=torch.float32), torch.tensor(0, dtype=torch.float32)))

    lr = 0.005
    num_steps = 20000
    convergence_criterion = {'atol': 1e-4, 'window_size': 500, 'min_num_steps': 1000}
    optimiser = torch.optim.Adam([model_depths], lr=lr, fused=torch.get_default_device().type=='cuda')
    lr_lambda = lambda epoch: (np.sin(min((epoch + 1) / convergence_criterion['min_num_steps'], 0.5) * np.pi)
                               * np.power(0.1, max(epoch - 0.5 * convergence_criterion['min_num_steps'], 0) / num_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda=lr_lambda)
    losses = []
    for optim_step in range(num_steps):
        optimiser.zero_grad()
        temperature = (1 + np.cos(np.pi * min(optim_step / convergence_criterion['min_num_steps'], 1))) / 2
        loss = graphed_loss_fn(model_depths, torch.tensor(temperature, dtype=torch.float32), torch.tensor(0, dtype=torch.float32))
        loss.backward()
        optimiser.step()
        scheduler.step()
        losses.append(loss.numpy(force=True))
        loss_window_std = np.std(losses[-convergence_criterion['window_size']:])
        if optim_step % 100 == 0:
            print('optim_step', optim_step, 'loss', losses[-1], 'loss_window_std', loss_window_std,
                  'learning rate', np.round(scheduler.get_last_lr()[0], 6), 'temperature', np.round(temperature, 3))
        if optim_step >= convergence_criterion['min_num_steps'] and loss_window_std < convergence_criterion['atol']:
            break

    print('len(losses)', len(losses))
    print('initial, first, final loss', losses[0], losses[convergence_criterion['min_num_steps']], losses[-1])
    print('highest, lowest loss', np.max(losses[convergence_criterion['min_num_steps']:]), np.min(losses[convergence_criterion['min_num_steps']:]))

    """
    plt.figure(figsize=(16, 10))
    plt.suptitle('losses')
    ax = plt.subplot(4, 1, 1)
    plt.plot(losses)
    ax = plt.subplot(4, 1, 2, sharex=ax)
    plt.semilogy(losses)
    ax = plt.subplot(4, 1, 3, sharex=ax)
    plt.plot(np.arange(convergence_criterion['min_num_steps'], len(losses)), losses[convergence_criterion['min_num_steps']:])
    ax = plt.subplot(4, 1, 4, sharex=ax)
    plt.semilogy(np.arange(convergence_criterion['min_num_steps'], len(losses)), losses[convergence_criterion['min_num_steps']:])
    plt.tight_layout()
    """

    model_depth_imgs = model_depths.numpy(force=True)

    spring_displacement = 1.0
    spring_constant = 1e-2

    with torch.no_grad():
        model_spring_depths.copy_(model_depths - spring_displacement)

    lr = 0.005
    num_steps = 10000
    convergence_criterion = {'atol': 1e-4, 'window_size': 500, 'min_num_steps': 1000}
    optimiser = torch.optim.Adam([model_depths], lr=lr, fused=torch.get_default_device().type=='cuda')
    lr_lambda = lambda epoch: (np.sin(min((epoch + 1) / convergence_criterion['min_num_steps'], 0.5) * np.pi)
                               * np.power(0.1, max(epoch - 0.5 * convergence_criterion['min_num_steps'], 0) / num_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda=lr_lambda)
    losses = []
    for optim_step in range(num_steps):
        optimiser.zero_grad()
        loss = graphed_loss_fn(model_depths, torch.tensor(0, dtype=torch.float32), torch.tensor(spring_constant, dtype=torch.float32))
        loss.backward()
        optimiser.step()
        scheduler.step()
        losses.append(loss.numpy(force=True))
        loss_window_std = np.std(losses[-convergence_criterion['window_size']:])
        if optim_step % 100 == 0:
            print('optim_step', optim_step, 'loss', losses[-1], 'loss_window_std', loss_window_std,
                  'learning rate', np.round(scheduler.get_last_lr()[0], 6))
        if optim_step >= convergence_criterion['min_num_steps'] and loss_window_std < convergence_criterion['atol']:
            break

    print('len(losses)', len(losses))
    print('initial, first, final loss', losses[0], losses[convergence_criterion['min_num_steps']], losses[-1])
    print('highest, lowest loss', np.max(losses[convergence_criterion['min_num_steps']:]), np.min(losses[convergence_criterion['min_num_steps']:]))

    model_depths_displacement = model_depth_imgs - model_depths.numpy(force=True)

    model_depth_images = []
    for ref_frame_idx, (synthetic_camera_extrinsic, camera_intrinsic_stepped, depth_kernels, color_img, depth_img) in enumerate(integrated_weighted_depth_kernels):
        model_depth_img = model_depth_imgs[ref_frame_idx, :, :]
        model_depth_confidence = np.clip(1 - model_depths_displacement[ref_frame_idx, :, :] / spring_displacement, 0, 1)

        model_depth_images.append((model_depth_img, model_depth_confidence))

        if ipython_env:
            plt.figure('Optimised integrated weighted depth', figsize=(16, 10))
            setup_new_fig_page()
            plt.suptitle(f'frame idx: {ref_frame_idx}')
            ax = plt.subplot(2, 3, 1)
            plt.imshow(depth_img, vmin=camera_pull_back_z, vmax=camera_pull_back_z+30)
            plt.title('integrated depth')
            ax = plt.subplot(2, 3, 2, sharex=ax, sharey=ax)
            plt.imshow(model_depth_img, vmin=camera_pull_back_z, vmax=camera_pull_back_z+30)
            plt.title('optimised depth')
            ax = plt.subplot(2, 3, 3, sharex=ax, sharey=ax)
            ax.set_facecolor('grey')
            plt.imshow(model_depth_img - depth_img, vmin=-30, vmax=30, cmap='seismic')
            plt.title('optimised - integrated depth')
            ax = plt.subplot(2, 3, 4, sharex=ax, sharey=ax)
            plt.imshow(model_depth_confidence, vmin=0, vmax=1)
            plt.title('optimised depth confidence')
            ax = plt.subplot(2, 3, 5, sharex=ax, sharey=ax)
            plt.imshow(color_img / 255)
            plt.title('integrated colour image')
            plt.tight_layout()
            stash_fig_page()

    # %%

    plt.close('Optimised integrated weighted masked depth')

    masked_model_depth_images = []
    for ref_frame_idx, (model_depth_img, model_depth_confidence) in enumerate(model_depth_images):
        model_depth_mask = skimage.filters.apply_hysteresis_threshold(model_depth_confidence, low=0.1, high=0.9)
        masked_model_depth_img = np.array(model_depth_img)
        masked_model_depth_img[~model_depth_mask] = np.nan
        masked_model_depth_images.append(masked_model_depth_img)

        if ipython_env:
            plt.figure('Optimised integrated weighted masked depth', figsize=(16, 10))
            setup_new_fig_page()
            plt.suptitle(f'frame idx: {ref_frame_idx}')
            ax = plt.subplot(2, 2, 1)
            plt.imshow(model_depth_img, vmin=camera_pull_back_z, vmax=camera_pull_back_z+30)
            plt.title('optimised depth')
            ax = plt.subplot(2, 2, 2, sharex=ax, sharey=ax)
            plt.imshow(model_depth_confidence, vmin=0, vmax=1)
            plt.title('optimised depth confidence')
            ax = plt.subplot(2, 2, 3, sharex=ax, sharey=ax)
            plt.imshow(model_depth_mask)
            plt.title('depth mask')
            ax = plt.subplot(2, 2, 4, sharex=ax, sharey=ax)
            plt.imshow(masked_model_depth_img, vmin=camera_pull_back_z, vmax=camera_pull_back_z+30)
            plt.title('masked optimised depth')
            plt.tight_layout()
            stash_fig_page()

    # %%

    if ipython_env:
        vis = o3d.visualization.Visualizer()
        vis.create_window(width=1024, height=768, left=200, top=200)

        axes_geometry = o3d.geometry.LineSet(o3d.utility.Vector3dVector([[0, 0, 0],
                                                                         [1, 0, 0],
                                                                         [0, 1, 0],
                                                                         [0, 0, 1]]),
                                             o3d.utility.Vector2iVector([[0, 1], [0, 2], [0, 3]]))
        axes_geometry.scale(20, [0, 0, 0])
        axes_geometry.colors = o3d.utility.Vector3dVector([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        vis.add_geometry(axes_geometry, reset_bounding_box=True)

        ctr = vis.get_view_control()
        ctr.set_lookat([0, 0, 0])
        ctr.set_up([0, -1, 0])
        # vector from the lookat point to the camera
        # make gaze from the camera to lookat point left-ward and down-ward
        ctr.set_front([0.5, -0.5, -0.5])
        ctr.set_zoom(1.0)
        ctr.set_constant_z_far(200.0)

        view_status = vis.get_view_status()
        view_status_time = time.monotonic()
        visualisation_idle_timeout = 60
        while True:
            close_vis = False
            geometries = []
            for rgbd_frame_idx, (prev_camera_extrinsic, camera_extrinsic) in enumerate(zip([None] + camera_extrinsics[:-1], camera_extrinsics)):
                # The extrinsic matrix transforms from world coordinates to camera coordinates
                camera_lines = o3d.geometry.LineSet.create_camera_visualization(view_width_px=image_size[0], view_height_px=image_size[1],
                                                                                intrinsic=geometric_intrinsic(camera_intrinsic),
                                                                                extrinsic=camera_extrinsic)
                camera_lines.paint_uniform_color([0, 0.5, 1])
                if prev_camera_extrinsic is not None:
                    camera_lines.points = o3d.utility.Vector3dVector(np.vstack([camera_lines.points,
                                                                                np.linalg.inv(prev_camera_extrinsic)[:3, 3],
                                                                                np.linalg.inv(camera_extrinsic)[:3, 3]]))
                    camera_lines.lines = o3d.utility.Vector2iVector(np.vstack([camera_lines.lines,
                                                                               [len(camera_lines.points) - 2, len(camera_lines.points) - 1]]))
                    camera_lines.colors = o3d.utility.Vector3dVector(np.vstack([camera_lines.colors,
                                                                                [1, 0, 0.5]]))
                vis.add_geometry(camera_lines, reset_bounding_box=False)
                geometries.append(camera_lines)

                synthetic_camera_extrinsic, camera_intrinsic_stepped, depth_kernels, color_img, depth_img = integrated_weighted_depth_kernels[rgbd_frame_idx]

                model_depth_img = masked_model_depth_images[rgbd_frame_idx]

                # Depth values larger than depth_trunc are truncated to 0
                rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.nan_to_num(color_img, nan=127).astype(np.uint8)),
                                                                                o3d.geometry.Image(model_depth_img),
                                                                                depth_scale=1.0, depth_trunc=np.inf,
                                                                                convert_rgb_to_intensity=False)

                rgbd_pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_image,
                                                                          o3d.camera.PinholeCameraIntrinsic(np.array(rgbd_image.depth).shape[1],
                                                                                                            np.array(rgbd_image.depth).shape[0],
                                                                                                            geometric_intrinsic(camera_intrinsic_stepped)),
                                                                          synthetic_camera_extrinsic)

                vis.add_geometry(rgbd_pcd, reset_bounding_box=False)

                start_time = time.monotonic()
                while True:
                    close_vis = not vis.poll_events()
                    vis.update_renderer()
                    new_view_status = vis.get_view_status()
                    if new_view_status != view_status:
                        view_status = new_view_status
                        view_status_time = time.monotonic()
                    elif time.monotonic() > view_status_time + visualisation_idle_timeout:
                        close_vis = True
                    if close_vis or time.monotonic() > start_time + 0.05:
                        break

                vis.remove_geometry(rgbd_pcd, reset_bounding_box=False)

                if close_vis:
                    break

            if close_vis:
                break

            for geometry in geometries:
                vis.remove_geometry(geometry, reset_bounding_box=False)

        vis.destroy_window()

    # %%

    integrated_weighted_canvas_meshes = []

    for ref_frame_idx, ((synthetic_camera_extrinsic, camera_intrinsic_stepped, depth_kernels, color_img, depth_img),
                        model_depth_img) in enumerate(zip(integrated_weighted_depth_kernels, masked_model_depth_images)):
        hs, ws = model_depth_img.shape
        uv_grids = np.mgrid[0:hs, 0:ws][::-1]
        uvs = np.vstack([uv.flatten() for uv in uv_grids])
        uvcs = uvs - camera_intrinsic_stepped[:2, 2:]
        xys = np.linalg.inv(camera_intrinsic_stepped[:2, :2]) @ uvcs

        vertices = np.vstack([xys, np.ones(xys.shape[1],)]) * model_depth_img.flatten()

        # Anticlockwise ordering
        vertex_idxs = uv_grids[0, :, :] + ws * uv_grids[1, :, :]
        upper_triangle_idxs = np.vstack([vertex_idxs[:-1, :-1].flatten(), vertex_idxs[1:, :-1].flatten(), vertex_idxs[:-1, 1:].flatten()])
        lower_triangle_idxs = np.vstack([vertex_idxs[1:, 1:].flatten(), vertex_idxs[:-1, 1:].flatten(), vertex_idxs[1:, :-1].flatten()])
        triangle_idxs = np.hstack([upper_triangle_idxs, lower_triangle_idxs])

        canvas_mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices.T),
                                                o3d.utility.Vector3iVector(triangle_idxs.T))
        canvas_mesh.vertex_colors = o3d.utility.Vector3dVector(np.nan_to_num(color_img, nan=127).reshape((-1, 3)) / 255)
        canvas_mesh.compute_vertex_normals()
        # Orient normals towards the camera
        vertex_normals = np.array(canvas_mesh.vertex_normals).T
        reoriented_vertex_normals = vertex_normals * np.sign(np.sum(-vertex_normals * vertices, axis=0))
        canvas_mesh.vertex_normals = o3d.utility.Vector3dVector(reoriented_vertex_normals.T)

        canvas_mesh.transform(np.linalg.inv(synthetic_camera_extrinsic))

        integrated_weighted_canvas_meshes.append(canvas_mesh)

    # %%

    if ipython_env:
        vertex_normal_lines = []
        for mesh in integrated_weighted_canvas_meshes:
            vertices = np.asarray(mesh.vertices)
            normals = np.asarray(mesh.vertex_normals)

            line_length = 1.0
            points = np.vstack([vertices, vertices + line_length * normals])
            lines = np.arange(points.shape[0]).reshape((2, -1)).T
            colors = np.array([1, 0, 0]) * np.ones((lines.shape[0], 1))

            normal_lines = o3d.geometry.LineSet(
                points=o3d.utility.Vector3dVector(points),
                lines=o3d.utility.Vector2iVector(lines),
            )
            normal_lines.colors = o3d.utility.Vector3dVector(colors)

            vertex_normal_lines.append(normal_lines)

        vis = o3d.visualization.Visualizer()
        vis.create_window(width=1024, height=768, left=200, top=200)

        axes_geometry = o3d.geometry.LineSet(o3d.utility.Vector3dVector([[0, 0, 0],
                                                                         [1, 0, 0],
                                                                         [0, 1, 0],
                                                                         [0, 0, 1]]),
                                             o3d.utility.Vector2iVector([[0, 1], [0, 2], [0, 3]]))
        axes_geometry.scale(20, [0, 0, 0])
        axes_geometry.colors = o3d.utility.Vector3dVector([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        vis.add_geometry(axes_geometry, reset_bounding_box=True)

        ctr = vis.get_view_control()
        ctr.set_lookat([0, 0, 0])
        ctr.set_up([0, -1, 0])
        # vector from the lookat point to the camera
        # make gaze from the camera to lookat point left-ward and down-ward
        ctr.set_front([0.5, -0.5, -0.5])
        ctr.set_zoom(1.0)
        ctr.set_constant_z_far(200.0)

        view_status = vis.get_view_status()
        view_status_time = time.monotonic()
        visualisation_idle_timeout = 60
        while True:
            close_vis = False
            geometries = []
            for rgbd_frame_idx, (prev_camera_extrinsic, camera_extrinsic) in enumerate(zip([None] + camera_extrinsics[:-1], camera_extrinsics)):
                # The extrinsic matrix transforms from world coordinates to camera coordinates
                camera_lines = o3d.geometry.LineSet.create_camera_visualization(view_width_px=image_size[0], view_height_px=image_size[1],
                                                                                intrinsic=geometric_intrinsic(camera_intrinsic),
                                                                                extrinsic=camera_extrinsic)
                camera_lines.paint_uniform_color([0, 0.5, 1])
                if prev_camera_extrinsic is not None:
                    camera_lines.points = o3d.utility.Vector3dVector(np.vstack([camera_lines.points,
                                                                                np.linalg.inv(prev_camera_extrinsic)[:3, 3],
                                                                                np.linalg.inv(camera_extrinsic)[:3, 3]]))
                    camera_lines.lines = o3d.utility.Vector2iVector(np.vstack([camera_lines.lines,
                                                                               [len(camera_lines.points) - 2, len(camera_lines.points) - 1]]))
                    camera_lines.colors = o3d.utility.Vector3dVector(np.vstack([camera_lines.colors,
                                                                                [1, 0, 0.5]]))
                vis.add_geometry(camera_lines, reset_bounding_box=False)
                geometries.append(camera_lines)

                synthetic_camera_extrinsic, camera_intrinsic_stepped, depth_kernels, color_img, depth_img = integrated_weighted_depth_kernels[rgbd_frame_idx]

                mesh = o3d.geometry.TriangleMesh(integrated_weighted_canvas_meshes[rgbd_frame_idx])
                mesh.vertex_normals = o3d.utility.Vector3dVector()
                normal_lines = vertex_normal_lines[rgbd_frame_idx]

                vis.add_geometry(mesh, reset_bounding_box=False)
                vis.add_geometry(normal_lines, reset_bounding_box=False)

                start_time = time.monotonic()
                while True:
                    close_vis = not vis.poll_events()
                    vis.update_renderer()
                    new_view_status = vis.get_view_status()
                    if new_view_status != view_status:
                        view_status = new_view_status
                        view_status_time = time.monotonic()
                    elif time.monotonic() > view_status_time + visualisation_idle_timeout:
                        close_vis = True
                    if close_vis or time.monotonic() > start_time + 0.05:
                        break

                vis.remove_geometry(mesh, reset_bounding_box=False)
                vis.remove_geometry(normal_lines, reset_bounding_box=False)

                if close_vis:
                    break

            if close_vis:
                break

            for geometry in geometries:
                vis.remove_geometry(geometry, reset_bounding_box=False)

        vis.destroy_window()

    # %%

    output_path = output_dirpath / 'integrated_depth_images.pickle'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'wb') as pickle_file:
        pickle.dump({'camera_pull_back_z': camera_pull_back_z,
                     'synthetic_camera_zoom': synthetic_camera_zoom,
                     'synthetic_image_size': synthetic_image_size,
                     'synthetic_camera_intrinsics': synthetic_camera_intrinsics,
                     'synthetic_camera_extrinsics': synthetic_camera_extrinsics,
                     'model_depth_images': model_depth_images,
                     'integrated_weighted_canvas_meshes': [{'vertices': np.array(canvas_mesh.vertices, dtype=np.float32),
                                                            'triangles': np.array(canvas_mesh.triangles),
                                                            'vertex_normals': np.array(canvas_mesh.vertex_normals, dtype=np.float32),
                                                            'vertex_colors': np.array(canvas_mesh.vertex_colors, dtype=np.float32)}
                                                           for canvas_mesh in integrated_weighted_canvas_meshes],
                     'integrated_weighted_depth_kernels': integrated_weighted_depth_kernels},
                    pickle_file)

    # %%

    post_to_pipeline_server((f'{working_subdir} / {output_dirpath.name}', None))
