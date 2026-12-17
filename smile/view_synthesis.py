"""
Compare the projection errors between each frame by casting camera rays onto
their respective canvas/surface meshes.
Select target frames for view synthesis by optimising a loss function designed
to converge on a subset of frames that represent clusters of similar views.
Generate synthetic views by optimising the projection and intensity mapping
of each synthesised image point.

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
from image_filtering import rgb_to_gray, nan_gaussian_filter
from weighting_functions import cauchy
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
    input_source_dirpath = workspace_dirpath / 'integrate_depth_images'
    output_dirpath = workspace_dirpath / 'view_synthesis'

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

    input_path = input_source_dirpath / 'integrated_depth_images.pickle'
    with open(input_path, 'rb') as pickle_file:
        data = pickle.load(pickle_file)
        camera_pull_back_z = data['camera_pull_back_z']
        synthetic_camera_zoom = data['synthetic_camera_zoom']
        synthetic_image_size = data['synthetic_image_size']
        synthetic_camera_intrinsics = data['synthetic_camera_intrinsics']
        synthetic_camera_extrinsics = data['synthetic_camera_extrinsics']
        model_depth_images = data['model_depth_images']
        integrated_weighted_canvas_meshes = []
        for canvas_mesh_data in data['integrated_weighted_canvas_meshes']:
            canvas_mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(canvas_mesh_data['vertices']),
                                                    o3d.utility.Vector3iVector(canvas_mesh_data['triangles']))
            canvas_mesh.vertex_normals = o3d.utility.Vector3dVector(canvas_mesh_data['vertex_normals'])
            canvas_mesh.vertex_colors = o3d.utility.Vector3dVector(canvas_mesh_data['vertex_colors'])
            integrated_weighted_canvas_meshes.append(canvas_mesh)
        integrated_weighted_depth_kernels = data['integrated_weighted_depth_kernels']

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

    def get_frame_idxs_cmap(frame_idxs, N):
        assert np.all(frame_idxs) >= 0
        padded_frame_idxs = np.pad(frame_idxs, pad_width=((1, 1), (1, 1)), mode='constant', constant_values=-1)
        neighbouring_frame_idxs = np.stack([padded_frame_idxs[1:-1, 1:-1],
                                            padded_frame_idxs[:-2, :-2],
                                            padded_frame_idxs[1:-1, :-2],
                                            padded_frame_idxs[2:, :-2],
                                            padded_frame_idxs[:-2, 1:-1],
                                            padded_frame_idxs[2:, 1:-1],
                                            padded_frame_idxs[:-2, 2:],
                                            padded_frame_idxs[1:-1, 2:],
                                            padded_frame_idxs[2:, 2:]],
                                           axis=-1)
        neighbour_map = collections.defaultdict(set)
        for idxs in neighbouring_frame_idxs.reshape((-1, neighbouring_frame_idxs.shape[-1])):
            neighbour_map[idxs[0]].update(idxs[1:])
        G = networkx.Graph()
        for idx, neighbour_idxs in neighbour_map.items():
            for neighbour_idx in neighbour_idxs - set([idx, -1]):
                G.add_edge(idx, neighbour_idx)
        graph_colouring = networkx.coloring.greedy_color(G)
        graph_colouring_counts = collections.Counter(graph_colouring.values())
        assert sorted(graph_colouring_counts) == list(range(len(graph_colouring_counts)))
        graph_colouring_cmap_boundaries = np.cumsum([0] + [graph_colouring_counts[graph_colour] for graph_colour in sorted(graph_colouring_counts)]) / len(graph_colouring)
        graph_colour_cmap_boundaries = np.vstack([graph_colouring_cmap_boundaries[:-1], graph_colouring_cmap_boundaries[1:]]).T
        graph_colour_cmap_boundary_contraction = 0.2 / max(len(graph_colouring_counts) - 1, 1)
        graph_colour_cmap_boundaries[1:, 0] += graph_colour_cmap_boundary_contraction
        graph_colour_cmap_boundaries[:-1, 1] -= graph_colour_cmap_boundary_contraction
        cmap_colours = np.zeros((N, 4))
        for graph_colour in sorted(graph_colouring_counts):
            cmap_seq = list(matplotlib.colormaps['nipy_spectral'](np.linspace(graph_colour_cmap_boundaries[graph_colour, 0],
                                                                              graph_colour_cmap_boundaries[graph_colour, 1],
                                                                              graph_colouring_counts[graph_colour])))
            for frame_idx, colour_idx in graph_colouring.items():
                if colour_idx == graph_colour:
                    cmap_colours[frame_idx] = cmap_seq.pop(0)
        return matplotlib.colors.ListedColormap(cmap_colours)

    # %%

    # Select target view synthesis frames by maximising a function of the frame mesh ray cast grid mapping score
    # and the relative surface area of the frame mesh.

    ray_cast_scenes = []
    for canvas_mesh in integrated_weighted_canvas_meshes:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(canvas_mesh))
        ray_cast_scenes.append(scene)

    def ray_cast_grid_points(ref_frame_idx, camera_extrinsic, camera_intrinsic, w, h):
        scene = ray_cast_scenes[ref_frame_idx]

        # Rays that exactly intersect vertices or edges may not register a raycasting hit due to floating point precision.
        # In such cases, t_hit values are returned as NaN. Workaround by adding ray jitter / offset.
        # TODO: Consider using multiple ray sampling
        extrinsic_matrix = np.block([[np.identity(3), np.full((3, 1), fill_value=1e-6)], [0, 0, 0, 1]]) @ camera_extrinsic
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(intrinsic_matrix=geometric_intrinsic(camera_intrinsic),
                                                                  extrinsic_matrix=extrinsic_matrix,
                                                                  width_px=w, height_px=h)

        casted_rays = scene.cast_rays(rays)
        depth_img = casted_rays['t_hit'].numpy()
        no_intersection_mask = ~np.isfinite(depth_img)
        depth_img[no_intersection_mask] = np.nan

        surface_normals = casted_rays['primitive_normals'].numpy()
        surface_normals[no_intersection_mask, :] = np.nan
        assert np.allclose(np.linalg.norm(surface_normals[~no_intersection_mask], axis=-1), 1)

        ray_directions = rays.numpy()[:, :, 3:]
        ray_directions = ray_directions / np.linalg.norm(ray_directions, axis=-1, keepdims=True)

        normal_coincidence_img = -np.sum(ray_directions * surface_normals, axis=-1)

        depth_predictions = depth_img.flatten()

        yg, xg = np.mgrid[0:h, 0:w].reshape((2, -1)).astype(int)
        uvg = np.vstack([xg, yg]) - camera_intrinsic[:2, 2:]
        xyg = np.linalg.inv(camera_intrinsic[:2, :2]) @ uvg
        xy1g = np.vstack([xyg, np.ones((xyg.shape[1],))])
        return xy1g * depth_predictions, xy1g, xg, yg, depth_img, normal_coincidence_img

    # Compute the projection errors between camera frames and their associated canvas meshes to serve as a cost
    # measure between them when optimising the mapped frame regions and their boundaries for view synthesis

    # Cast rays from each reference frame's camera onto the canvas meshes of the reference frame and comparison frame.
    # Project the ray canvas intersection points onto the comparison frame's imaging plane.
    # Calculate the projection errors between the two sets of projected points.
    # This serves as a measure of interframe structural dissimilarities/incompatibilities between camera frames which
    # is used to calculate the interframe cost (the cost between two frames at their mapped interface in the synthetic view).

    interframe_projection_errors = np.zeros((len(key_frame_indices),) * 2, dtype=np.float32)
    for ref_frame_idx in range(len(key_frame_indices)):
        print('Calculating interframe projection errors ref_frame_idx', ref_frame_idx)

        img = frame_images[ref_frame_idx]

        h, w = img.shape[:2]
        grid_step = 5

        assert w % grid_step == 0 and h % grid_step == 0
        ws, hs = w // grid_step, h // grid_step

        camera_intrinsic_stepped = np.block([[camera_intrinsic[:2, :2] / grid_step, (camera_intrinsic[:2, 2:] + 0.5) / grid_step - 0.5], [0, 0, 1]])

        ref_xyzsg, _, _, _, _, _ = ray_cast_grid_points(ref_frame_idx, camera_extrinsics[ref_frame_idx], camera_intrinsic_stepped, ws, hs)

        for frame_idx in range(len(key_frame_indices)):

            xyzsg, _, _, _, _, _ = ray_cast_grid_points(frame_idx, camera_extrinsics[ref_frame_idx], camera_intrinsic_stepped, ws, hs)

            camera_transform = camera_extrinsics[frame_idx] @ np.linalg.inv(camera_extrinsics[ref_frame_idx])

            ref_projected_points = camera_intrinsic @ (camera_transform[:3, :3] @ ref_xyzsg + camera_transform[:3, 3:])
            ref_projected_points = ref_projected_points[:2, :] / ref_projected_points[2, :]

            projected_points = camera_intrinsic @ (camera_transform[:3, :3] @ xyzsg + camera_transform[:3, 3:])
            projected_points = projected_points[:2, :] / projected_points[2, :]

            projection_errors = np.linalg.norm(np.linalg.inv(camera_intrinsic[:2, :2]) @ (projected_points - ref_projected_points), axis=0)

            inlier_mask = ((ref_projected_points[0, :] > -0.5) & (ref_projected_points[0, :] < w - 0.5)
                           & (ref_projected_points[1, :] > -0.5) & (ref_projected_points[1, :] < h - 0.5)
                           & (projected_points[0, :] > -0.5) & (projected_points[0, :] < w - 0.5)
                           & (projected_points[1, :] > -0.5) & (projected_points[1, :] < h - 0.5))
            projection_errors[~inlier_mask] = np.nan

            if np.any(np.isfinite(projection_errors)):
                interframe_projection_errors[ref_frame_idx, frame_idx] = np.percentile(np.nan_to_num(projection_errors), 80)
            else:
                interframe_projection_errors[ref_frame_idx, frame_idx] = np.nan

    symmetric_interframe_projection_errors = np.stack([interframe_projection_errors, interframe_projection_errors.T])
    symmetric_interframe_projection_errors[:, np.all(~np.isfinite(symmetric_interframe_projection_errors), axis=0)] = 0
    interframe_costs = 1 - cauchy(np.nanmean(symmetric_interframe_projection_errors, axis=0), 0.03)

    if ipython_env:
        plt.figure('Interframe costs', figsize=(16, 10))
        plt.clf()
        ax = plt.subplot(1, 2, 1)
        plt.imshow(interframe_projection_errors)
        plt.title('interframe_projection_errors')
        plt.subplot(1, 2, 2, sharex=ax, sharey=ax)
        plt.imshow(interframe_costs)
        plt.title('interframe_costs')
        plt.tight_layout()

    # %%

    interframe_angles = []
    for primary_frame_camera_extrinsic in synthetic_camera_extrinsics:
        interframe_angles.append([])
        for secondary_frame_camera_extrinsic in synthetic_camera_extrinsics:
            camera_transform = secondary_frame_camera_extrinsic @ np.linalg.inv(primary_frame_camera_extrinsic)
            rvec, _ = cv2.Rodrigues(camera_transform[:3, :3])
            # Ignore rotation around the z-axis (in the primary frame of reference)
            interframe_angles[-1].append(np.linalg.norm(rvec[:2]))
    interframe_angles = np.array(interframe_angles)

    # %%

    # Compute the projection errors between synthetic camera frames and their associated canvas meshes to serve as a dissimilarity
    # measure between them when selecting target frames for view synthesis

    # Cast rays from each reference frame's synthetic camera onto the canvas meshes of the reference frame and comparison frame.
    # Project the ray canvas intersection points onto the comparison frame's synthetic camera imaging plane.
    # Calculate the projection errors between the two sets of projected points.
    # This serves as a measure of interframe structural dissimilarities between synthetic camera frame canvasses and is used
    # as a dissimilarity distance and interframe support measure when selecting representative view synthesis target frames.

    interframe_canvas_projection_errors = np.zeros((len(key_frame_indices),) * 2, dtype=np.float32)
    interframe_canvas_projection_ious = np.zeros((len(key_frame_indices),) * 2, dtype=np.float32)
    #frame_synth_projection_score_histograms = []
    #frame_synth_projection_score_data = []
    frame_synth_projection_score_images = []
    for ref_frame_idx in range(len(key_frame_indices)):
        print('Calculating interframe synthetic camera projection errors ref_frame_idx', ref_frame_idx)

        synthetic_camera_intrinsic = synthetic_camera_intrinsics[ref_frame_idx]

        img = frame_images[ref_frame_idx]
        h, w = img.shape[:2]

        grid_step = 15
        camera_intrinsic_stepped = np.block([[synthetic_camera_intrinsic[:2, :2] / grid_step, (synthetic_camera_intrinsic[:2, 2:] + 0.5) / grid_step - 0.5], [0, 0, 1]])

        assert np.all(np.array(synthetic_image_size) % grid_step == 0)
        wj, hj = synthetic_image_size
        ws, hs = np.array(synthetic_image_size) // grid_step
        ref_xyzsg, _, xsg, ysg, _, _ = ray_cast_grid_points(ref_frame_idx, synthetic_camera_extrinsics[ref_frame_idx], camera_intrinsic_stepped, ws, hs)
        #ref_xyzsg, _, xsg, ysg, model_depth_img, _ = ray_cast_grid_points(ref_frame_idx, synthetic_camera_extrinsics[ref_frame_idx], camera_intrinsic_stepped, ws, hs)

        projection_error_images = []
        depth_imgs = []
        for frame_idx in range(len(key_frame_indices)):

            xyzsg, _, _, _, depth_img, _ = ray_cast_grid_points(frame_idx, synthetic_camera_extrinsics[ref_frame_idx], camera_intrinsic_stepped, ws, hs)

            camera_transform = synthetic_camera_extrinsics[frame_idx] @ np.linalg.inv(synthetic_camera_extrinsics[ref_frame_idx])

            ref_projected_points = synthetic_camera_intrinsics[frame_idx] @ (camera_transform[:3, :3] @ ref_xyzsg + camera_transform[:3, 3:])
            ref_projected_points = ref_projected_points[:2, :] / ref_projected_points[2, :]

            projected_points = synthetic_camera_intrinsics[frame_idx] @ (camera_transform[:3, :3] @ xyzsg + camera_transform[:3, 3:])
            projected_points = projected_points[:2, :] / projected_points[2, :]

            projection_errors = np.linalg.norm(np.linalg.inv(synthetic_camera_intrinsics[frame_idx][:2, :2]) @ (projected_points - ref_projected_points), axis=0)

            inlier_mask = ((ref_projected_points[0, :] > -0.5) & (ref_projected_points[0, :] < wj - 0.5)
                           & (ref_projected_points[1, :] > -0.5) & (ref_projected_points[1, :] < hj - 0.5)
                           & (projected_points[0, :] > -0.5) & (projected_points[0, :] < wj - 0.5)
                           & (projected_points[1, :] > -0.5) & (projected_points[1, :] < hj - 0.5))
            projection_errors[~inlier_mask] = np.nan

            if np.any(np.isfinite(projection_errors)):
                interframe_canvas_projection_errors[ref_frame_idx, frame_idx] = np.sqrt(np.nanmean(np.power(np.clip(projection_errors, 0, 0.5), 2)))
            else:
                interframe_canvas_projection_errors[ref_frame_idx, frame_idx] = 1.0

            interframe_canvas_projection_ious[ref_frame_idx, frame_idx] = (np.sum(np.isfinite(projected_points) & np.isfinite(ref_projected_points))
                                                                           / np.sum(np.isfinite(projected_points) | np.isfinite(ref_projected_points)))

            camera_transform = camera_extrinsics[frame_idx] @ np.linalg.inv(synthetic_camera_extrinsics[ref_frame_idx])

            ref_projected_points = camera_intrinsic @ (camera_transform[:3, :3] @ ref_xyzsg + camera_transform[:3, 3:])
            ref_projected_points = ref_projected_points[:2, :] / ref_projected_points[2, :]

            projected_points = camera_intrinsic @ (camera_transform[:3, :3] @ xyzsg + camera_transform[:3, 3:])
            projected_points = projected_points[:2, :] / projected_points[2, :]

            """
            projection_error_image = np.full((hs, ws), fill_value=np.nan, dtype=np.float32)
            projection_error_image[ysg, xsg] = np.linalg.norm(projected_points - ref_projected_points, axis=0)

            inlier_mask = ((ref_projected_points[0, :] > -0.5) & (ref_projected_points[0, :] < w - 0.5)
                           & (ref_projected_points[1, :] > -0.5) & (ref_projected_points[1, :] < h - 0.5)
                           & (projected_points[0, :] > -0.5) & (projected_points[0, :] < w - 0.5)
                           & (projected_points[1, :] > -0.5) & (projected_points[1, :] < h - 0.5))
            projection_error_image[ysg[~inlier_mask], xsg[~inlier_mask]] = np.nan
            """

            primary_mesh_cross_flow = ref_projected_points.T.reshape((hs, ws, 2))
            secondary_mesh_cross_flow = projected_points.T.reshape((hs, ws, 2))

            cross_flow_inlier = ((primary_mesh_cross_flow[:, :, 0] > -0.5) & (primary_mesh_cross_flow[:, :, 0] < w - 0.5)
                                 & (primary_mesh_cross_flow[:, :, 1] > -0.5) & (primary_mesh_cross_flow[:, :, 1] < h - 0.5))
            inlier_scores = nan_gaussian_filter(cross_flow_inlier, ksize=(3, 3))
            #inlier_scores[~cross_flow_inlier] = 0
            inlier_scores[~cross_flow_inlier] = np.nan

            flow_discrepancy_score = cauchy(np.linalg.norm(np.linalg.inv(camera_intrinsic[:2, :2]) @ (secondary_mesh_cross_flow - primary_mesh_cross_flow)[:, :, :, None], axis=(-2, -1)), 0.015)

            flow_gradient_x = np.gradient(primary_mesh_cross_flow, grid_step, edge_order=2, axis=1)
            flow_gradient_y = np.gradient(primary_mesh_cross_flow, grid_step, edge_order=2, axis=0)

            flow_grid_scaling_aspect = np.linalg.norm(flow_gradient_x, axis=-1) / np.linalg.norm(flow_gradient_y, axis=-1)
            flow_grid_scaling_aspect_score = cauchy(np.clip(np.max(np.stack([flow_grid_scaling_aspect, 1 / flow_grid_scaling_aspect]) - 1, axis=0), 0, np.inf), 2.0)

            flow_grid_gradient_cross = np.cross(flow_gradient_x, flow_gradient_y, axis=-1)
            flow_grid_gradient_cross[flow_grid_gradient_cross <= 0] = np.nan
            # Note that the acute/obtuse angle ambiguity between flow_gradient_x and flow_gradient_y is not
            # relevant providing we only consider the magnitude of the offset from np.pi / 2
            assert ~np.any(np.abs(flow_grid_gradient_cross) > (1 + 1e-6) * np.linalg.norm(flow_gradient_x, axis=-1) * np.linalg.norm(flow_gradient_y, axis=-1))
            flow_grid_orthogonality_score = cauchy(np.pi / 2 - np.arcsin(np.clip(flow_grid_gradient_cross / np.linalg.norm(flow_gradient_x, axis=-1) / np.linalg.norm(flow_gradient_y, axis=-1), -1, 1)),
                                                   #np.pi / 2 * cauchy(interframe_angles[ref_frame_idx, frame_idx], np.pi / 4))
                                                   #np.pi / 3)
                                                   np.pi / 4)
            #flow_grid_orthogonality_angle = np.pi / 2 - np.arcsin(np.clip(flow_grid_gradient_cross / np.linalg.norm(flow_gradient_x, axis=-1) / np.linalg.norm(flow_gradient_y, axis=-1), -1, 1))
            #flow_grid_orthogonality_score = 0.5 * (1 - scipy.special.erf((flow_grid_orthogonality_angle - np.pi / 6) / (np.pi / 6 / 1.5)))

            flow_laplacian_x = np.gradient(flow_gradient_x, grid_step, edge_order=2, axis=1)
            flow_laplacian_x_transverse_normed = np.abs(np.sum(np.stack([-flow_laplacian_x[:, :, 1], flow_laplacian_x[:, :, 0]], axis=-1) * flow_gradient_x, axis=-1)) / np.sum(np.power(flow_gradient_x, 2), axis=-1)
            flow_laplacian_y = np.gradient(flow_gradient_y, grid_step, edge_order=2, axis=0)
            flow_laplacian_y_transverse_normed = np.abs(np.sum(np.stack([-flow_laplacian_y[:, :, 0], flow_laplacian_y[:, :, 1]], axis=-1) * flow_gradient_y, axis=-1)) / np.sum(np.power(flow_gradient_y, 2), axis=-1)
            flow_laplacian_score = cauchy(np.linalg.norm(np.stack([flow_laplacian_x_transverse_normed, flow_laplacian_y_transverse_normed]), axis=0), 0.1)

            if False:
                mapping_score = (inlier_scores
                                 * flow_discrepancy_score
                                 * flow_grid_scaling_aspect_score
                                 * flow_grid_orthogonality_score
                                 * flow_laplacian_score
                                 * cauchy(key_frame_motion_blurs[frame_idx], 8.0))
            elif True:
                mapping_score = (inlier_scores
                                 * nan_gaussian_filter(flow_discrepancy_score, ksize=(5, 5), unfiltered_point_value=np.nan)
                                 * nan_gaussian_filter(flow_grid_scaling_aspect_score, ksize=(5, 5), unfiltered_point_value=np.nan)
                                 * nan_gaussian_filter(flow_grid_orthogonality_score, ksize=(5, 5), unfiltered_point_value=np.nan)
                                 * nan_gaussian_filter(flow_laplacian_score, ksize=(5, 5), unfiltered_point_value=np.nan)
                                 * cauchy(key_frame_motion_blurs[frame_idx], 8.0))
            else:
                mapping_score = np.power(6 / (1 / np.maximum(inlier_scores, 1e-8)
                                              + 1 / np.maximum(nan_gaussian_filter(flow_discrepancy_score, ksize=(5, 5), unfiltered_point_value=np.nan), 1e-8)
                                              + 1 / np.maximum(nan_gaussian_filter(flow_grid_scaling_aspect_score, ksize=(5, 5), unfiltered_point_value=np.nan), 1e-8)
                                              + 1 / np.maximum(nan_gaussian_filter(flow_grid_orthogonality_score, ksize=(5, 5), unfiltered_point_value=np.nan), 1e-8)
                                              + 1 / np.maximum(nan_gaussian_filter(flow_laplacian_score, ksize=(5, 5), unfiltered_point_value=np.nan), 1e-8)
                                              + 1 / np.maximum(cauchy(key_frame_motion_blurs[frame_idx], 8.0), 1e-8)), 2)

            projection_error_images.append(mapping_score)
            depth_imgs.append(depth_img)

        projection_error_images = np.array(projection_error_images)

        valid_mask = np.any(np.isfinite(projection_error_images), axis=0)
        frame_synth_projection_score_image = np.max(np.nan_to_num(projection_error_images, nan=0), axis=0)
        frame_synth_projection_score_image[~valid_mask] = np.nan

        frame_synth_projection_score_images.append(frame_synth_projection_score_image)

        frame_synth_projection_frame_idxs = np.argmax(np.nan_to_num(projection_error_images, nan=0), axis=0)
        frame_synth_projection_frame_idxs[~valid_mask] = ref_frame_idx

        projection_frame_v_interfaces = np.vstack(np.where((frame_synth_projection_frame_idxs[:, 1:] != frame_synth_projection_frame_idxs[:, :-1])
                                                           & valid_mask[:, 1:] & valid_mask[:, :-1]))
        projection_frame_h_interfaces = np.vstack(np.where((frame_synth_projection_frame_idxs[1:, :] != frame_synth_projection_frame_idxs[:-1, :])
                                                           & valid_mask[1:, :] & valid_mask[:-1, :]))

        projection_frame_v_interface_depths = []
        projection_frame_h_interface_depths = []
        for depth_img in depth_imgs:
            interp = scipy.interpolate.RegularGridInterpolator((np.arange(depth_img.shape[0]), np.arange(depth_img.shape[1])),
                                                               depth_img,
                                                               method='linear', bounds_error=True)
            projection_frame_v_interface_depths.append(interp((projection_frame_v_interfaces[0, :], projection_frame_v_interfaces[1, :] + 0.5)))
            projection_frame_h_interface_depths.append(interp((projection_frame_h_interfaces[0, :] + 0.5, projection_frame_h_interfaces[1, :])))
        projection_frame_v_interface_depths = np.array(projection_frame_v_interface_depths)
        projection_frame_h_interface_depths = np.array(projection_frame_h_interface_depths)

        v_interface_projection_errors = []
        for (v, u), point_depths in zip(projection_frame_v_interfaces.T, projection_frame_v_interface_depths.T):
            xy = np.linalg.inv(camera_intrinsic_stepped) @ np.array([u, v, 1])[:, None]
            left_frame_idx = frame_synth_projection_frame_idxs[v, u]
            right_frame_idx = frame_synth_projection_frame_idxs[v, u + 1]
            xys = xy * point_depths[[left_frame_idx, right_frame_idx]]

            projection_errors = []
            for frame_idx in [left_frame_idx, right_frame_idx]:
                camera_transform = synthetic_camera_extrinsics[frame_idx] @ np.linalg.inv(synthetic_camera_extrinsics[ref_frame_idx])

                projected_points = synthetic_camera_intrinsics[frame_idx] @ (camera_transform[:3, :3] @ xys + camera_transform[:3, 3:])
                projected_points = projected_points[:2, :] / projected_points[2, :]

                projection_errors.append(np.linalg.norm(np.diff(np.linalg.inv(synthetic_camera_intrinsics[frame_idx][:2, :2]) @ projected_points, axis=1)))

            v_interface_projection_errors.append(projection_errors)
        v_interface_projection_errors = np.max(v_interface_projection_errors, axis=1)

        h_interface_projection_errors = []
        for (v, u), point_depths in zip(projection_frame_h_interfaces.T, projection_frame_h_interface_depths.T):
            xy = np.linalg.inv(camera_intrinsic_stepped) @ np.array([u, v, 1])[:, None]
            up_frame_idx = frame_synth_projection_frame_idxs[v, u]
            down_frame_idx = frame_synth_projection_frame_idxs[v + 1, u]
            xys = xy * point_depths[[up_frame_idx, down_frame_idx]]

            projection_errors = []
            for frame_idx in [up_frame_idx, down_frame_idx]:
                camera_transform = synthetic_camera_extrinsics[frame_idx] @ np.linalg.inv(synthetic_camera_extrinsics[ref_frame_idx])

                projected_points = synthetic_camera_intrinsics[frame_idx] @ (camera_transform[:3, :3] @ xys + camera_transform[:3, 3:])
                projected_points = projected_points[:2, :] / projected_points[2, :]

                projection_errors.append(np.linalg.norm(np.diff(np.linalg.inv(synthetic_camera_intrinsics[frame_idx][:2, :2]) @ projected_points, axis=1)))

            h_interface_projection_errors.append(projection_errors)
        h_interface_projection_errors = np.max(h_interface_projection_errors, axis=1)

        if False:
            frame_synth_projection_score_image[projection_frame_v_interfaces[0, :], projection_frame_v_interfaces[1, :]] *= cauchy(v_interface_projection_errors, 0.02)
            frame_synth_projection_score_image[projection_frame_v_interfaces[0, :], projection_frame_v_interfaces[1, :] + 1] *= cauchy(v_interface_projection_errors, 0.02)
            frame_synth_projection_score_image[projection_frame_h_interfaces[0, :], projection_frame_h_interfaces[1, :]] *= cauchy(h_interface_projection_errors, 0.02)
            frame_synth_projection_score_image[projection_frame_h_interfaces[0, :] + 1, projection_frame_h_interfaces[1, :]] *= cauchy(h_interface_projection_errors, 0.02)

        """
        v_interface_projection_costs = (1 - cauchy(v_interface_projection_errors, 0.02)) * (frame_synth_projection_score_image[projection_frame_v_interfaces[0, :], projection_frame_v_interfaces[1, :]] *
                                                                                            frame_synth_projection_score_image[projection_frame_v_interfaces[0, :], projection_frame_v_interfaces[1, :] + 1])
        h_interface_projection_costs = (1 - cauchy(h_interface_projection_errors, 0.02)) * (frame_synth_projection_score_image[projection_frame_h_interfaces[0, :], projection_frame_h_interfaces[1, :]] *
                                                                                            frame_synth_projection_score_image[projection_frame_h_interfaces[0, :] + 1, projection_frame_h_interfaces[1, :]])
        """

        """
        ref_xyzs_grid = ref_xyzsg.T.reshape((hs, ws, 3))
        ref_xyzs_grid_surface_areas = np.linalg.norm(np.cross(np.gradient(ref_xyzs_grid, edge_order=2, axis=0),
                                                              np.gradient(ref_xyzs_grid, edge_order=2, axis=1)), axis=-1)
        """

        synthetic_camera_extrinsic, camera_intrinsic_stepped, depth_kernels, color_img, depth_img = integrated_weighted_depth_kernels[ref_frame_idx]

        """
        # TODO: Consider weighting frame_synth_projection_score_image by Laplacian magnitude in model integrated depth image
        # correlating with large high to low dips in frame_synth_projection_score_image
        dx = cv2.Scharr(model_depth_img, ddepth=cv2.CV_32F, dx=1, dy=0, borderType=cv2.BORDER_REPLICATE)
        dy = cv2.Scharr(model_depth_img, ddepth=cv2.CV_32F, dx=0, dy=1, borderType=cv2.BORDER_REPLICATE)
        depth_gradient_img = cv2.magnitude(dx, dy)
        depth_laplacian_img = np.abs(cv2.Laplacian(model_depth_img, ddepth=cv2.CV_32F, ksize=3, borderType=cv2.BORDER_REPLICATE))
        """

        """
        mask = cv2.resize(np.isfinite(depth_img).astype(np.float32), dsize=(ws, hs), fx=0, fy=0, interpolation=cv2.INTER_LINEAR) >= 0.5
        frame_synth_projection_score_image[~mask] = np.nan
        """

        """
        samples = frame_synth_projection_score_image[np.isfinite(frame_synth_projection_score_image)]
        hist, bin_edges = np.histogram(samples, bins=10, range=(0, 1), density=False)
        frame_synth_projection_score_histograms.append(hist)
        """

        """
        frame_synth_projection_score_data.append((np.nansum(frame_synth_projection_score_image * ref_xyzs_grid_surface_areas),
                                                  np.nansum(ref_xyzs_grid_surface_areas)))
        """

        if ipython_env:
            model_mapping_scores_cmap = get_frame_idxs_cmap(frame_synth_projection_frame_idxs, N=projection_error_images.shape[0])

            plt.figure('Interframe synthetic camera projection errors', figsize=(16, 10))
            setup_new_fig_page()
            plt.suptitle(f'ref_frame_idx: {ref_frame_idx}')
            ax = plt.subplot(2, 3, 1)
            xys_extent = (-0.5, ws - 0.5, hs - 0.5, -0.5)
            # Apply np.require() as a workaround for ValueError: arrays must be of dtype byte, short, float32 or float64
            # https://github.com/matplotlib/matplotlib/issues/28448
            plt.imshow(np.require(color_img, dtype=np.float32) / 255, extent=xys_extent)
            plt.title('integrated colour image')
            ax = plt.subplot(2, 3, 2, sharex=ax, sharey=ax)
            plt.imshow(depth_img, vmin=camera_pull_back_z, vmax=camera_pull_back_z+30, extent=xys_extent)
            plt.title('integrated depth')
            ax = plt.subplot(2, 3, 3, sharex=ax, sharey=ax)
            plt.imshow(frame_synth_projection_score_image, cmap='jet', vmin=0, vmax=1)
            plt.title('frame_synth_projection_score_image')
            ax = plt.subplot(2, 3, 4, sharex=ax, sharey=ax)
            plt.imshow(frame_synth_projection_frame_idxs, cmap=model_mapping_scores_cmap, vmin=0, vmax=model_mapping_scores_cmap.N-1,
                       interpolation_stage='rgba')
            plt.title('frame_synth_projection_frame_idxs')
            ax = plt.subplot(2, 3, 5, sharex=ax, sharey=ax)
            plt.scatter(projection_frame_v_interfaces[1, :] + 0.5, projection_frame_v_interfaces[0, :],
                        s=1e3*v_interface_projection_errors)
            plt.scatter(projection_frame_h_interfaces[1, :], projection_frame_h_interfaces[0, :] + 0.5,
                        s=1e3*h_interface_projection_errors)
            ax.set_aspect('equal')
            plt.title('interface_projection_errors')
            """
            ax = plt.subplot(2, 3, 6, sharex=ax, sharey=ax)
            plt.imshow(depth_laplacian_img, cmap='jet', extent=xys_extent)
            plt.title('depth_laplacian_img')
            """
            """
            ax = plt.subplot(2, 3, 6, sharex=ax, sharey=ax)
            plt.imshow(depth_gradient_img, cmap='jet', extent=xys_extent)
            plt.title('depth_gradient_img')
            """
            """
            ax = plt.subplot(2, 3, 6, sharex=ax, sharey=ax)
            plt.scatter(projection_frame_v_interfaces[1, :] + 0.5, projection_frame_v_interfaces[0, :],
                        s=100*v_interface_projection_costs)
            plt.scatter(projection_frame_h_interfaces[1, :], projection_frame_h_interfaces[0, :] + 0.5,
                        s=100*h_interface_projection_costs)
            ax.set_aspect('equal')
            plt.title('interface_projection_costs')
            """
            """
            plt.subplot(2, 3, 6)
            plt.bar(bin_edges[:-1], hist / np.sum(hist), width=np.diff(bin_edges), align='edge')
            plt.ylim((0, 1))
            plt.title('frame_synth_projection_score_image histogram')
            """
            """
            ax = plt.subplot(2, 3, 6, sharex=ax, sharey=ax)
            plt.imshow(ref_xyzs_grid_surface_areas, cmap='jet')
            plt.title('ref_xyzs_grid_surface_areas')
            """
            plt.tight_layout()
            stash_fig_page()

    # Weighting for the projection errors based on the IOU of projected canvas regions
    interframe_canvas_projection_error_weights = np.power(interframe_canvas_projection_ious, 2)

    # interframe_canvas_projection_error_scale acts as an indirect/pseudo measure of the complexity of the canvas surface based on
    # an estimate of the mean rate of change of projection errors vs projection error weights (squared IOU of projected canvas regions)
    masked_weighting = interframe_canvas_projection_error_weights * (1 - np.identity(len(np.diag(interframe_canvas_projection_error_weights))))
    interframe_canvas_projection_error_scale = np.sum(interframe_canvas_projection_errors * masked_weighting) / np.sum(masked_weighting)
    print('interframe_canvas_projection_error_scale', interframe_canvas_projection_error_scale)

    """
    frame_synth_projection_score_data = np.array(frame_synth_projection_score_data)
    """

    """
    frame_synth_projection_scores = []
    for hist in frame_synth_projection_score_histograms:
        hist = hist / np.sum(hist)
        # Divide by np.log(len(samples)) to calculate the entropy relative to that of a uniform distribution
        frame_synth_projection_scores.append(1 + np.sum(np.log(np.maximum(hist, 1e-6)) * hist) / np.log(len(samples)))
    frame_synth_projection_scores = np.array(frame_synth_projection_scores)

    num_samples_median = np.median([sum(hist) for hist in frame_synth_projection_score_histograms]).astype(int)
    frame_synth_projection_score_bounds = []
    for samples in [(scipy.special.erf(np.linspace(-3, 3, num_samples_median)) + 1) / 2,
                    (scipy.special.erf(np.linspace(0, 3, num_samples_median)) + 1) / 2]:
        hist, bin_edges = np.histogram(samples, bins=10, range=(0, 1), density=False)
        hist = hist / np.sum(hist)
        # Divide by np.log(len(samples)) to calculate the entropy relative to that of a uniform distribution
        frame_synth_projection_score_bounds.append(1 + np.sum(np.log(np.maximum(hist, 1e-6)) * hist) / np.log(len(samples)))
    print('frame_synth_projection_score_bounds', frame_synth_projection_score_bounds)
    """

    """
    frame_synth_projection_scores = frame_synth_projection_score_data[:, 0] / np.median(frame_synth_projection_score_data[:, 1])

    frame_synth_projection_score_bounds = [0.3, 0.7]

    frame_synth_projection_weights = (scipy.special.erf((frame_synth_projection_scores - np.mean(frame_synth_projection_score_bounds))
                                                        / np.diff(frame_synth_projection_score_bounds) * 3) + 1) / 2
    """

    # %%

    # Calculate interframe synthesis mapping scores - the relative scores between frames predicting the quality of the view synthesis output

    if True:
        interframe_synth_projection_relative_scores = np.zeros((len(key_frame_indices),) * 2, dtype=np.float32)
        for ref_frame_idx in range(len(key_frame_indices)):
            print('Calculating interframe synthetic camera projection relative scores ref_frame_idx', ref_frame_idx)

            synthetic_camera_intrinsic = synthetic_camera_intrinsics[ref_frame_idx]

            grid_step = 15
            camera_intrinsic_stepped = np.block([[synthetic_camera_intrinsic[:2, :2] / grid_step, (synthetic_camera_intrinsic[:2, 2:] + 0.5) / grid_step - 0.5], [0, 0, 1]])

            assert np.all(np.array(synthetic_image_size) % grid_step == 0)
            wj, hj = synthetic_image_size
            ws, hs = np.array(synthetic_image_size) // grid_step
            ref_xyzsg, _, _, _, _, _ = ray_cast_grid_points(ref_frame_idx, synthetic_camera_extrinsics[ref_frame_idx], camera_intrinsic_stepped, ws, hs)

            model_depth_img, model_depth_confidence = model_depth_images[ref_frame_idx]
            assert np.all(np.isfinite(model_depth_confidence))
            ref_depth_confidence = cv2.resize(model_depth_confidence, dsize=(ws, hs), fx=0, fy=0, interpolation=cv2.INTER_AREA)

            for frame_idx in range(len(key_frame_indices)):

                camera_transform = synthetic_camera_extrinsics[frame_idx] @ np.linalg.inv(synthetic_camera_extrinsics[ref_frame_idx])

                synthetic_camera_intrinsic = synthetic_camera_intrinsics[frame_idx]
                camera_intrinsic_stepped = np.block([[synthetic_camera_intrinsic[:2, :2] / grid_step, (synthetic_camera_intrinsic[:2, 2:] + 0.5) / grid_step - 0.5], [0, 0, 1]])

                ref_projected_points = camera_intrinsic_stepped @ (camera_transform[:3, :3] @ ref_xyzsg + camera_transform[:3, 3:])
                ref_projected_points = ref_projected_points[:2, :] / ref_projected_points[2, :]

                primary_mesh_cross_flow = ref_projected_points.T.reshape((hs, ws, 2)).astype(np.float32)

                projection_score_image_warp = cv2.remap(frame_synth_projection_score_images[frame_idx], primary_mesh_cross_flow, None, cv2.INTER_LINEAR,
                                                        borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)

                projection_score_image_diff = projection_score_image_warp - frame_synth_projection_score_images[ref_frame_idx]
                if np.any(np.isfinite(projection_score_image_diff)):
                    # Apply greater weighting to e.g. ref 1.0 -> warp 0.5 than ref 0.5 -> warp 0.0
                    reductions_mask = projection_score_image_diff < 0
                    reductions = (projection_score_image_diff * frame_synth_projection_score_images[ref_frame_idx])[reductions_mask]
                    # Apply greater weighting to e.g. ref 0.5 -> warp 1.0 than ref 0.0 -> warp 0.5
                    increases_mask = projection_score_image_diff >= 0
                    increases = (projection_score_image_diff * projection_score_image_warp)[increases_mask]
                    relative_scores = np.hstack([reductions, increases])
                    score_weights = np.hstack([ref_depth_confidence[reductions_mask], ref_depth_confidence[increases_mask]])
                    if np.sum(score_weights) > 0:
                        mean_relative_scores = np.sum(relative_scores * score_weights) / np.sum(score_weights)
                        std_relative_scores = np.sum(np.power(relative_scores - mean_relative_scores, 2) * score_weights) / np.sum(score_weights)
                        interframe_synth_projection_relative_scores[ref_frame_idx, frame_idx] = mean_relative_scores / max(std_relative_scores, 1e-2)

                """
                plt.figure('Interframe synthetic projection relative scores', figsize=(16, 10))
                setup_new_fig_page()
                plt.suptitle(f'ref_frame_idx, frame_idx: {ref_frame_idx}, {frame_idx}')
                ax = plt.subplot(2, 2, 1)
                plt.imshow(frame_synth_projection_score_images[ref_frame_idx], cmap='jet', vmin=0, vmax=1)
                ax = plt.subplot(2, 2, 2, sharex=ax, sharey=ax)
                plt.imshow(frame_synth_projection_score_images[frame_idx], cmap='jet', vmin=0, vmax=1)
                ax = plt.subplot(2, 2, 3, sharex=ax, sharey=ax)
                plt.imshow(projection_score_image_warp, cmap='jet', vmin=0, vmax=1)
                ax = plt.subplot(2, 2, 4, sharex=ax, sharey=ax)
                plt.imshow(projection_score_image_diff)
                plt.tight_layout()
                stash_fig_page()
                """
    else:
        # Compare frame scores by sampling projected triangulated points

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

        frame_synth_projection_score_samples = []
        for ref_frame_idx in range(len(key_frame_indices)):
            synthetic_camera_extrinsic = synthetic_camera_extrinsics[ref_frame_idx]
            synthetic_camera_intrinsic = synthetic_camera_intrinsics[ref_frame_idx]

            grid_step = 15
            camera_intrinsic_stepped = np.block([[synthetic_camera_intrinsic[:2, :2] / grid_step, (synthetic_camera_intrinsic[:2, 2:] + 0.5) / grid_step - 0.5], [0, 0, 1]])

            triangulated_points = synthetic_camera_extrinsic[:3, :3] @ model_triangulated_points[:3, :] + synthetic_camera_extrinsic[:3, 3:]
            triangulated_normals = synthetic_camera_extrinsic[:3, :3] @ model_triangulated_normals
            camera_rays = triangulated_points / np.clip(np.linalg.norm(triangulated_points, axis=0), 1e-6, np.inf)
            ray_normal_angles = np.arccos(np.clip(np.sum(-triangulated_normals * camera_rays, axis=0), -1, 1))

            triangulated_points[:, ray_normal_angles > np.pi / 2] = np.nan

            ref_projected_points = camera_intrinsic_stepped @ triangulated_points
            ref_projected_points = ref_projected_points[:2, :] / ref_projected_points[2, :]

            frame_synth_projection_score_image = frame_synth_projection_score_images[ref_frame_idx]
            interp = scipy.interpolate.RegularGridInterpolator((np.arange(frame_synth_projection_score_image.shape[0]), np.arange(frame_synth_projection_score_image.shape[1])),
                                                               frame_synth_projection_score_image,
                                                               method='linear', bounds_error=False, fill_value=np.nan)
            frame_synth_projection_score_samples.append(interp((ref_projected_points[1, :], ref_projected_points[0, :])))

        interframe_synth_projection_relative_scores = np.zeros((len(key_frame_indices),) * 2, dtype=np.float32)
        for ref_frame_idx in range(len(key_frame_indices)):
            print('Calculating interframe synthetic camera projection relative scores ref_frame_idx', ref_frame_idx)
            for frame_idx in range(len(key_frame_indices)):
                #projection_score_diff = triangulated_idxs_weights * (frame_synth_projection_score_samples[frame_idx] - frame_synth_projection_score_samples[ref_frame_idx])
                projection_score_diff = frame_synth_projection_score_samples[frame_idx] - frame_synth_projection_score_samples[ref_frame_idx]
                if np.any(np.isfinite(projection_score_diff)):
                    # Apply greater weighting to e.g. ref 1.0 -> warp 0.5 than ref 0.5 -> warp 0.0
                    reductions = np.vstack([projection_score_diff * frame_synth_projection_score_samples[ref_frame_idx],
                                            triangulated_idxs_weights])[:, projection_score_diff < 0]
                    # Apply greater weighting to e.g. ref 0.5 -> warp 1.0 than ref 0.0 -> warp 0.5
                    increases = np.vstack([projection_score_diff * frame_synth_projection_score_samples[frame_idx],
                                           triangulated_idxs_weights])[:, projection_score_diff >= 0]
                    relative_scores = np.hstack([reductions, increases])
                    if relative_scores.shape[1] > 0:
                        #interframe_synth_projection_relative_scores[ref_frame_idx, frame_idx] = np.mean(relative_scores) / max(np.std(relative_scores), 1e-2)
                        #interframe_synth_projection_relative_scores[ref_frame_idx, frame_idx] = np.mean(relative_scores)
                        #relative_scores /= np.sum(triangulated_idxs_weights[np.isfinite(projection_score_diff)])
                        #interframe_synth_projection_relative_scores[ref_frame_idx, frame_idx] = np.sum(relative_scores) / max(np.std(relative_scores), 1e-2)
                        relative_scores_mean = np.sum(relative_scores[0, :] * relative_scores[1, :]) / np.sum(relative_scores[1, :])
                        relative_scores_var = np.sum(np.power(relative_scores[0, :] - relative_scores_mean, 2) * relative_scores[1, :]) / np.sum(relative_scores[1, :])
                        interframe_synth_projection_relative_scores[ref_frame_idx, frame_idx] = relative_scores_mean / max(np.sqrt(relative_scores_var), 1e-2)

    # %%

    '''
    mesh_frame_dissimilarity_threshold = 0.3
    mesh_frame_dissimilarity_boundary = 2 * mesh_frame_dissimilarity_threshold

    interframe_dissimilarities = 1 - cauchy(0.5 * (interframe_canvas_projection_errors + interframe_canvas_projection_errors.T),
                                            3 * interframe_canvas_projection_error_scale)
    interframe_dissimilarity_weights = 0.5 * (interframe_canvas_projection_error_weights + interframe_canvas_projection_error_weights.T)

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

        print('outlier component P(X = mesh_frame_dissimilarity_threshold)',
              gm.weights_[component_idxs[1]] * scipy.stats.norm.pdf(mesh_frame_dissimilarity_threshold,
                                                                    loc=gm.means_[component_idxs[1], 0],
                                                                    scale=np.sqrt(gm.covariances_[component_idxs[1], 0])))
        print('outlier component P(X < mesh_frame_dissimilarity_threshold)',
              gm.weights_[component_idxs[1]] * scipy.stats.norm.cdf(mesh_frame_dissimilarity_threshold,
                                                                    loc=gm.means_[component_idxs[1], 0],
                                                                    scale=np.sqrt(gm.covariances_[component_idxs[1], 0])))
        print('outlier component P(X < mesh_frame_dissimilarity_threshold | outlier)',
              scipy.stats.norm.cdf(mesh_frame_dissimilarity_threshold,
                                   loc=gm.means_[component_idxs[1], 0],
                                   scale=np.sqrt(gm.covariances_[component_idxs[1], 0])))
        print('inlier component P(X = mesh_frame_dissimilarity_boundary)',
              gm.weights_[component_idxs[0]] * scipy.stats.norm.pdf(mesh_frame_dissimilarity_boundary,
                                                                    loc=gm.means_[component_idxs[0], 0],
                                                                    scale=np.sqrt(gm.covariances_[component_idxs[0], 0])))
        print('inlier component P(X > mesh_frame_dissimilarity_boundary)',
              gm.weights_[component_idxs[0]] * (1 - scipy.stats.norm.cdf(mesh_frame_dissimilarity_boundary,
                                                                         loc=gm.means_[component_idxs[0], 0],
                                                                         scale=np.sqrt(gm.covariances_[component_idxs[0], 0]))))
        print('inlier component P(X > mesh_frame_dissimilarity_boundary | inlier)',
              1 - scipy.stats.norm.cdf(mesh_frame_dissimilarity_boundary,
                                       loc=gm.means_[component_idxs[0], 0],
                                       scale=np.sqrt(gm.covariances_[component_idxs[0], 0])))

        # Clustering principally based on embedding location and dissimilarity distance, but
        # also influenced by density / coupling
        if False:
            #distance_threshold = gm_component_intersection
            distance_threshold = 1.5 * mesh_frame_dissimilarity_threshold
            #distance_threshold = mesh_frame_dissimilarity_boundary
            clustering = sklearn.cluster.AgglomerativeClustering(n_clusters=None, linkage='complete',
                                                                 distance_threshold=distance_threshold)
            clustering.fit(embedding)
            embedding_cluster_count = clustering.n_clusters_
        elif True:
            #bandwidth = sklearn.cluster.estimate_bandwidth(embedding, quantile=0.3, n_samples=500)
            bandwidth = 0.75 * mesh_frame_dissimilarity_threshold
            clustering = sklearn.cluster.MeanShift(bandwidth=bandwidth, bin_seeding=True)
            clustering.fit(embedding)
            embedding_cluster_count = len(set(clustering.labels_))
        else:
            preference = -10 * np.power(mesh_frame_dissimilarity_threshold, 2)
            clustering = sklearn.cluster.AffinityPropagation(preference=preference, random_state=0)
            clustering.fit(embedding)
            embedding_cluster_count = len(set(clustering.labels_))

        embedding_cluster_labels = np.full((len(key_frame_indices),), fill_value=-1, dtype=np.int32)
        embedding_cluster_labels[embedding_frame_idxs] = clustering.labels_

        print('embedding_cluster_count', embedding_cluster_count)

        """
        colour_sequence = itertools.cycle(matplotlib.color_sequences['tab10'])
        marker_sequence = itertools.cycle([marker for marker in matplotlib.lines.Line2D.filled_markers if marker not in ['.']])
        if n_components == 2:
            plt.figure('Interframe dissimilarity embedding', figsize=(16, 10))
            setup_new_fig_page()
            plt.suptitle(f'n_components: {n_components}')
            ax = plt.subplot(1, 1, 1)
            plt.plot(*embedding.T, alpha=0.5)
            for cluster_idx, colour, marker in zip(range(embedding_cluster_count), colour_sequence, marker_sequence):
                plt.scatter(*embedding[clustering.labels_ == cluster_idx].T, s=200, color=colour, marker=marker, alpha=0.5)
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
            ax3.plot(*embedding_3d.T, alpha=0.5)
            for cluster_idx, colour, marker in zip(range(embedding_cluster_count), colour_sequence, marker_sequence):
                ax3.scatter(*embedding_3d[clustering.labels_ == cluster_idx].T, s=200, color=colour, marker=marker, alpha=0.5)
            for frame_idx, xyz in zip(embedding_frame_idxs, embedding_3d):
                ax3.text(*xyz, f'{frame_idx}')
            ax3.set_aspect('equal', adjustable='datalim')
            ax3.set_xlabel('X')
            ax3.set_ylabel('Y')
            ax3.set_zlabel('Z')
            plt.tight_layout()
            stash_fig_page()
        """

        colour_sequence = itertools.cycle(matplotlib.color_sequences['tab10'])
        marker_sequence = itertools.cycle([marker for marker in matplotlib.lines.Line2D.filled_markers if marker not in ['.']])
        if n_components == 2:
            plt.figure('Interframe dissimilarity embedding', figsize=(16, 10))
            setup_new_fig_page()
            plt.suptitle(f'n_components: {n_components}')
            ax = plt.subplot(1, 1, 1)
            plt.plot(*embedding.T, alpha=0.5)
            marker_sizes = np.maximum(np.nanmean(frame_synth_projection_score_images, axis=(-2, -1))[embedding_frame_idxs], 0) * 180 + 20
            for cluster_idx, colour, marker in zip(range(embedding_cluster_count), colour_sequence, marker_sequence):
                cluster_mask = embedding_cluster_labels == cluster_idx
                plt.scatter(*embedding[cluster_mask, :].T,
                            s=marker_sizes[cluster_mask], color=colour, marker=marker, alpha=0.5)
            for frame_idx, xy in zip(embedding_frame_idxs, embedding):
                plt.text(*xy, f'{frame_idx}')
            ax.set_aspect('equal', adjustable='datalim')
            plt.legend()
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
            ax3.plot(*embedding_3d.T, alpha=0.5)
            marker_sizes = np.maximum(np.nanmean(frame_synth_projection_score_images, axis=(-2, -1))[embedding_frame_idxs], 0) * 180 + 20
            for cluster_idx, colour, marker in zip(range(embedding_cluster_count), colour_sequence, marker_sequence):
                cluster_mask = embedding_cluster_labels == cluster_idx
                ax3.scatter(*embedding_3d[cluster_mask, :].T,
                            s=marker_sizes[cluster_mask], color=colour, marker=marker, alpha=0.5)
            for frame_idx, xyz in zip(embedding_frame_idxs, embedding_3d):
                ax3.text(*xyz, f'{frame_idx}')
            ax3.set_aspect('equal', adjustable='datalim')
            ax3.set_xlabel('X')
            ax3.set_ylabel('Y')
            ax3.set_zlabel('Z')
            plt.legend()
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
        plt.axvline(mesh_frame_dissimilarity_threshold, color='black', linestyle='--')
        plt.axvline(mesh_frame_dissimilarity_boundary, color='red', linestyle='--')
        plt.axvline(gm_component_intersection, color='blue', linestyle='--')
        plt.plot(mesh_frame_dissimilarity_threshold,
                 gm.weights_[component_idxs[1]] * scipy.stats.norm.pdf(mesh_frame_dissimilarity_threshold,
                                                                       loc=gm.means_[component_idxs[1], 0],
                                                                       scale=np.sqrt(gm.covariances_[component_idxs[1], 0])),
                 'ko')
        plt.plot(mesh_frame_dissimilarity_boundary,
                 gm.weights_[component_idxs[0]] * scipy.stats.norm.pdf(mesh_frame_dissimilarity_boundary,
                                                                       loc=gm.means_[component_idxs[0], 0],
                                                                       scale=np.sqrt(gm.covariances_[component_idxs[0], 0])),
                 'ro')
        plt.plot(gm_component_intersection,
                 gm.weights_[component_idxs[0]] * scipy.stats.norm.pdf(gm_component_intersection,
                                                                       loc=gm.means_[component_idxs[0], 0],
                                                                       scale=np.sqrt(gm.covariances_[component_idxs[0], 0])),
                 'bo')
        plt.title('embedding_cost_values')
        plt.tight_layout()
        stash_fig_page()
    '''

    # %%

    # Optimise a 1D array representing frame synthesis projection scores: model_frame_synth_projection_scores
    # from the 2D interframe synthesis projection relative scores: interframe_synth_projection_relative_scores

    frame_synth_projection_score_image_means = np.nanmean(frame_synth_projection_score_images, axis=(-2, -1))

    # Interframe support is the product of low RMS of projection errors between frame canvasses (interframe_canvas_projection_errors)
    # and low interframe angle (interframe_angles)
    interframe_support = cauchy(interframe_canvas_projection_errors, 3 * max(interframe_canvas_projection_error_scale, 0.02)) * cauchy(interframe_angles, np.pi / 3)
    #interframe_support = 0.5 * (1 - scipy.special.erf((interframe_canvas_projection_errors - 0.5 * interframe_canvas_projection_error_scale)
    #                                                  / (0.5 * interframe_canvas_projection_error_scale / 1.5)))
    #interframe_support = cauchy(interframe_canvas_projection_errors, 0.03) * interframe_canvas_projection_error_weights
    #interframe_support = cauchy(embedding_costs, 0.25)
    model_interframe_support = torch.tensor(interframe_support, dtype=torch.float32)
    model_interframe_synth_projection_relative_scores = torch.tensor(interframe_synth_projection_relative_scores, dtype=torch.float32)
    model_interframe_synth_projection_relative_score_scaling = torch.tensor(1, dtype=torch.float32, requires_grad=True)
    model_frame_synth_projection_scores = torch.tensor(frame_synth_projection_score_image_means, dtype=torch.float32, requires_grad=True)

    def loss_fn():
        loss_components = {}

        # The conventional approach would be to calculate 2D interframe predicted relative scores, given the 1D model frame scores:
        #   predicted_Δscore(f1, f2) = model_frame_synth_projection_scores - model_frame_synth_projection_scores[:, None]
        # and then compute the errors between predicted projection scores and model frame scores:
        #   prediction_error(f1, f2) = predicted_Δscore(f1, f2) - model_interframe_synth_projection_relative_score_scaling * model_interframe_synth_projection_relative_scores
        # model_interframe_synth_projection_relative_scores is unbounded, so a sigmoid function may be applied to map it to the range (-1, 1).
        # Likewise another sigmoid function may be applied to model_frame_synth_projection_scores and model_frame_synth_projection_scores[:, None] to maintain
        # their ranges to (0, 1) during optimisation.
        # However, only two sigmoid functions need to be applied if prediction_error(f1, f2) is rewritten as:
        #   prediction_error(f1, f2) = model_frame_synth_projection_scores - (model_frame_synth_projection_scores[:, None] + model_interframe_synth_projection_relative_score_scaling * model_interframe_synth_projection_relative_scores)

        # Calculate predicted_score(f2 | f1) = the 2D predicted projection scores for all frames, given the 1D model frame scores
        conditional_frame_synth_projection_score_predictions = model_frame_synth_projection_scores[:, None] + model_interframe_synth_projection_relative_score_scaling * model_interframe_synth_projection_relative_scores
        conditional_frame_synth_projection_score_predictions_sigmoid = torch.nn.functional.sigmoid(4 * (conditional_frame_synth_projection_score_predictions - 0.5))
        # Compute the errors between predicted projection scores and model frame scores
        # prediction_error(f1, f2) = predicted_score(f2 | f1) - model_score(f2)
        model_frame_synth_projection_scores_sigmoid = torch.nn.functional.sigmoid(4 * (model_frame_synth_projection_scores - 0.5))
        model_frame_synth_projection_score_errors = conditional_frame_synth_projection_score_predictions_sigmoid - model_frame_synth_projection_scores_sigmoid

        # Weight prediction_error(f1, f2) by the degree of interframe support
        loss_components['errors'] = model_interframe_support * torch.pow(model_frame_synth_projection_score_errors, 2)

        loss_components['mean'] = 1e-2 * torch.pow(torch.mean(model_frame_synth_projection_scores) - np.mean(frame_synth_projection_score_image_means), 2)
        #exp_factor = 100
        #weights_apex = (torch.logsumexp(exp_factor * model_frame_synth_projection_scores, dim=0) - np.log(model_frame_synth_projection_scores.shape[0])) / exp_factor
        # The ceiling loss has a minimum at weights_apex = 1.0 where d(ceiling loss)/d(weights_apex) = 0
        #loss_components['ceiling'] = 1e-3 * (-34 * weights_apex + torch.pow(weights_apex, 2) + torch.pow(weights_apex, 32))
        loss_components['floor'] = 2e-3 / model_frame_synth_projection_scores_sigmoid
        loss_components['ceiling'] = 1e-3 / (1 - model_frame_synth_projection_scores_sigmoid)
        loss_components['scaling'] = 2e-2 * -torch.log(model_interframe_synth_projection_relative_score_scaling)

        return sum(torch.mean(loss_component) for loss_component in loss_components.values()), loss_components

    if False:
        lr = 0.005
        num_steps = 3000
        convergence_criterion = {'atol': 1e-5, 'window_size': 200, 'min_num_steps': 300}
        optimiser = torch.optim.Adam([model_frame_synth_projection_scores, model_interframe_synth_projection_relative_score_scaling], lr=lr)
        lr_lambda = lambda epoch: (np.sin(min((epoch + 1) / convergence_criterion['min_num_steps'], 0.5) * np.pi)
                                   * np.power(0.1, max(epoch - 0.5 * convergence_criterion['min_num_steps'], 0) / num_steps))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda=lr_lambda)
        losses = []
        loss_components = {}
        for optim_step in range(num_steps):
            optimiser.zero_grad()
            loss, loss_components = loss_fn()
            loss.backward()
            optimiser.step()
            scheduler.step()
            losses.append(loss.numpy(force=True))
            loss_window_std = np.std(losses[-convergence_criterion['window_size']:])
            if optim_step % 100 == 0:
                print('optim_step', optim_step, 'loss', losses[-1], 'loss_window_std', loss_window_std, 'learning rate', scheduler.get_last_lr()[0])
            if optim_step >= convergence_criterion['min_num_steps'] and loss_window_std < convergence_criterion['atol']:
                break
    else:
        lr = 0.005
        num_steps = 3000
        convergence_criterion = {'atol': 1e-5, 'window_size': 200, 'min_num_steps': 300}
        optimiser = torch.optim.Adam([model_frame_synth_projection_scores, model_interframe_synth_projection_relative_score_scaling], lr=lr)
        losses = []
        loss_components = {}
        for optim_step in range(num_steps):
            optimiser.zero_grad()
            loss, loss_components = loss_fn()
            loss.backward()
            optimiser.step()
            losses.append(loss.numpy(force=True))
            loss_window_std = np.std(losses[-convergence_criterion['window_size']:])
            if optim_step % 100 == 0:
                print('optim_step', optim_step, 'loss', losses[-1], 'loss_window_std', loss_window_std)
            if optim_step >= convergence_criterion['min_num_steps'] and loss_window_std < convergence_criterion['atol']:
                break

    print('len(losses)', len(losses))
    print('initial, first, final loss', losses[0], losses[convergence_criterion['min_num_steps']], losses[-1])
    print('highest, lowest loss', np.max(losses[convergence_criterion['min_num_steps']:]), np.min(losses[convergence_criterion['min_num_steps']:]))

    with torch.no_grad():
        frame_synth_projection_scores = torch.nn.functional.sigmoid(4 * (model_frame_synth_projection_scores - 0.5)).numpy(force=True)

    if ipython_env:
        plt.figure('Interframe canvas projection errors', figsize=(16, 10))
        plt.clf()
        ax = plt.subplot(2, 3, 1)
        plt.imshow(interframe_canvas_projection_errors)
        plt.title('interframe_canvas_projection_errors')
        ax = plt.subplot(2, 3, 2, sharex=ax, sharey=ax)
        plt.imshow(interframe_angles)
        plt.title('interframe_angles')
        ax = plt.subplot(2, 3, 3, sharex=ax, sharey=ax)
        plt.imshow(interframe_canvas_projection_error_weights)
        plt.title('interframe_canvas_projection_error_weights')
        ax = plt.subplot(2, 3, 4, sharex=ax, sharey=ax)
        plt.imshow(interframe_support)
        plt.title('interframe_support')
        """
        ax = plt.subplot(2, 3, 3)
        plt.plot(frame_synth_projection_scores)
        plt.title('frame_synth_projection_scores')
        plt.subplot(2, 3, 4, sharex=ax)
        plt.plot(frame_synth_projection_scores)
        plt.ylim((-0.05, 1.05))
        plt.title('frame_synth_projection_scores')
        """
        ax = plt.subplot(2, 3, 5, sharex=ax, sharey=ax)
        vmaxabs = np.max(np.abs(interframe_synth_projection_relative_scores))
        plt.imshow(interframe_synth_projection_relative_scores, cmap='seismic', vmin=-vmaxabs, vmax=vmaxabs)
        plt.title('interframe_synth_projection_relative_scores')
        plt.subplot(2, 3, 6)
        plt.plot(frame_synth_projection_scores, label='frame synth projection scores')
        plt.plot(frame_synth_projection_score_image_means, ':', label='frame synth projection score image means')
        plt.plot(np.sum(interframe_synth_projection_relative_scores * interframe_support, axis=0) / np.sum(interframe_support, axis=0), '-.',
                 label='interframe support weighted mean of relative scores')
        plt.legend()
        plt.title('frame_synth_projection_scores')
        plt.tight_layout()

    # %%

    # Select target frames by optimising a regularised activation interframe support loss function

    model_interframe_support = torch.tensor(interframe_support, dtype=torch.float32)
    model_frame_synth_projection_scores = torch.tensor(frame_synth_projection_scores, dtype=torch.float32)
    model_target_frames = torch.tensor(np.zeros_like(frame_synth_projection_scores), dtype=torch.float32, requires_grad=True)
    #model_target_frames = torch.tensor(np.random.uniform(low=-0.1, high=0.1, size=frame_synth_projection_scores.shape), dtype=torch.float32, requires_grad=True)

    def loss_fn(temperature):
        target_frame_activations = torch.nn.functional.sigmoid(model_target_frames)
        loss_components = {}

        activated_interframe_support = target_frame_activations[:, None] * model_interframe_support

        #threshold = 0.9
        #target_frame_exclusions = 1 / (1 + torch.pow(activated_interframe_support / (threshold / 3), 2))
        #target_frame_exclusions = torch.exp(-0.5 * torch.pow(activated_interframe_support / (threshold / 3), 2))
        #loss_components['exclusion'] = 1 / torch.mean(1 / target_frame_exclusions, dim=0)
        #loss_components['exclusion'] = torch.exp(-0.5 * torch.sum(torch.pow(activated_interframe_support / (threshold / 3), 2), dim=0))
        #exp_factor = 100 * (1 - temperature) + 10 * temperature
        exp_factor = 100
        activated_frame_support_apex = (torch.logsumexp(exp_factor * activated_interframe_support, dim=0) - np.log(model_target_frames.shape[0])) / exp_factor
        #loss_components['exclusion'] = torch.exp(-0.5 * torch.pow(activated_frame_support_apex / (threshold / 3), 2))
        loss_components['exclusion'] = torch.exp(-3.0 * activated_frame_support_apex) * model_frame_synth_projection_scores

        # Activation loss penalises activation of target frames with low model_frame_synth_projection_scores
        loss_components['activations'] = 0.5 * (1 - temperature) * model_target_frames.shape[0] * target_frame_activations * torch.exp(-1.5 * model_frame_synth_projection_scores)

        if False:
            sigma = 0.1
            x = torch.arange(-3.5 * sigma, 1 + 3.5 * sigma + 1e-6, 0.01)[:, None]
            p_x = torch.sum(torch.exp(-0.5 * torch.pow((target_frame_activations - x) / sigma, 2)), dim=1)
            p_x = p_x / torch.clamp(torch.sum(p_x), min=1e-4)
            # Divide by np.log(x.shape[0]) to calculate the entropy relative to that of a uniform distribution
            loss_components['activation_entropy'] = 0.1 * (1 - temperature) * -torch.sum(torch.log(torch.clamp(p_x, min=1e-4)) * p_x) / np.log(x.shape[0])

        if False:
            loss_components['information'] = 0.1 * (1 - temperature) * torch.log(1 + 100 * torch.mean(target_frame_activations))
        elif False:
            interframe_support_distn = torch.nn.functional.softmax((activated_interframe_support - 0.5) * 9, dim=0)
            # Divide by np.log(interframe_support_distn.shape[0]) to calculate the entropy relative to that of a uniform distribution
            loss_components['support_entropy'] = 1.0 * (1 - temperature) * torch.pow(torch.sum(torch.log(torch.clamp(interframe_support_distn, min=1e-6)) * interframe_support_distn, dim=0) / np.log(interframe_support_distn.shape[0]), 2)
        elif False:
            loss_components['support_redundancy'] = 2.0 * (1 - temperature) * torch.pow(torch.mean(activated_interframe_support, dim=0), 2) / torch.clamp(torch.var(activated_interframe_support, dim=0), min=1e-4)
        else:
            #loss_components['support_excess'] = 0.5 * (1 - temperature) * torch.pow(torch.clamp(torch.sum(activated_interframe_support, dim=0) - activated_frame_support_apex, min=0), 2)
            loss_components['support_excess'] = 0.1 * (1 - temperature) * torch.pow(torch.sum(activated_interframe_support, dim=0) - activated_frame_support_apex, 3)
            #loss_components['support_excess'] = 0.5 * (1 - temperature) * torch.pow(torch.sum(activated_interframe_support, dim=0) - activated_frame_support_apex, 3) * model_frame_synth_projection_scores

        return sum(torch.mean(loss_component) for loss_component in loss_components.values()), loss_components

    if True:
        lr = 0.005
        num_steps = 20000
        convergence_criterion = {'atol': 1e-5, 'window_size': 500, 'min_num_steps': 5000}
        optimiser = torch.optim.Adam([model_target_frames], lr=lr)
        losses = []
        loss_components = {}
        for optim_step in range(num_steps):
            optimiser.zero_grad()
            temperature = (1 + np.cos(np.pi * min(optim_step / convergence_criterion['min_num_steps'], 1))) / 2
            loss, loss_components = loss_fn(temperature)
            loss.backward()
            optimiser.step()
            losses.append(loss.numpy(force=True))
            loss_window_std = np.std(losses[-convergence_criterion['window_size']:])
            if optim_step % 100 == 0:
                print('optim_step', optim_step, 'loss', losses[-1], 'loss_window_std', loss_window_std, 'temperature', np.round(temperature, 3))
            if optim_step >= convergence_criterion['min_num_steps'] and loss_window_std < convergence_criterion['atol']:
                break
    else:
        lr = 0.005
        num_steps = 20000
        convergence_criterion = {'atol': 1e-3, 'window_size': 500, 'min_num_steps': 5000}
        optimiser = torch.optim.Adam([model_target_frames], lr=lr)
        losses = []
        loss_components = {}
        target_frame_activations_history = []
        for optim_step in range(num_steps):
            optimiser.zero_grad()
            temperature = (1 + np.cos(np.pi * min(optim_step / convergence_criterion['min_num_steps'], 1))) / 2
            loss, loss_components = loss_fn(temperature)
            loss.backward()
            optimiser.step()
            losses.append(loss.numpy(force=True))
            loss_window_std = np.std(losses[-convergence_criterion['window_size']:])
            target_frame_activations = scipy.special.expit(model_target_frames.numpy(force=True))
            target_frame_activations_history.append(target_frame_activations)
            target_frame_activations_window_std = np.sqrt(np.mean(np.var(target_frame_activations_history[-convergence_criterion['window_size']:], axis=0)))
            if optim_step % 100 == 0:
                print('optim_step', optim_step, 'loss', losses[-1], 'loss_window_std', loss_window_std,
                      'target_frame_activations_window_std', target_frame_activations_window_std, 'temperature', np.round(temperature, 3))
            if optim_step >= convergence_criterion['min_num_steps'] and target_frame_activations_window_std < convergence_criterion['atol']:
                break

    print('len(losses)', len(losses))
    print('initial, first, final loss', losses[0], losses[convergence_criterion['min_num_steps']], losses[-1])
    print('highest, lowest loss', np.max(losses[convergence_criterion['min_num_steps']:]), np.min(losses[convergence_criterion['min_num_steps']:]))

    target_frame_activations = scipy.special.expit(model_target_frames.numpy(force=True))

    target_frame_idxs = np.where(target_frame_activations >= min(0.1, np.max(target_frame_activations)))[0]
    print('target_frame_idxs', target_frame_idxs)

    target_frame_support_cluster_labels = target_frame_idxs[np.argmax(interframe_support[target_frame_idxs, :], axis=0)]

    if ipython_env:
        plt.figure('Target frame selection', figsize=(16, 10))
        plt.clf()
        ax = plt.subplot(2, 2, 1)
        plt.plot(target_frame_activations)
        plt.title('target_frame_activations')
        plt.subplot(2, 2, 2, sharex=ax)
        for target_frame_idx in target_frame_idxs:
            plt.plot(interframe_support[target_frame_idx, :], label=target_frame_idx)
        plt.ylim((-0.05, 1.05))
        plt.legend()
        plt.title('interframe_support[target_frame_idxs]')
        plt.subplot(2, 2, 3, sharex=ax)
        plt.plot(frame_synth_projection_scores)
        plt.plot(target_frame_idxs, frame_synth_projection_scores[target_frame_idxs], 'o')
        plt.ylim((-0.05, 1.05))
        plt.title('frame_synth_projection_scores')
        plt.subplot(2, 2, 4, sharex=ax)
        plt.plot(loss_components['exclusion'].numpy(force=True))
        plt.ylim((-0.05, 1.05))
        plt.title('frame exclusion loss')
        plt.tight_layout()

    # %%

    # Visualise the selected target frames within a range of embedding spaces

    interframe_dissimilarities = 1 - cauchy(0.5 * (interframe_canvas_projection_errors + interframe_canvas_projection_errors.T),
                                            4 * max(interframe_canvas_projection_error_scale, 0.02))
    interframe_dissimilarity_weights = 0.5 * (interframe_canvas_projection_error_weights + interframe_canvas_projection_error_weights.T)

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
                plt.plot(*embedding.T, alpha=0.5)
                marker_sizes = np.maximum(frame_synth_projection_scores[embedding_frame_idxs], 0) * 180 + 20
                for target_frame_idx, colour, marker in zip(target_frame_idxs, colour_sequence, marker_sequence):
                    cluster_mask = target_frame_support_cluster_labels[embedding_frame_idxs] == target_frame_idx
                    plt.scatter(*embedding[cluster_mask, :].T,
                                s=marker_sizes[cluster_mask], color=colour, marker=marker, alpha=0.5, label=target_frame_idx)
                    plt.scatter(*embedding[embedding_frame_idxs == target_frame_idx, :].T, s=4000,
                                edgecolor=colour, facecolor='none', marker=marker, alpha=0.5)
                for frame_idx, xy in zip(embedding_frame_idxs, embedding):
                    plt.text(*xy, f'{frame_idx}')
                ax.set_aspect('equal', adjustable='datalim')
                plt.legend()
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
                ax3.plot(*embedding_3d.T, alpha=0.5)
                marker_sizes = np.maximum(frame_synth_projection_scores[embedding_frame_idxs], 0) * 180 + 20
                for target_frame_idx, colour, marker in zip(target_frame_idxs, colour_sequence, marker_sequence):
                    cluster_mask = target_frame_support_cluster_labels[embedding_frame_idxs] == target_frame_idx
                    ax3.scatter(*embedding_3d[cluster_mask, :].T,
                                s=marker_sizes[cluster_mask], color=colour, marker=marker, alpha=0.5, label=target_frame_idx)
                    ax3.scatter(*embedding_3d[embedding_frame_idxs == target_frame_idx, :].T, s=4000,
                                edgecolor=colour, facecolor='none', marker=marker, alpha=0.5)
                for frame_idx, xyz in zip(embedding_frame_idxs, embedding_3d):
                    ax3.text(*xyz, f'{frame_idx}')
                ax3.set_aspect('equal', adjustable='datalim')
                ax3.set_xlabel('X')
                ax3.set_ylabel('Y')
                ax3.set_zlabel('Z')
                plt.legend()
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

    '''
    mesh_frame_dissimilarity_threshold = 0.3
    mesh_frame_dissimilarity_boundary = 2 * mesh_frame_dissimilarity_threshold

    interframe_dissimilarities = 1 - cauchy(0.5 * (interframe_canvas_projection_errors + interframe_canvas_projection_errors.T),
                                            3 * interframe_canvas_projection_error_scale)
    interframe_dissimilarity_weights = 0.5 * (interframe_canvas_projection_error_weights + interframe_canvas_projection_error_weights.T)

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

        print('outlier component P(X = mesh_frame_dissimilarity_threshold)',
              gm.weights_[component_idxs[1]] * scipy.stats.norm.pdf(mesh_frame_dissimilarity_threshold,
                                                                    loc=gm.means_[component_idxs[1], 0],
                                                                    scale=np.sqrt(gm.covariances_[component_idxs[1], 0])))
        print('outlier component P(X < mesh_frame_dissimilarity_threshold)',
              gm.weights_[component_idxs[1]] * scipy.stats.norm.cdf(mesh_frame_dissimilarity_threshold,
                                                                    loc=gm.means_[component_idxs[1], 0],
                                                                    scale=np.sqrt(gm.covariances_[component_idxs[1], 0])))
        print('outlier component P(X < mesh_frame_dissimilarity_threshold | outlier)',
              scipy.stats.norm.cdf(mesh_frame_dissimilarity_threshold,
                                   loc=gm.means_[component_idxs[1], 0],
                                   scale=np.sqrt(gm.covariances_[component_idxs[1], 0])))
        print('inlier component P(X = mesh_frame_dissimilarity_boundary)',
              gm.weights_[component_idxs[0]] * scipy.stats.norm.pdf(mesh_frame_dissimilarity_boundary,
                                                                    loc=gm.means_[component_idxs[0], 0],
                                                                    scale=np.sqrt(gm.covariances_[component_idxs[0], 0])))
        print('inlier component P(X > mesh_frame_dissimilarity_boundary)',
              gm.weights_[component_idxs[0]] * (1 - scipy.stats.norm.cdf(mesh_frame_dissimilarity_boundary,
                                                                         loc=gm.means_[component_idxs[0], 0],
                                                                         scale=np.sqrt(gm.covariances_[component_idxs[0], 0]))))
        print('inlier component P(X > mesh_frame_dissimilarity_boundary | inlier)',
              1 - scipy.stats.norm.cdf(mesh_frame_dissimilarity_boundary,
                                       loc=gm.means_[component_idxs[0], 0],
                                       scale=np.sqrt(gm.covariances_[component_idxs[0], 0])))

        # Clustering principally based on embedding location and dissimilarity distance, but
        # also influenced by density / coupling
        if False:
            #distance_threshold = gm_component_intersection
            distance_threshold = 1.5 * mesh_frame_dissimilarity_threshold
            #distance_threshold = mesh_frame_dissimilarity_boundary
            clustering = sklearn.cluster.AgglomerativeClustering(n_clusters=None, linkage='complete',
                                                                 distance_threshold=distance_threshold)
            clustering.fit(embedding)
            embedding_cluster_count = clustering.n_clusters_
        elif True:
            #bandwidth = sklearn.cluster.estimate_bandwidth(embedding, quantile=0.3, n_samples=500)
            bandwidth = 0.75 * mesh_frame_dissimilarity_threshold
            clustering = sklearn.cluster.MeanShift(bandwidth=bandwidth, bin_seeding=True)
            clustering.fit(embedding)
            embedding_cluster_count = len(set(clustering.labels_))
        else:
            preference = -10 * np.power(mesh_frame_dissimilarity_threshold, 2)
            clustering = sklearn.cluster.AffinityPropagation(preference=preference, random_state=0)
            clustering.fit(embedding)
            embedding_cluster_count = len(set(clustering.labels_))

        embedding_cluster_labels = np.full((len(key_frame_indices),), fill_value=-1, dtype=np.int32)
        embedding_cluster_labels[embedding_frame_idxs] = clustering.labels_

        print('embedding_cluster_count', embedding_cluster_count)

        """
        colour_sequence = itertools.cycle(matplotlib.color_sequences['tab10'])
        marker_sequence = itertools.cycle([marker for marker in matplotlib.lines.Line2D.filled_markers if marker not in ['.']])
        if n_components == 2:
            plt.figure('Interframe dissimilarity embedding', figsize=(16, 10))
            setup_new_fig_page()
            plt.suptitle(f'n_components: {n_components}')
            ax = plt.subplot(1, 1, 1)
            plt.plot(*embedding.T, alpha=0.5)
            for cluster_idx, colour, marker in zip(range(embedding_cluster_count), colour_sequence, marker_sequence):
                plt.scatter(*embedding[clustering.labels_ == cluster_idx].T, s=200, color=colour, marker=marker, alpha=0.5)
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
            ax3.plot(*embedding_3d.T, alpha=0.5)
            for cluster_idx, colour, marker in zip(range(embedding_cluster_count), colour_sequence, marker_sequence):
                ax3.scatter(*embedding_3d[clustering.labels_ == cluster_idx].T, s=200, color=colour, marker=marker, alpha=0.5)
            for frame_idx, xyz in zip(embedding_frame_idxs, embedding_3d):
                ax3.text(*xyz, f'{frame_idx}')
            ax3.set_aspect('equal', adjustable='datalim')
            ax3.set_xlabel('X')
            ax3.set_ylabel('Y')
            ax3.set_zlabel('Z')
            plt.tight_layout()
            stash_fig_page()
        """

        target_frame_idxs = []
        for cluster_idx in range(embedding_cluster_count):
            cluster_frame_idxs = np.where(embedding_cluster_labels == cluster_idx)[0]
            target_frame_idxs.append(cluster_frame_idxs[np.argmax(frame_synth_projection_scores[cluster_frame_idxs])])

        colour_sequence = itertools.cycle(matplotlib.color_sequences['tab10'])
        marker_sequence = itertools.cycle([marker for marker in matplotlib.lines.Line2D.filled_markers if marker not in ['.']])
        if n_components == 2:
            plt.figure('Interframe dissimilarity embedding', figsize=(16, 10))
            setup_new_fig_page()
            plt.suptitle(f'n_components: {n_components}')
            ax = plt.subplot(1, 1, 1)
            plt.plot(*embedding.T, alpha=0.5)
            marker_sizes = np.maximum(frame_synth_projection_scores[embedding_frame_idxs], 0) * 180 + 20
            for target_frame_idx, colour, marker in zip(target_frame_idxs, colour_sequence, marker_sequence):
                cluster_mask = clustering.labels_ == clustering.labels_[target_frame_idx]
                plt.scatter(*embedding[cluster_mask, :].T,
                            s=marker_sizes[cluster_mask], color=colour, marker=marker, alpha=0.5, label=target_frame_idx)
                plt.scatter(*embedding[embedding_frame_idxs == target_frame_idx, :].T, s=4000,
                            edgecolor=colour, facecolor='none', marker=marker, alpha=0.5)
            for frame_idx, xy in zip(embedding_frame_idxs, embedding):
                plt.text(*xy, f'{frame_idx}')
            ax.set_aspect('equal', adjustable='datalim')
            plt.legend()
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
            ax3.plot(*embedding_3d.T, alpha=0.5)
            marker_sizes = np.maximum(frame_synth_projection_scores[embedding_frame_idxs], 0) * 180 + 20
            for target_frame_idx, colour, marker in zip(target_frame_idxs, colour_sequence, marker_sequence):
                cluster_mask = clustering.labels_ == clustering.labels_[target_frame_idx]
                ax3.scatter(*embedding_3d[cluster_mask, :].T,
                            s=marker_sizes[cluster_mask], color=colour, marker=marker, alpha=0.5, label=target_frame_idx)
                ax3.scatter(*embedding_3d[embedding_frame_idxs == target_frame_idx, :].T, s=4000,
                            edgecolor=colour, facecolor='none', marker=marker, alpha=0.5)
            for frame_idx, xyz in zip(embedding_frame_idxs, embedding_3d):
                ax3.text(*xyz, f'{frame_idx}')
            ax3.set_aspect('equal', adjustable='datalim')
            ax3.set_xlabel('X')
            ax3.set_ylabel('Y')
            ax3.set_zlabel('Z')
            plt.legend()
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
        plt.axvline(mesh_frame_dissimilarity_threshold, color='black', linestyle='--')
        plt.axvline(mesh_frame_dissimilarity_boundary, color='red', linestyle='--')
        plt.axvline(gm_component_intersection, color='blue', linestyle='--')
        plt.plot(mesh_frame_dissimilarity_threshold,
                 gm.weights_[component_idxs[1]] * scipy.stats.norm.pdf(mesh_frame_dissimilarity_threshold,
                                                                       loc=gm.means_[component_idxs[1], 0],
                                                                       scale=np.sqrt(gm.covariances_[component_idxs[1], 0])),
                 'ko')
        plt.plot(mesh_frame_dissimilarity_boundary,
                 gm.weights_[component_idxs[0]] * scipy.stats.norm.pdf(mesh_frame_dissimilarity_boundary,
                                                                       loc=gm.means_[component_idxs[0], 0],
                                                                       scale=np.sqrt(gm.covariances_[component_idxs[0], 0])),
                 'ro')
        plt.plot(gm_component_intersection,
                 gm.weights_[component_idxs[0]] * scipy.stats.norm.pdf(gm_component_intersection,
                                                                       loc=gm.means_[component_idxs[0], 0],
                                                                       scale=np.sqrt(gm.covariances_[component_idxs[0], 0])),
                 'bo')
        plt.title('embedding_cost_values')
        plt.tight_layout()
        stash_fig_page()
    '''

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

        colour_sequence = matplotlib.color_sequences['tab10']
        colour_sequence = colour_sequence * int(np.ceil(len(target_frame_idxs) / len(colour_sequence)))
        for frame_idx, (prev_camera_extrinsic, camera_extrinsic) in enumerate(zip([None] + camera_extrinsics[:-1], camera_extrinsics)):
            # The extrinsic matrix transforms from world coordinates to camera coordinates
            camera_lines = o3d.geometry.LineSet.create_camera_visualization(view_width_px=image_size[0], view_height_px=image_size[1],
                                                                            intrinsic=geometric_intrinsic(camera_intrinsic),
                                                                            extrinsic=camera_extrinsic)
            if frame_idx in embedding_frame_idxs:
                weights = 1 / np.maximum(interframe_dissimilarities[frame_idx, target_frame_idxs], 1e-8)
                colour = np.clip(np.sum(weights[:, None] * np.array(colour_sequence[:len(weights)]), axis=0) / np.sum(weights), 0, 1)
            else:
                colour = [0, 0, 0]
            camera_lines.paint_uniform_color(colour)
            if prev_camera_extrinsic is not None:
                camera_lines.points = o3d.utility.Vector3dVector(np.vstack([camera_lines.points,
                                                                            np.linalg.inv(prev_camera_extrinsic)[:3, 3],
                                                                            np.linalg.inv(camera_extrinsic)[:3, 3]]))
                camera_lines.lines = o3d.utility.Vector2iVector(np.vstack([camera_lines.lines,
                                                                           [len(camera_lines.points) - 2, len(camera_lines.points) - 1]]))
                camera_lines.colors = o3d.utility.Vector3dVector(np.vstack([camera_lines.colors,
                                                                            [1, 0, 0.5]]))
            vis.add_geometry(camera_lines, reset_bounding_box=False)

        view_status = vis.get_view_status()
        view_status_time = time.monotonic()
        visualisation_idle_timeout = 60
        while True:
            close_vis = False
            for target_frame_idx in target_frame_idxs:
                mesh = o3d.geometry.TriangleMesh(integrated_weighted_canvas_meshes[target_frame_idx])
                mesh.vertex_normals = o3d.utility.Vector3dVector()
                geometries = [mesh]

                for frame_idx, colour in zip(target_frame_idxs, colour_sequence[:len(target_frame_idxs)]):
                    sphere_radius = 0.6 if frame_idx == target_frame_idx else 0.3
                    sphere_mesh = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
                    sphere_mesh.translate(np.linalg.inv(camera_extrinsics[frame_idx])[:3, 3], relative=False)
                    sphere_mesh.paint_uniform_color(colour)
                    geometries.append(sphere_mesh)

                geometries = [geometry.crop(o3d.geometry.AxisAlignedBoundingBox([-100, -100, -100], [100, 100, 100]))
                              if isinstance(geometry, (o3d.geometry.PointCloud, o3d.geometry.TriangleMesh)) else geometry
                              for geometry in geometries]

                for geometry in geometries:
                    vis.add_geometry(geometry, reset_bounding_box=False)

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
                    if close_vis or time.monotonic() > start_time + 1.0:
                        break

                for geometry in geometries:
                    vis.remove_geometry(geometry, reset_bounding_box=False)

                if close_vis:
                    break

            if close_vis:
                break

        vis.destroy_window()

    # %%

    # TODO: only map the set of coherent / low cost secondary frames for each primary frame

    plt.close('Synthetic frame scores')
    plt.close('Synthetic view')

    primary_frame_synthesis_elements = {}
    for primary_frame_idx in target_frame_idxs:

        print('synthesising primary_frame_idx', primary_frame_idx)

        synthetic_camera_extrinsic = synthetic_camera_extrinsics[primary_frame_idx]
        synthetic_camera_intrinsic = synthetic_camera_intrinsics[primary_frame_idx]

        img = frame_images[primary_frame_idx]
        h, w = img.shape[:2]

        grid_step = 5
        camera_intrinsic_stepped = np.block([[synthetic_camera_intrinsic[:2, :2] / grid_step, (synthetic_camera_intrinsic[:2, 2:] + 0.5) / grid_step - 0.5], [0, 0, 1]])

        assert np.all(np.array(synthetic_image_size) % grid_step == 0)
        wj, hj = synthetic_image_size
        ws, hs = np.array(synthetic_image_size) // grid_step
        primary_mesh_xyzsg, xy1sg, _, _, _, _ = ray_cast_grid_points(primary_frame_idx, synthetic_camera_extrinsic, camera_intrinsic_stepped, ws, hs)

        projected_points = synthetic_camera_intrinsic @ xy1sg
        projected_points = projected_points[:2, :] / projected_points[2, :]
        xys_extent = (np.amin(projected_points[0, :]) - grid_step / 2, np.amax(projected_points[0, :]) + grid_step / 2,
                      np.amax(projected_points[1, :]) + grid_step / 2, np.amin(projected_points[1, :]) - grid_step / 2)
        assert np.allclose(xys_extent, (-0.5, wj - 0.5, hj - 0.5, -0.5))

        mapping_scores = np.full((len(key_frame_indices), hs, ws), fill_value=np.nan, dtype=np.float32)
        for secondary_frame_idx in range(len(key_frame_indices)):
            secondary_mesh_xyzsg, _, _, _, _, _ = ray_cast_grid_points(secondary_frame_idx, synthetic_camera_extrinsic, camera_intrinsic_stepped, ws, hs)

            secondary_camera_extrinsic = camera_extrinsics[secondary_frame_idx]
            camera_transform = secondary_camera_extrinsic @ np.linalg.inv(synthetic_camera_extrinsic)

            primary_mesh_projected_points = camera_intrinsic @ (camera_transform[:3, :3] @ primary_mesh_xyzsg + camera_transform[:3, 3:])
            primary_mesh_projected_points = primary_mesh_projected_points[:2, :] / primary_mesh_projected_points[2, :]

            secondary_mesh_projected_points = camera_intrinsic @ (camera_transform[:3, :3] @ secondary_mesh_xyzsg + camera_transform[:3, 3:])
            secondary_mesh_projected_points = secondary_mesh_projected_points[:2, :] / secondary_mesh_projected_points[2, :]

            primary_mesh_cross_flow = primary_mesh_projected_points.T.reshape((hs, ws, 2))
            secondary_mesh_cross_flow = secondary_mesh_projected_points.T.reshape((hs, ws, 2))

            cross_flow_inlier = ((primary_mesh_cross_flow[:, :, 0] > -0.5) & (primary_mesh_cross_flow[:, :, 0] < w - 0.5)
                                 & (primary_mesh_cross_flow[:, :, 1] > -0.5) & (primary_mesh_cross_flow[:, :, 1] < h - 0.5))
            inlier_scores = nan_gaussian_filter(cross_flow_inlier)
            inlier_scores[~cross_flow_inlier] = 0

            flow_discrepancy_score = cauchy(np.linalg.norm(np.linalg.inv(camera_intrinsic[:2, :2]) @ (secondary_mesh_cross_flow - primary_mesh_cross_flow)[:, :, :, None], axis=(-2, -1)), 0.015)

            flow_gradient_x = np.gradient(primary_mesh_cross_flow, grid_step, edge_order=2, axis=1)
            flow_gradient_y = np.gradient(primary_mesh_cross_flow, grid_step, edge_order=2, axis=0)

            flow_grid_scaling_aspect = np.linalg.norm(flow_gradient_x, axis=-1) / np.linalg.norm(flow_gradient_y, axis=-1)
            flow_grid_scaling_aspect_score = cauchy(np.clip(np.max(np.stack([flow_grid_scaling_aspect, 1 / flow_grid_scaling_aspect]) - 1, axis=0), 0, np.inf), 2.0)

            flow_grid_gradient_cross = np.cross(flow_gradient_x, flow_gradient_y, axis=-1)
            flow_grid_gradient_cross[flow_grid_gradient_cross <= 0] = np.nan
            # Note that the acute/obtuse angle ambiguity between flow_gradient_x and flow_gradient_y is not
            # relevant providing we only consider the magnitude of the offset from np.pi / 2
            assert ~np.any(np.abs(flow_grid_gradient_cross) > (1 + 1e-6) * np.linalg.norm(flow_gradient_x, axis=-1) * np.linalg.norm(flow_gradient_y, axis=-1))
            flow_grid_orthogonality_score = cauchy(np.pi / 2 - np.arcsin(np.clip(flow_grid_gradient_cross / np.linalg.norm(flow_gradient_x, axis=-1) / np.linalg.norm(flow_gradient_y, axis=-1), -1, 1)),
                                                   #np.pi / 2 * cauchy(interframe_angles[primary_frame_idx, secondary_frame_idx], np.pi / 4))
                                                   #np.pi / 3)
                                                   np.pi / 4)
            #flow_grid_orthogonality_angle = np.pi / 2 - np.arcsin(np.clip(flow_grid_gradient_cross / np.linalg.norm(flow_gradient_x, axis=-1) / np.linalg.norm(flow_gradient_y, axis=-1), -1, 1))
            #flow_grid_orthogonality_score = 0.5 * (1 - scipy.special.erf((flow_grid_orthogonality_angle - np.pi / 6) / (np.pi / 6 / 1.5)))

            flow_laplacian_x = np.gradient(flow_gradient_x, grid_step, edge_order=2, axis=1)
            flow_laplacian_x_transverse_normed = np.abs(np.sum(np.stack([-flow_laplacian_x[:, :, 1], flow_laplacian_x[:, :, 0]], axis=-1) * flow_gradient_x, axis=-1)) / np.sum(np.power(flow_gradient_x, 2), axis=-1)
            flow_laplacian_y = np.gradient(flow_gradient_y, grid_step, edge_order=2, axis=0)
            flow_laplacian_y_transverse_normed = np.abs(np.sum(np.stack([-flow_laplacian_y[:, :, 0], flow_laplacian_y[:, :, 1]], axis=-1) * flow_gradient_y, axis=-1)) / np.sum(np.power(flow_gradient_y, 2), axis=-1)
            flow_laplacian_score = cauchy(np.linalg.norm(np.stack([flow_laplacian_x_transverse_normed, flow_laplacian_y_transverse_normed]), axis=0), 0.1)

            if True:
                mapping_score = (inlier_scores
                                 * nan_gaussian_filter(flow_discrepancy_score)
                                 * nan_gaussian_filter(flow_grid_scaling_aspect_score)
                                 * nan_gaussian_filter(flow_grid_orthogonality_score)
                                 * nan_gaussian_filter(flow_laplacian_score)
                                 * cauchy(key_frame_motion_blurs[secondary_frame_idx], 8.0))
            else:
                mapping_score = np.power(6 / (1 / np.maximum(inlier_scores, 1e-8)
                                              + 1 / np.maximum(nan_gaussian_filter(flow_discrepancy_score), 1e-8)
                                              + 1 / np.maximum(nan_gaussian_filter(flow_grid_scaling_aspect_score), 1e-8)
                                              + 1 / np.maximum(nan_gaussian_filter(flow_grid_orthogonality_score), 1e-8)
                                              + 1 / np.maximum(nan_gaussian_filter(flow_laplacian_score), 1e-8)
                                              + 1 / np.maximum(cauchy(key_frame_motion_blurs[secondary_frame_idx], 8.0), 1e-8)), 2)

            mapping_score[~cross_flow_inlier] = np.nan

            mapping_scores[secondary_frame_idx, :, :] = mapping_score

            if ipython_env:
                sec_img = frame_images[secondary_frame_idx]
                _, _, _, color_img, _ = integrated_weighted_depth_kernels[primary_frame_idx]

                plt.figure('Synthetic frame scores', figsize=(24, 12))
                setup_new_fig_page()
                plt.suptitle(f'primary, secondary frame idxs: {primary_frame_idx}, {secondary_frame_idx}')
                plt.subplot(3, 3, 1)
                plt.imshow(img)
                plt.subplot(3, 3, 2)
                plt.imshow(sec_img)
                inlier_mask = ((primary_mesh_projected_points[0, :] > -0.5) & (primary_mesh_projected_points[0, :] < sec_img.shape[1] - 0.5)
                               & (primary_mesh_projected_points[1, :] > -0.5) & (primary_mesh_projected_points[1, :] < sec_img.shape[0] - 0.5))
                plt.scatter(*primary_mesh_projected_points[:, inlier_mask], s=1, c='b', alpha=0.9)
                ax = plt.subplot(3, 3, 4)
                # Apply np.require() as a workaround for ValueError: arrays must be of dtype byte, short, float32 or float64
                # https://github.com/matplotlib/matplotlib/issues/28448
                plt.imshow(np.require(color_img, dtype=np.float32) / 255, extent=xys_extent)
                plt.title('integrated colour image')
                plt.subplot(3, 3, 5, sharex=ax, sharey=ax)
                plt.imshow(mapping_score, vmin=0, vmax=1, extent=xys_extent)
                plt.title('mapping_score')
                plt.subplot(3, 3, 6, sharex=ax, sharey=ax)
                plt.imshow(flow_discrepancy_score, vmin=0, vmax=1, extent=xys_extent)
                plt.title('flow_discrepancy_score')
                plt.subplot(3, 3, 7, sharex=ax, sharey=ax)
                plt.imshow(flow_grid_scaling_aspect_score, vmin=0, vmax=1, extent=xys_extent)
                plt.title('flow_grid_scaling_aspect_score')
                plt.subplot(3, 3, 8, sharex=ax, sharey=ax)
                plt.imshow(flow_grid_orthogonality_score, vmin=0, vmax=1, extent=xys_extent)
                plt.title('flow_grid_orthogonality_score')
                plt.subplot(3, 3, 9, sharex=ax, sharey=ax)
                plt.imshow(flow_laplacian_score, vmin=0, vmax=1, extent=xys_extent)
                plt.title('flow_laplacian_score')
                plt.tight_layout()
                stash_fig_page()


        # Generate the synthetic view using the frame mapping scores
        masked_mapping_scores = np.array(mapping_scores)
        masked_mapping_scores[primary_frame_idx, ~np.isfinite(masked_mapping_scores[primary_frame_idx, :, :])] = 0
        secondary_frame_idxs = np.nanargmax(masked_mapping_scores, axis=0)

        synthetic_frame_idxs = cv2.resize(secondary_frame_idxs, dsize=(wj, hj), fx=0, fy=0, interpolation=cv2.INTER_NEAREST)

        xyzfg, _, xfg, yfg, _, _ = ray_cast_grid_points(primary_frame_idx, synthetic_camera_extrinsic, synthetic_camera_intrinsic, wj, hj)

        synthetic_frame_img = np.full((hj, wj, 3), fill_value=np.nan, dtype=np.float32)

        for secondary_frame_idx in np.unique(synthetic_frame_idxs):
            sec_img = frame_images[secondary_frame_idx]

            secondary_camera_extrinsic = camera_extrinsics[secondary_frame_idx]
            camera_transform = secondary_camera_extrinsic @ np.linalg.inv(synthetic_camera_extrinsic)

            secondary_projected_points = camera_intrinsic @ (camera_transform[:3, :3] @ xyzfg + camera_transform[:3, 3:])
            secondary_projected_points = secondary_projected_points[:2, :] / secondary_projected_points[2, :]

            cross_flow = np.full((hj, wj, 2), fill_value=np.nan, dtype=np.float32)
            cross_flow[yfg, xfg] = secondary_projected_points.T

            if False:
                sec_img_warp = cv2.remap(cv2.copyMakeBorder(sec_img.astype(np.float32), top=1, bottom=1, left=1, right=1, borderType=cv2.BORDER_REPLICATE),
                                         cross_flow + 1, None, cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan,)*sec_img.shape[-1])
            else:
                sec_img_warp = cv2.remap(np.array(sec_img, dtype=np.float32), cross_flow, None, cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan,)*sec_img.shape[-1])

            render_mask = synthetic_frame_idxs == secondary_frame_idx
            synthetic_frame_img[render_mask] = sec_img_warp[render_mask]

        max_mapping_scores = np.nanmax(masked_mapping_scores, axis=0)
        max_mapping_scores[np.all(~np.isfinite(mapping_scores), axis=0)] = np.nan
        up_max_mapping_scores = cv2.resize(max_mapping_scores, dsize=(wj, hj), fx=0, fy=0, interpolation=cv2.INTER_LINEAR)
        assert np.nanmin(up_max_mapping_scores) >= 0 and np.nanmax(up_max_mapping_scores) <= 1
        filtered_up_max_mapping_scores = nan_gaussian_filter(up_max_mapping_scores, ksize=(15, 15), unfiltered_point_value=np.nan)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ksize=(5, 5))
        kernel = kernel | kernel.T
        pad_width = 8
        padded_patch_img = cv2.copyMakeBorder(~np.isfinite(up_max_mapping_scores).astype(np.uint8),
                                              top=pad_width, bottom=pad_width, left=pad_width, right=pad_width,
                                              borderType=cv2.BORDER_CONSTANT, value=0)
        patch_mask = cv2.morphologyEx(padded_patch_img, op=cv2.MORPH_TOPHAT, kernel=kernel,
                                      iterations=2, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        patch_mask = patch_mask[pad_width:-pad_width, pad_width:-pad_width].astype(bool)
        filter_mask = np.isfinite(up_max_mapping_scores) | patch_mask
        filtered_up_max_mapping_scores[~filter_mask] = np.nan

        #ksizes = 7 * np.power(3, np.arange(4))
        ksizes = np.power(2, np.arange(5) + 2) - 1
        filtered_synthetic_frame_imgs = [synthetic_frame_img] + [nan_gaussian_filter(synthetic_frame_img, ksize=(ksize, ksize), unfiltered_point_value=np.nan)
                                                                 for ksize in ksizes]
        score_thresholds = np.power(0.5, np.arange(len(filtered_synthetic_frame_imgs)))

        filtered_synthetic_frame_img = np.full((hj, wj, 3), fill_value=np.nan, dtype=np.float32)
        for thresh_low, thresh_high, img_low, img_high in zip(score_thresholds[1:], score_thresholds[:-1],
                                                              filtered_synthetic_frame_imgs[1:], filtered_synthetic_frame_imgs[:-1]):
            level_mask = (filtered_up_max_mapping_scores > thresh_low) & (filtered_up_max_mapping_scores <= thresh_high)
            interp_weight_high = (filtered_up_max_mapping_scores[:, :, None] - thresh_low) / (thresh_high - thresh_low)
            interp_weight_low = 1 - interp_weight_high
            filtered_synthetic_frame_img[level_mask, :] = (interp_weight_low * img_low + interp_weight_high * img_high)[level_mask, :]

        level_mask = filtered_up_max_mapping_scores <= score_thresholds[-1]
        filtered_synthetic_frame_img[level_mask, :] = filtered_synthetic_frame_imgs[-1][level_mask, :]

        model_depth_img, model_depth_confidence = model_depth_images[primary_frame_idx]
        assert np.all(np.isfinite(model_depth_confidence))
        ref_depth_confidence = cv2.resize(model_depth_confidence, dsize=synthetic_image_size, fx=0, fy=0, interpolation=cv2.INTER_LINEAR)
        filtered_synthetic_frame_img[level_mask & (ref_depth_confidence < 0.5), :] = np.nan

        primary_frame_synthesis_elements[primary_frame_idx] = (img, h, w, hj, wj, xys_extent,
                                                               synthetic_camera_extrinsic, synthetic_camera_intrinsic,
                                                               mapping_scores, xyzfg, xfg, yfg)

        if ipython_env:
            plt.figure('Synthetic view', figsize=(24, 12))
            setup_new_fig_page()
            plt.suptitle(f'primary frame idx: {primary_frame_idx}')
            ax = plt.subplot(2, 2, 1)
            synthetic_frame_cmap = get_frame_idxs_cmap(synthetic_frame_idxs, N=mapping_scores.shape[0])
            plt.imshow(synthetic_frame_idxs, cmap=synthetic_frame_cmap, vmin=0, vmax=synthetic_frame_cmap.N-1, interpolation_stage='rgba')
            ax = plt.subplot(2, 2, 2, sharex=ax, sharey=ax)
            ax.set_facecolor('grey')
            plt.imshow(synthetic_frame_img / 255)
            plt.subplot(2, 2, 3, sharex=ax, sharey=ax)
            plt.imshow(up_max_mapping_scores, vmin=0, vmax=1)
            ax = plt.subplot(2, 2, 4, sharex=ax, sharey=ax)
            ax.set_facecolor('grey')
            plt.imshow(filtered_synthetic_frame_img / 255)
            plt.tight_layout()
            stash_fig_page()

    # %%

    plt.close('Loss components')
    plt.close('Grayscale intensity optimisation')
    plt.close('Optimised mapping')
    plt.close('Optimised synthetic view')

    # TODO: only map & optimise the set of coherent secondary frames

    # Optimise the frame mapping with a regularisation loss function
    # mapping_score_mask_threshold is the value representing the order of magnitude of the mapping score
    # around which masking takes effect
    mapping_score_mask_threshold = 0.01
    log_clamp_min = 1e-4 * mapping_score_mask_threshold

    mapping_scores_shape = set(mapping_scores.shape for _, _, _, _, _, _, _, _, mapping_scores, _, _, _ in primary_frame_synthesis_elements.values())
    assert len(mapping_scores_shape) == 1
    mapping_scores_shape = mapping_scores_shape.pop()
    assert np.all(np.array(mapping_scores_shape[1:]) % 4 == 0)
    down_mapping_scores_shape = mapping_scores_shape[:1] + tuple(np.array(mapping_scores_shape[1:]) // 4)

    model_mapping_scores = torch.zeros(down_mapping_scores_shape, dtype=torch.float32)
    model_max_mapping_scores = torch.zeros(down_mapping_scores_shape[1:], dtype=torch.float32)
    model_mapping_scores_mask = torch.ones(down_mapping_scores_shape[1:], dtype=torch.float32)
    model_frames = torch.zeros(down_mapping_scores_shape, dtype=torch.float32, requires_grad=True)
    # TODO: only map & optimise the set of coherent secondary frames, which would make the application of np.nan_to_num() redundant
    # Raise the interframe cost floor to apply a minimum base value for any junction/interface between frames
    model_interframe_costs = torch.tensor(np.maximum(interframe_costs, 0.05) * (1 - np.identity(len(np.diag(interframe_costs)))), dtype=torch.float32)

    def frame_loss_fn(model_frames):
        prob_model_frames = torch.nn.functional.softmax(model_frames, dim=0)
        loss_components = {}

        #loss_components['mapping cost'] = 10 * (model_max_mapping_scores - torch.sum(prob_model_frames * model_mapping_scores, dim=0))
        #loss_components['mapping cost'] = 1 - torch.sum(prob_model_frames * model_mapping_scores, dim=0) / torch.clamp(model_max_mapping_scores, min=log_clamp_min)
        #loss_components['mapping cost'] = model_max_mapping_scores / torch.clamp(torch.sum(prob_model_frames * model_mapping_scores, dim=0), min=log_clamp_min)
        #loss_components['mapping cost'] = torch.pow(torch.log(torch.clamp(torch.sum(prob_model_frames * model_mapping_scores, dim=0), min=log_clamp_min)) - torch.log(torch.clamp(model_max_mapping_scores, min=log_clamp_min)), 2)
        loss_components['mapping cost'] = torch.log(torch.clamp(model_max_mapping_scores, min=log_clamp_min)) - torch.log(torch.clamp(torch.sum(prob_model_frames * model_mapping_scores, dim=0), min=log_clamp_min))

        prob_interframe_costs = torch.einsum('ij,jab->iab', model_interframe_costs, prob_model_frames)
        dist_ud = (torch.sum(prob_model_frames[:, :-1, :] * prob_interframe_costs[:, 1:, :], dim=0)
                   * (model_mapping_scores_mask[:-1, :] + model_mapping_scores_mask[1:, :]))
        dist_lr = (torch.sum(prob_model_frames[:, :, :-1] * prob_interframe_costs[:, :, 1:], dim=0)
                   * (model_mapping_scores_mask[:, :-1] + model_mapping_scores_mask[:, 1:]))
        dist_uldr = (torch.sum(prob_model_frames[:, :-1, :-1] * prob_interframe_costs[:, 1:, 1:], dim=0)
                     * (model_mapping_scores_mask[:-1, :-1] + model_mapping_scores_mask[1:, 1:]))
        dist_urdl = (torch.sum(prob_model_frames[:, 1:, :-1] * prob_interframe_costs[:, :-1, 1:], dim=0)
                     * (model_mapping_scores_mask[1:, :-1] + model_mapping_scores_mask[:-1, 1:]))
        # torch.nn.functional.pad() pad parameter is specified as left, right pairs in from the last dimension to the first dimension
        dist_ud = torch.nn.functional.pad(dist_ud, (0, 0, 0, 1)) + torch.nn.functional.pad(dist_ud, (0, 0, 1, 0))
        dist_lr = torch.nn.functional.pad(dist_lr, (0, 1, 0, 0)) + torch.nn.functional.pad(dist_lr, (1, 0, 0, 0))
        dist_uldr = torch.nn.functional.pad(dist_uldr, (0, 1, 0, 1)) + torch.nn.functional.pad(dist_uldr, (1, 0, 1, 0))
        dist_urdl = torch.nn.functional.pad(dist_urdl, (1, 0, 0, 1)) + torch.nn.functional.pad(dist_urdl, (0, 1, 1, 0))
        loss_components['interframe cost'] = 0.1 * (dist_ud + dist_lr + dist_uldr + dist_urdl)

        """
        # The diagonal terms help to balance the loss for all border directions between frame mapping transitions.
        # Without the diagonal terms, the loss for horizontal and vertical borders is less than the loss for diagonals,
        # so borders tend to align horizontally or vertically.
        if False:
            # The L2 norm loss may be too much at odds with transitioning quickly between one-hot frame map vectors.
            # It appears to result in thin strips stacked with the thinner dimension in the direction of camera motion
            # for some regions of the map, particularly around the centre.
            grad_ud = (torch.sum(torch.pow(prob_model_frames[:, :-1, :] - prob_model_frames[:, 1:, :], 2), dim=0)
                       * (model_mapping_scores_mask[:-1, :] + model_mapping_scores_mask[1:, :]))
            grad_lr = (torch.sum(torch.pow(prob_model_frames[:, :, :-1] - prob_model_frames[:, :, 1:], 2), dim=0)
                       * (model_mapping_scores_mask[:, :-1] + model_mapping_scores_mask[:, 1:]))
            grad_uldr = (torch.sum(torch.pow(prob_model_frames[:, :-1, :-1] - prob_model_frames[:, 1:, 1:], 2), dim=0)
                         * (model_mapping_scores_mask[:-1, :-1] + model_mapping_scores_mask[1:, 1:]))
            grad_urdl = (torch.sum(torch.pow(prob_model_frames[:, 1:, :-1] - prob_model_frames[:, :-1, 1:], 2), dim=0)
                         * (model_mapping_scores_mask[1:, :-1] + model_mapping_scores_mask[:-1, 1:]))
        else:
            grad_ud = (torch.sum(torch.abs(prob_model_frames[:, :-1, :] - prob_model_frames[:, 1:, :]), dim=0)
                       * (model_mapping_scores_mask[:-1, :] + model_mapping_scores_mask[1:, :]))
            grad_lr = (torch.sum(torch.abs(prob_model_frames[:, :, :-1] - prob_model_frames[:, :, 1:]), dim=0)
                       * (model_mapping_scores_mask[:, :-1] + model_mapping_scores_mask[:, 1:]))
            grad_uldr = (torch.sum(torch.abs(prob_model_frames[:, :-1, :-1] - prob_model_frames[:, 1:, 1:]), dim=0)
                         * (model_mapping_scores_mask[:-1, :-1] + model_mapping_scores_mask[1:, 1:]))
            grad_urdl = (torch.sum(torch.abs(prob_model_frames[:, 1:, :-1] - prob_model_frames[:, :-1, 1:]), dim=0)
                         * (model_mapping_scores_mask[1:, :-1] + model_mapping_scores_mask[:-1, 1:]))
        # torch.nn.functional.pad() pad parameter is specified as left, right pairs in from the last dimension to the first dimension
        grad_ud = torch.nn.functional.pad(grad_ud, (0, 0, 0, 1)) + torch.nn.functional.pad(grad_ud, (0, 0, 1, 0))
        grad_lr = torch.nn.functional.pad(grad_lr, (0, 1, 0, 0)) + torch.nn.functional.pad(grad_lr, (1, 0, 0, 0))
        grad_uldr = torch.nn.functional.pad(grad_uldr, (0, 1, 0, 1)) + torch.nn.functional.pad(grad_uldr, (1, 0, 1, 0))
        grad_urdl = torch.nn.functional.pad(grad_urdl, (1, 0, 0, 1)) + torch.nn.functional.pad(grad_urdl, (0, 1, 1, 0))
        loss_components['gradient'] = 0.05 * (grad_ud + grad_lr + grad_uldr + grad_urdl)
        """

        #prob_model_frames_neighbourhood_mean = torch.nn.functional.conv2d(prob_model_frames[:, None, :, :],
        #                                                                  torch.ones((1, 1, 2, 2), dtype=torch.float32),
        #                                                                  padding='valid')[:, 0, :, :] / 4
        prob_model_frames_neighbourhood_mean = (prob_model_frames[:, :-1, :-1] + prob_model_frames[:, :-1, 1:]
                                                + prob_model_frames[:, 1:, :-1] + prob_model_frames[:, 1:, 1:]) / 4
        prob_model_frames_neighbourhood_norm_var = (torch.sum(torch.pow(prob_model_frames[:, :-1, :-1] - prob_model_frames_neighbourhood_mean, 2), dim=0) * model_mapping_scores_mask[:-1, :-1]
                                                    + torch.sum(torch.pow(prob_model_frames[:, :-1, 1:] - prob_model_frames_neighbourhood_mean, 2), dim=0) * model_mapping_scores_mask[:-1, 1:]
                                                    + torch.sum(torch.pow(prob_model_frames[:, 1:, :-1] - prob_model_frames_neighbourhood_mean, 2), dim=0) * model_mapping_scores_mask[1:, :-1]
                                                    + torch.sum(torch.pow(prob_model_frames[:, 1:, 1:] - prob_model_frames_neighbourhood_mean, 2), dim=0) * model_mapping_scores_mask[1:, 1:]) / 4
        loss_components['variance'] = 0.2 * prob_model_frames_neighbourhood_norm_var

        #loss_components['entropy'] = 0.1 * -torch.log(torch.clamp(torch.var(prob_model_frames, dim=0) * prob_model_frames.shape[0] * model_mapping_scores_mask, min=log_clamp_min))
        # Divide by np.log(prob_model_frames.shape[0]) to calculate the entropy relative to that of a uniform distribution
        #loss_components['entropy'] = 1.0 * -torch.sum(torch.log(torch.clamp(prob_model_frames, min=log_clamp_min)) * prob_model_frames, dim=0) / np.log(prob_model_frames.shape[0]) * model_mapping_scores_mask
        loss_components['entropy'] = 1.0 * torch.pow(torch.sum(torch.log(torch.clamp(prob_model_frames, min=log_clamp_min)) * prob_model_frames, dim=0) / np.log(prob_model_frames.shape[0]), 2) * model_mapping_scores_mask

        #loss_components['information'] = 1e-3 * torch.log(1 + 10 * torch.sum(prob_model_frames, dim=(1, 2)))

        return sum(torch.mean(loss_component) for loss_component in loss_components.values()), loss_components

    graphed_frame_loss_fn = torch.cuda.make_graphed_callables(frame_loss_fn, sample_args=(model_frames,))

    for primary_frame_idx in primary_frame_synthesis_elements:

        print('optimising primary_frame_idx', primary_frame_idx)

        (img, h, w, hj, wj, xys_extent,
         synthetic_camera_extrinsic, synthetic_camera_intrinsic,
         mapping_scores, xyzfg, xfg, yfg) = primary_frame_synthesis_elements[primary_frame_idx]

        down_mapping_scores = []
        for mapping_score in mapping_scores:
            filtered_mapping_score = np.array(mapping_score)
            filtered_mapping_score[~np.isfinite(mapping_score)] = 0
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ksize=(5, 5))
            kernel = kernel | kernel.T
            filtered_mapping_score = cv2.dilate(filtered_mapping_score, kernel, iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ksize=(9, 9))
            kernel = kernel | kernel.T
            filtered_mapping_score = cv2.erode(filtered_mapping_score, kernel, iterations=1, borderType=cv2.BORDER_REPLICATE)
            filtered_mapping_score[~np.isfinite(mapping_score)] = 0
            down_mapping_scores.append(cv2.resize(filtered_mapping_score, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_LINEAR))
        down_mapping_scores = np.stack(down_mapping_scores)

        with torch.no_grad():
            model_mapping_scores.copy_(torch.tensor(down_mapping_scores, dtype=torch.float32))
            model_max_mapping_scores.copy_(torch.max(model_mapping_scores, dim=0).values)
            model_mapping_scores_mask.copy_(torch.clamp(model_max_mapping_scores / mapping_score_mask_threshold, min=log_clamp_min, max=1.0))
            model_frames.copy_(torch.tensor(np.identity(down_mapping_scores.shape[0])[primary_frame_idx, :][:, None, None] * np.ones(down_mapping_scores.shape[1:]),
                                            dtype=torch.float32))

        lr = 0.005
        num_steps = 20000
        convergence_criterion = {'atol': 1e-5, 'window_size': 500, 'min_num_steps': 2000}
        optimiser = torch.optim.Adam([model_frames], lr=lr, fused=torch.get_default_device().type=='cuda')
        lr_lambda = lambda epoch: (np.sin(min((epoch + 1) / convergence_criterion['min_num_steps'], 0.5) * np.pi)
                                   * np.power(0.1, max(epoch - 0.5 * convergence_criterion['min_num_steps'], 0) / num_steps))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda=lr_lambda)
        losses = []
        loss_components = {}
        for optim_step in range(num_steps):
            optimiser.zero_grad()
            loss, loss_components = graphed_frame_loss_fn(model_frames)
            loss.backward()
            optimiser.step()
            scheduler.step()
            losses.append(loss.numpy(force=True))
            loss_window_std = np.std(losses[-convergence_criterion['window_size']:])
            if optim_step % 100 == 0:
                print('optim_step', optim_step, 'loss', losses[-1], 'loss_window_std', loss_window_std, 'learning rate', scheduler.get_last_lr()[0])
            if optim_step >= convergence_criterion['min_num_steps'] and loss_window_std < convergence_criterion['atol']:
                break

        print('len(losses)', len(losses))
        print('initial, first, final loss', losses[0], losses[convergence_criterion['min_num_steps']], losses[-1])
        print('highest, lowest loss', np.max(losses[convergence_criterion['min_num_steps']:]), np.min(losses[convergence_criterion['min_num_steps']:]))

        prob_model_frames = torch.nn.functional.softmax(model_frames, dim=0).numpy(force=True)
        model_frames_idxs = np.argmax(prob_model_frames, axis=0)
        model_core_frame_idxs = np.sort(np.unique(model_frames_idxs))


        # Optimise the grayscale intensity transforms for each of the core frames
        gray_step = 2
        assert wj % gray_step == 0 and hj % gray_step == 0
        wg, hg = wj // gray_step, hj // gray_step
        camera_intrinsic_gray = np.block([[synthetic_camera_intrinsic[:2, :2] / gray_step, (synthetic_camera_intrinsic[:2, 2:] + 0.5) / gray_step - 0.5], [0, 0, 1]])

        xyzsg, _, xsg, ysg, _, _ = ray_cast_grid_points(primary_frame_idx, synthetic_camera_extrinsic, camera_intrinsic_gray, wg, hg)

        gray_prob_model_frames = np.stack([cv2.resize(prob_model_frames[idx, :, :], dsize=(wg, hg), fx=0, fy=0, interpolation=cv2.INTER_LINEAR)
                                           for idx in model_core_frame_idxs])
        gray_model_frames_idxs = model_core_frame_idxs[np.argmax(gray_prob_model_frames, axis=0)]

        core_frame_imgs = []
        core_frame_pixels_and_weights = []
        pixel_frame_bins = collections.defaultdict(dict)
        for core_idx, secondary_frame_idx in enumerate(model_core_frame_idxs):
            sec_gray = rgb_to_gray(filtered_frame_images[secondary_frame_idx], dtype=np.float32)
            filtered_sec_gray = nan_gaussian_filter(sec_gray, ksize=(31, 31))
            filtered_sec_gray[frame_img_masks[secondary_frame_idx]] = np.nan

            _, _, _, _, depth_img, normal_coincidence_img = ray_cast_grid_points(secondary_frame_idx, camera_extrinsics[secondary_frame_idx], camera_intrinsic, w, h)
            filtered_depth_img = nan_gaussian_filter(depth_img, ksize=(101, 101), unfiltered_point_value=np.nan)
            filtered_normal_coincidence_img = nan_gaussian_filter(normal_coincidence_img, ksize=(101, 101), unfiltered_point_value=np.nan)
            core_frame_imgs.append((filtered_depth_img, filtered_normal_coincidence_img))

            sec_frame_img = np.stack([filtered_sec_gray, filtered_depth_img, filtered_normal_coincidence_img], axis=-1, dtype=np.float32)

            secondary_camera_extrinsic = camera_extrinsics[secondary_frame_idx]
            camera_transform = secondary_camera_extrinsic @ np.linalg.inv(synthetic_camera_extrinsic)

            secondary_object_points = camera_transform[:3, :3] @ xyzsg + camera_transform[:3, 3:]
            secondary_projected_points = camera_intrinsic @ secondary_object_points
            secondary_projected_points = secondary_projected_points[:2, :] / secondary_projected_points[2, :]

            cross_flow = np.full((hg, wg, 2), fill_value=np.nan, dtype=np.float32)
            cross_flow[ysg, xsg] = secondary_projected_points.T

            if False:
                sec_frame_img_warp = cv2.remap(cv2.copyMakeBorder(sec_frame_img, top=1, bottom=1, left=1, right=1, borderType=cv2.BORDER_REPLICATE),
                                               cross_flow + 1, None, cv2.INTER_LINEAR,
                                               borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan,)*sec_frame_img.shape[-1])
            else:
                sec_frame_img_warp = cv2.remap(sec_frame_img, cross_flow, None, cv2.INTER_LINEAR,
                                               borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan,)*sec_frame_img.shape[-1])

            xyr_img = np.full((hg, wg, 3), fill_value=np.nan, dtype=np.float32)
            xy = secondary_object_points[:2, :] / secondary_object_points[2, :]
            xyr_img[ysg, xsg] = np.vstack([xy, np.linalg.norm(xy, axis=0)]).T

            render_mask = gray_model_frames_idxs == secondary_frame_idx
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ksize=(25, 25))
            kernel = kernel | kernel.T
            render_mask = cv2.dilate(render_mask.astype(np.uint8), kernel, iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)

            mapping_score = mapping_scores[secondary_frame_idx, :, :]
            gray_mapping_score = cv2.resize(mapping_score, dsize=(wg, hg), fx=0, fy=0, interpolation=cv2.INTER_LINEAR)

            pixel_frame_bin_mask = (render_mask
                                    & np.all(np.isfinite(sec_frame_img_warp), axis=-1)
                                    & (gray_mapping_score >= mapping_score_mask_threshold))

            core_frame_pixels_and_weights.append(np.hstack([sec_frame_img_warp[pixel_frame_bin_mask, :],
                                                            xyr_img[pixel_frame_bin_mask, :],
                                                            gray_mapping_score[pixel_frame_bin_mask][:, None]]))

            for pixel_idx, (y, x) in enumerate(np.stack(np.where(pixel_frame_bin_mask)).T):
                pixel_frame_bins[(x, y)][core_idx] = pixel_idx

        pixel_frame_bins = {xy: pixel_frame_bin for xy, pixel_frame_bin in pixel_frame_bins.items() if len(pixel_frame_bin) >= 2}

        intersecting_frame_pixels = []
        intersecting_frame_pixel_weights = []
        for xy, pixel_frame_bin in pixel_frame_bins.items():
            frame_pixels = []
            frame_pixel_weights = []
            for core_idx in range(len(model_core_frame_idxs)):
                if core_idx in pixel_frame_bin:
                    pixel_idx = pixel_frame_bin[core_idx]
                    gray, depth, normal_coincidence, x, y, r, weight = core_frame_pixels_and_weights[core_idx][pixel_idx, :]
                    frame_pixels.append((16,
                                         gray,
                                         gray * depth / 10,
                                         gray * np.power(depth / 10, 2),
                                         gray * (1 - np.clip(normal_coincidence, 0, np.inf)),
                                         gray * np.power(1 - np.clip(normal_coincidence, 0, np.inf), 2),
                                         gray * x,
                                         gray * np.power(x, 2),
                                         gray * y,
                                         gray * np.power(y, 2),
                                         gray * r,
                                         gray * np.power(r, 2)))
                    frame_pixel_weights.append(np.clip(weight, 1 / len(pixel_frame_bin), np.inf))
                else:
                    frame_pixels.append((0,) * 12)
                    frame_pixel_weights.append(0)
            intersecting_frame_pixels.append(frame_pixels)
            intersecting_frame_pixel_weights.append(frame_pixel_weights)

        model_frame_intensity_transform_coeffs = torch.tensor(np.zeros((len(model_core_frame_idxs), 12)), dtype=torch.float32, requires_grad=True)
        model_intersecting_frame_pixels = torch.tensor(np.array(intersecting_frame_pixels), dtype=torch.float32)
        model_intersecting_frame_pixel_weights = np.array(intersecting_frame_pixel_weights)
        model_intersecting_frame_pixel_counts = torch.tensor(np.sum(model_intersecting_frame_pixel_weights > 0, axis=-1), dtype=torch.float32)
        model_intersecting_frame_pixel_normed_weights = torch.tensor(model_intersecting_frame_pixel_weights / np.sum(model_intersecting_frame_pixel_weights, axis=-1, keepdims=True), dtype=torch.float32)

        untransformed_pixels = model_intersecting_frame_pixels[:, :, 1] / 255
        weighted_untransformed_pixels_mean_std = torch.std(torch.sum(model_intersecting_frame_pixel_normed_weights * untransformed_pixels, axis=-1))

        def pixel_loss_fn(model_frame_intensity_transform_coeffs):
            transformed_pixel_deltas = torch.sum(model_intersecting_frame_pixels * model_frame_intensity_transform_coeffs, axis=-1) / 255
            transformed_pixels = untransformed_pixels + transformed_pixel_deltas

            weighted_pixel_deltas = torch.sum(model_intersecting_frame_pixel_normed_weights * transformed_pixel_deltas, axis=-1)
            weighted_pixels_mean = torch.sum(model_intersecting_frame_pixel_normed_weights * transformed_pixels, axis=-1)
            weighted_pixels_var = torch.sum(model_intersecting_frame_pixel_normed_weights * torch.pow(transformed_pixels, 2), axis=-1) - torch.pow(weighted_pixels_mean, 2)

            # Heavy tailed bell shaped function based on Student's t-distribution with v = 1 (i.e. Cauchy distribution)
            # y=1/(1+x**2) has a knee point at x ~ 3.0 beyond which it slowly converges to 0, e.g. [1.0, 0.5], [3.0, 0.1], [9.9, 0.01]
            threshold = 64.0 / 255
            pixel_var_losses = 1 - 1 / (1 + weighted_pixels_var / np.power(threshold / 3.0, 2))
            pixel_var_losses *= model_intersecting_frame_pixel_counts

            pixel_loss_components = {}
            pixel_loss_components['pixel var'] = torch.mean(pixel_var_losses)
            pixel_loss_components['pixel mean std delta'] = 1e5 * torch.pow(torch.std(weighted_pixels_mean) - weighted_untransformed_pixels_mean_std, 2)
            pixel_loss_components['pixel mean saturation'] = 10.0 * (torch.mean(torch.pow(torch.clamp(weighted_pixels_mean - 1, min=0), 2))
                                                                     + torch.mean(torch.pow(torch.clamp(weighted_pixels_mean, max=0), 2)))
            # TODO: if the original source images are not well balanced in the first place,
            #       then these distribution regularisation constraints on weighted_pixel_deltas may not be valid
            pixel_loss_components['weighted_pixel_deltas mean'] = 100.0 * torch.pow(torch.mean(weighted_pixel_deltas), 2)
            #pixel_loss_components['weighted_pixel_deltas mean'] = 1.0 * torch.abs(torch.mean(weighted_pixel_deltas))
            pixel_loss_components['weighted_pixel_deltas var'] = 10.0 * torch.var(weighted_pixel_deltas)
            # Note that dividing the 3rd moment by the standard deviation to calculate the normalised / standardised skewness
            # results in poorer convergence (i.e. oscillations)
            pixel_loss_components['weighted_pixel_deltas skew'] = 50.0 * torch.abs(torch.mean(torch.pow(weighted_pixel_deltas - torch.mean(weighted_pixel_deltas), 3)))

            return sum(pixel_loss_components.values()), pixel_loss_components, weighted_pixel_deltas, weighted_pixels_mean, weighted_pixels_var

        graphed_pixel_loss_fn = torch.cuda.make_graphed_callables(pixel_loss_fn, sample_args=(model_frame_intensity_transform_coeffs,))

        lr = 0.005
        num_steps = 10000
        convergence_criterion = {'atol': 1e-4, 'window_size': 500, 'min_num_steps': 1000}
        optimiser = torch.optim.Adam([model_frame_intensity_transform_coeffs], lr=lr, fused=torch.get_default_device().type=='cuda')
        lr_lambda = lambda epoch: (np.sin(min((epoch + 1) / convergence_criterion['min_num_steps'], 0.5) * np.pi)
                                   * np.power(0.1, max(epoch - 0.5 * convergence_criterion['min_num_steps'], 0) / num_steps))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda=lr_lambda)
        losses = []
        pixel_loss_components = {}
        weighted_pixel_deltas, weighted_pixels_mean, weighted_pixels_var = None, None, None
        for optim_step in range(num_steps):
            optimiser.zero_grad()
            loss, pixel_loss_components, weighted_pixel_deltas, weighted_pixels_mean, weighted_pixels_var = graphed_pixel_loss_fn(model_frame_intensity_transform_coeffs)
            loss.backward()
            optimiser.step()
            scheduler.step()
            losses.append(loss.numpy(force=True))
            loss_window_std = np.std(losses[-convergence_criterion['window_size']:])
            if optim_step % 100 == 0:
                print('optim_step', optim_step, 'loss', losses[-1], 'loss_window_std', loss_window_std, 'learning rate', scheduler.get_last_lr()[0])
            if optim_step >= convergence_criterion['min_num_steps'] and loss_window_std < convergence_criterion['atol']:
                break

        print('len(losses)', len(losses))
        print('initial, first, final loss', losses[0], losses[convergence_criterion['min_num_steps']], losses[-1])
        print('highest, lowest loss', np.max(losses[convergence_criterion['min_num_steps']:]), np.min(losses[convergence_criterion['min_num_steps']:]))

        for title, loss_component in pixel_loss_components.items():
            print(title, loss_component.numpy(force=True))

        frame_intensity_transform_coeffs = model_frame_intensity_transform_coeffs.numpy(force=True)
        #print(frame_intensity_transform_coeffs)


        # Generate the synthetic view using the optimised frame and intensity transforms
        up_prob_model_frames = np.stack([cv2.resize(prob_model_frames[idx, :, :], dsize=(wj, hj), fx=0, fy=0, interpolation=cv2.INTER_LINEAR)
                                         for idx in model_core_frame_idxs])
        up_model_frames_idxs = model_core_frame_idxs[np.argmax(up_prob_model_frames, axis=0)]

        up_model_synthetic_frame_img = np.full((hj, wj, 3), fill_value=np.nan, dtype=np.float32)
        up_max_model_mapping_scores = np.full((hj, wj), fill_value=np.nan, dtype=np.float32)

        h, w = img.shape[:2]
        yg, xg = np.mgrid[0:h, 0:w].reshape((2, -1)).astype(int)
        uvg = np.vstack([xg, yg]) - camera_intrinsic[:2, 2:]
        xyg = np.linalg.inv(camera_intrinsic[:2, :2]) @ uvg

        xyr_img = np.full((h, w, 3), fill_value=np.nan, dtype=np.float32)
        xyr_img[yg, xg] = np.vstack([xyg, np.linalg.norm(xyg, axis=0)]).T

        for core_idx, secondary_frame_idx in enumerate(model_core_frame_idxs):
            sec_img = frame_images[secondary_frame_idx]
            filtered_depth_img, filtered_normal_coincidence_img = core_frame_imgs[core_idx]
            transformed_sec_img = (16 * frame_intensity_transform_coeffs[core_idx, 0]
                                   + sec_img.astype(np.float32) * (1 + frame_intensity_transform_coeffs[core_idx, 1]
                                                                   + filtered_depth_img / 10 * frame_intensity_transform_coeffs[core_idx, 2]
                                                                   + np.power(filtered_depth_img / 10, 2) * frame_intensity_transform_coeffs[core_idx, 3]
                                                                   + (1 - np.clip(filtered_normal_coincidence_img, 0, np.inf)) * frame_intensity_transform_coeffs[core_idx, 4]
                                                                   + np.power((1 - np.clip(filtered_normal_coincidence_img, 0, np.inf)), 2) * frame_intensity_transform_coeffs[core_idx, 5]
                                                                   + np.sum(xyr_img * frame_intensity_transform_coeffs[core_idx, [6, 8, 10]], axis=-1)
                                                                   + np.sum(np.power(xyr_img, 2) * frame_intensity_transform_coeffs[core_idx, [7, 9, 11]], axis=-1)
                                                                   )[:, :, None])

            secondary_camera_extrinsic = camera_extrinsics[secondary_frame_idx]
            camera_transform = secondary_camera_extrinsic @ np.linalg.inv(synthetic_camera_extrinsic)

            secondary_projected_points = camera_intrinsic @ (camera_transform[:3, :3] @ xyzfg + camera_transform[:3, 3:])
            secondary_projected_points = secondary_projected_points[:2, :] / secondary_projected_points[2, :]

            cross_flow = np.full((hj, wj, 2), fill_value=np.nan, dtype=np.float32)
            cross_flow[yfg, xfg] = secondary_projected_points.T

            if False:
                sec_img_warp = cv2.remap(cv2.copyMakeBorder(transformed_sec_img, top=1, bottom=1, left=1, right=1, borderType=cv2.BORDER_REPLICATE),
                                         cross_flow + 1, None, cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan,)*transformed_sec_img.shape[-1])
            else:
                sec_img_warp = cv2.remap(transformed_sec_img, cross_flow, None, cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan,)*transformed_sec_img.shape[-1])

            render_mask = up_model_frames_idxs == secondary_frame_idx
            up_model_synthetic_frame_img[render_mask] = sec_img_warp[render_mask]
            up_max_model_mapping_scores[render_mask] = cv2.resize(mapping_scores[secondary_frame_idx, :, :], dsize=(wj, hj), fx=0, fy=0, interpolation=cv2.INTER_LINEAR)[render_mask]

        assert np.nanmin(up_max_model_mapping_scores) >= 0 and np.nanmax(up_max_model_mapping_scores) <= 1
        filtered_up_max_model_mapping_scores = nan_gaussian_filter(up_max_model_mapping_scores, ksize=(15, 15), unfiltered_point_value=np.nan)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ksize=(5, 5))
        kernel = kernel | kernel.T
        pad_width = 8
        padded_patch_img = cv2.copyMakeBorder(~np.isfinite(up_max_model_mapping_scores).astype(np.uint8),
                                              top=pad_width, bottom=pad_width, left=pad_width, right=pad_width,
                                              borderType=cv2.BORDER_CONSTANT, value=0)
        patch_mask = cv2.morphologyEx(padded_patch_img, op=cv2.MORPH_TOPHAT, kernel=kernel,
                                      iterations=2, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        patch_mask = patch_mask[pad_width:-pad_width, pad_width:-pad_width].astype(bool)
        filter_mask = np.isfinite(up_max_model_mapping_scores) | patch_mask
        filtered_up_max_model_mapping_scores[~filter_mask] = np.nan

        #ksizes = 7 * np.power(3, np.arange(4))
        ksizes = np.power(2, np.arange(5) + 2) - 1
        filtered_up_model_synthetic_frame_imgs = [up_model_synthetic_frame_img] + [nan_gaussian_filter(up_model_synthetic_frame_img, ksize=(ksize, ksize), unfiltered_point_value=np.nan)
                                                                                   for ksize in ksizes]
        score_thresholds = np.power(0.5, np.arange(len(filtered_up_model_synthetic_frame_imgs)))

        filtered_up_model_synthetic_frame_img = np.full((hj, wj, 3), fill_value=np.nan, dtype=np.float32)
        for thresh_low, thresh_high, img_low, img_high in zip(score_thresholds[1:], score_thresholds[:-1],
                                                              filtered_up_model_synthetic_frame_imgs[1:], filtered_up_model_synthetic_frame_imgs[:-1]):
            level_mask = (filtered_up_max_model_mapping_scores > thresh_low) & (filtered_up_max_model_mapping_scores <= thresh_high)
            interp_weight_high = (filtered_up_max_model_mapping_scores[:, :, None] - thresh_low) / (thresh_high - thresh_low)
            interp_weight_low = 1 - interp_weight_high
            filtered_up_model_synthetic_frame_img[level_mask, :] = (interp_weight_low * img_low + interp_weight_high * img_high)[level_mask, :]

        level_mask = filtered_up_max_model_mapping_scores <= score_thresholds[-1]
        filtered_up_model_synthetic_frame_img[level_mask, :] = filtered_up_model_synthetic_frame_imgs[-1][level_mask, :]

        model_depth_img, model_depth_confidence = model_depth_images[primary_frame_idx]
        assert np.all(np.isfinite(model_depth_confidence))
        ref_depth_confidence = cv2.resize(model_depth_confidence, dsize=synthetic_image_size, fx=0, fy=0, interpolation=cv2.INTER_LINEAR)
        filtered_up_model_synthetic_frame_img[level_mask & (ref_depth_confidence < 0.5), :] = np.nan

        filename_stem = f'{primary_frame_idx}.{datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")}'

        output_img = np.array(filtered_up_model_synthetic_frame_img)
        output_img[~np.isfinite(output_img)] = 127
        output_img = np.clip(output_img, 0, 255).astype(np.uint8)
        output_path = output_dirpath / (filename_stem + '.png')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(output_path, cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR), params=[cv2.IMWRITE_PNG_COMPRESSION, 1])

        model_mapping_scores_frame_idxs = np.argmax(model_mapping_scores.numpy(force=True), axis=0)
        model_mapping_scores_cmap = get_frame_idxs_cmap(model_mapping_scores_frame_idxs, N=model_mapping_scores.shape[0])
        up_model_cmap = get_frame_idxs_cmap(up_model_frames_idxs, N=model_mapping_scores.shape[0])

        canvas_mesh = integrated_weighted_canvas_meshes[primary_frame_idx]
        output_path = output_dirpath / (filename_stem + '.pickle')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'wb') as pickle_file:
            pickle.dump({'synthetic_camera_extrinsic': synthetic_camera_extrinsic,
                         'synthetic_camera_intrinsic': synthetic_camera_intrinsic,
                         'filtered_up_model_synthetic_frame_img': filtered_up_model_synthetic_frame_img,
                         'vertices': np.array(canvas_mesh.vertices, dtype=np.float32),
                         'triangles': np.array(canvas_mesh.triangles, dtype=np.int32),
                         'vertex_colors': np.array(canvas_mesh.vertex_colors, dtype=np.float32),
                         'up_model_frames_idxs': up_model_frames_idxs.astype(np.int32),
                         'up_model_cmap': up_model_cmap,
                         'up_max_model_mapping_scores': up_max_model_mapping_scores},
                        pickle_file)


        if ipython_env:
            plt.figure('Loss components', figsize=(24, 12))
            setup_new_fig_page()
            loss = sum(np.mean(loss_component.numpy(force=True)) for loss_component in loss_components.values())
            plt.suptitle(f'primary frame idx: {primary_frame_idx} {loss:.5f}')
            ncols = 3
            nrows = int(np.ceil((2 + len(loss_components)) / ncols))
            ax = plt.subplot(nrows, ncols, 1)
            plt.imshow(model_frames_idxs, cmap=up_model_cmap, vmin=0, vmax=up_model_cmap.N-1,
                       extent=xys_extent, interpolation_stage='rgba')
            ax = plt.subplot(nrows, ncols, 2, sharex=ax, sharey=ax)
            ax.set_facecolor('grey')
            plt.imshow(np.clip(filtered_up_model_synthetic_frame_img / 255, 0, 1))
            for idx, (title, loss_component) in enumerate(loss_components.items()):
                loss_component = loss_component.numpy(force=True)
                if len(loss_component.shape) < 2:
                    plt.subplot(nrows, ncols, 3 + idx)
                    plt.plot(loss_component)
                else:
                    plt.subplot(nrows, ncols, 3 + idx, sharex=ax, sharey=ax)
                    wp = (xys_extent[1] - xys_extent[0]) / model_frames_idxs.shape[1]
                    hp = (xys_extent[2] - xys_extent[3]) / model_frames_idxs.shape[0]
                    shape_diff = np.array(model_frames_idxs.shape[:2]) - np.array(loss_component.shape[:2])
                    sub_xys_extent = (xys_extent[0] + wp * shape_diff[1] / 2, xys_extent[1] - wp * shape_diff[1] / 2,
                                      xys_extent[2] - hp * shape_diff[0] / 2, xys_extent[3] + hp * shape_diff[0] / 2)
                    plt.imshow(loss_component, extent=sub_xys_extent)
                plt.title(f'{title} {np.mean(loss_component):.5f}')
            plt.tight_layout()
            stash_fig_page()

            plt.figure('Grayscale intensity optimisation', figsize=(24, 12))
            setup_new_fig_page()
            plt.suptitle(f'primary frame idx: {primary_frame_idx}')
            ax = plt.subplot(3, 3, 1)
            plt.imshow(up_model_frames_idxs, cmap=up_model_cmap, vmin=0, vmax=up_model_cmap.N-1, interpolation_stage='rgba')
            plt.title('up_model_frames_idxs')
            ax = plt.subplot(3, 3, 2, sharex=ax, sharey=ax)
            ax.set_facecolor('grey')
            plt.imshow(np.clip(up_model_synthetic_frame_img / 255, 0, 1))
            plt.title('up_model_synthetic_frame_img')
            plt.subplot(3, 3, 3, sharex=ax, sharey=ax)
            plt.imshow(up_max_model_mapping_scores, vmin=0, vmax=1)
            plt.title('up_max_model_mapping_scores')
            ax = plt.subplot(3, 3, 4, sharex=ax, sharey=ax)
            ax.set_facecolor('grey')
            pixel_frame_bin_counts = np.full((hg, wg), fill_value=np.nan, dtype=np.float32)
            for xy, pixel_frame_bin in pixel_frame_bins.items():
                pixel_frame_bin_counts[xy[1], xy[0]] = len(pixel_frame_bin)
            plt.imshow(pixel_frame_bin_counts, extent=xys_extent)
            plt.title('pixel_frame_bin_counts')
            if weighted_pixel_deltas is not None:
                ax = plt.subplot(3, 3, 5, sharex=ax, sharey=ax)
                ax.set_facecolor('grey')
                weighted_pixel_delta_img = np.full((hg, wg), fill_value=np.nan, dtype=np.float32)
                for xy, value in zip(pixel_frame_bins, weighted_pixel_deltas.numpy(force=True)):
                    weighted_pixel_delta_img[xy[1], xy[0]] = value
                absvmax = np.nanmax(np.abs(weighted_pixel_delta_img))
                plt.imshow(weighted_pixel_delta_img, cmap='seismic', vmin=-absvmax, vmax=absvmax, extent=xys_extent)
                plt.title('weighted_pixel_delta_img')
                plt.subplot(3, 3, 6)
                plt.hist(weighted_pixel_deltas.numpy(force=True), bins=100)
                plt.title('weighted_pixel_deltas')
            if weighted_pixels_mean is not None:
                ax = plt.subplot(3, 3, 7, sharex=ax, sharey=ax)
                ax.set_facecolor('darkslateblue')
                weighted_pixels_mean_img = np.full((hg, wg), fill_value=np.nan, dtype=np.float32)
                for xy, value in zip(pixel_frame_bins, weighted_pixels_mean.numpy(force=True)):
                    weighted_pixels_mean_img[xy[1], xy[0]] = value
                plt.imshow(weighted_pixels_mean_img, cmap='gray', vmin=0, vmax=1, extent=xys_extent)
                plt.title('weighted_pixels_mean_img')
            if weighted_pixels_var is not None:
                ax = plt.subplot(3, 3, 8, sharex=ax, sharey=ax)
                ax.set_facecolor('grey')
                weighted_pixels_var_img = np.full((hg, wg), fill_value=np.nan, dtype=np.float32)
                for xy, value in zip(pixel_frame_bins, weighted_pixels_var.numpy(force=True)):
                    weighted_pixels_var_img[xy[1], xy[0]] = value
                plt.imshow(weighted_pixels_var_img, extent=xys_extent)
                plt.title('weighted_pixels_var_img')
                plt.subplot(3, 3, 9)
                plt.hist(weighted_pixels_var.numpy(force=True), bins=100, log=True)
                plt.title('weighted_pixels_var')
            plt.tight_layout()
            stash_fig_page()

            plt.figure('Optimised mapping', figsize=(24, 12))
            setup_new_fig_page()
            plt.suptitle(f'primary frame idx: {primary_frame_idx}')
            ax = plt.subplot(2, 3, 1)
            plt.imshow(model_mapping_scores_frame_idxs, cmap=model_mapping_scores_cmap, vmin=0, vmax=model_mapping_scores_cmap.N-1,
                       extent=xys_extent, interpolation_stage='rgba')
            plt.subplot(2, 3, 2, sharex=ax, sharey=ax)
            plt.imshow(model_frames_idxs, cmap=up_model_cmap, vmin=0, vmax=up_model_cmap.N-1,
                       extent=xys_extent, interpolation_stage='rgba')
            plt.subplot(2, 3, 3, sharex=ax, sharey=ax)
            plt.imshow(up_model_frames_idxs, cmap=up_model_cmap, vmin=0, vmax=up_model_cmap.N-1, interpolation_stage='rgba')
            ax = plt.subplot(2, 3, 4, sharex=ax, sharey=ax)
            ax.set_facecolor('grey')
            plt.imshow(np.clip(up_model_synthetic_frame_img / 255, 0, 1))
            plt.subplot(2, 3, 5, sharex=ax, sharey=ax)
            plt.imshow(up_max_model_mapping_scores, vmin=0, vmax=1)
            ax = plt.subplot(2, 3, 6, sharex=ax, sharey=ax)
            ax.set_facecolor('grey')
            plt.imshow(np.clip(filtered_up_model_synthetic_frame_img / 255, 0, 1))
            plt.tight_layout()
            stash_fig_page()

            plt.figure('Optimised synthetic view', figsize=(24, 12))
            setup_new_fig_page()
            plt.suptitle(f'primary frame idx: {primary_frame_idx}')
            ax = plt.subplot(1, 1, 1)
            ax.set_facecolor('grey')
            plt.imshow(np.clip(filtered_up_model_synthetic_frame_img / 255, 0, 1))
            plt.tight_layout()
            stash_fig_page()

    # %%

    post_to_pipeline_server((f'{working_subdir} / {output_dirpath.name}', None))
