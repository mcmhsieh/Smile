"""
Camera functions used by the processing pipeline for
https://github.com/mcmhsieh/Smile

SPDX-FileCopyrightText: 2026 Mark Hsieh
SPDX-License-Identifier: MIT
"""

import json

import numpy as np
import cv2


def get_camera_parameters(make_model, image_size):
    assert (make_model, image_size) in [(('YPC', 'TX806-XRH-401'), (1280, 720)),
                                        (('MoLink Technology', 'iTiMO-0877'), (480, 640))]

    if make_model == ('YPC', 'TX806-XRH-401'):
        # u = fx*X/Z + cx, v = fy*Y/Z + cy
        # at Z~10mm, the 360px height of the view is ~10mm,
        # i.e. 360 = fy * 10 / 10
        # so, the angle of view is ~83° horizontally and ~53° degrees vertically (2 * arctan([320, 180] / 360))
        assert image_size[0] % 2 == 0 and image_size[1] % 2 == 0
        resized_image_size = image_size[0] // 2, image_size[1] // 2
        w, h = resized_image_size
        camera_matrix = np.array([[360, 0,   (w - 1) / 2],
                                  [0,   360, (h - 1) / 2],
                                  [0,   0,   1]], dtype=np.float32)
        undistort_map = None
        illumination_ratio = None
    else:
        # u = fx*X/Z + cx, v = fy*Y/Z + cy
        # at Z~15mm, the 480px width of the view ~23mm
        # i.e. 480 = fx * 23 / 15
        # so, the angle of view is ~75° horizontally and ~91° degrees vertically (2 * arctan([240, 320] / 315))
        resized_image_size = image_size
        w, h = resized_image_size
        camera_matrix = np.array([[315, 0,   (w - 1) / 2],
                                  [0,   315, (h - 1) / 2],
                                  [0,   0,   1]], dtype=np.float32)

        undistort_params_json = """{"cameraMatrix": [[315.0, 0.0, 274.23481258710376], [0.0, 315.0, 297.55316870900424], [0.0, 0.0, 1.0]],
                                    "distCoeffs": [[0.03504473236937664, 0.18387314261095278, 0.0, 0.0, 0.013485540082224235, -0.007180951148317086, 0.20023798541961774, 0.017328421521990087, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                                    "newCameraMatrix": [[321.2154556105719, 0.0, 274.2346478179097], [0.0, 321.2154556105719, 297.21078826487064], [0.0, 0.0, 1.0]],
                                    "size": [480, 640]}"""
        undistort_params = {key: np.array(value) for key, value in json.loads(undistort_params_json).items()}
        # https://docs.opencv.org/4.10.0/d9/d0c/group__calib3d.html#ga7dfb72c9cf9780a347fbe3d1c47e5d5a
        # R: Optional rectification transformation in the object space (3x3 matrix).
        #    R1 or R2, computed by #stereoRectify can be passed here.
        #    If the matrix is empty, the identity transformation is assumed.
        #    In #initUndistortRectifyMap R assumed to be an identity matrix.
        undistort_map, _ = cv2.initUndistortRectifyMap(**undistort_params, R=None, m1type=cv2.CV_32FC2)

        cxy = np.array([244.47356419, 319.6843304])
        yfg, xfg = np.mgrid[:h, :w]
        illumination_ratio = (np.sum(np.power((np.stack([xfg, yfg], axis=-1) - cxy) / np.diag(camera_matrix)[:2], 2), axis=-1) + 1)

    return resized_image_size, camera_matrix, undistort_map, illumination_ratio

def geometric_intrinsic(image_array_intrinsic):
    # This function transforms an image array camera intrinsic matrix to a geometric camera intrinsic matrix
    # for use with Open3D or other libraries which assume geometric image coordinates.

    # The image array camera intrinsic matrix transforms object point coordinates to image array indices
    # which range from 0 to width-1 and 0 to height-1. Image edges and corners are located at coordinates
    # bounded by -0.5, width-0.5, and height-0.5.
    # The geometric camera intrinsic matrix transforms object point coordinates to geometric image coordinates
    # where the image edges and corners are located at coordinates bounded by 0, width, and height.
    # Centres of pixels of the image array are located at coordinates ranging from 0.5 to width-0.5 and 0.5 to height-0.5.
    # The mapping between the transforms is a [0.5, 0.5] translation.

    # The processing pipeline primarily uses the image array camera intrinsic matrix so that pixel grid coordinates align
    # with array indices, which can directly be used with interpolation and sampling functions such as cv2.remap()
    # as well as other OpenCV functions which generally follow the image array indexing convention (i.e. top left corner of
    # image at [-0.5, -0.5] and centre of top left pixel at [0, 0]).

    # OpenCV does not have universal documentation on this convention, but equations are documented for some individual functions:
    #   getDefaultNewCameraMatrix() https://docs.opencv.org/4.10.0/d9/d0c/group__calib3d.html#ga744529385e88ef7bc841cbe04b35bfbf
    #   getRectSubPix() https://docs.opencv.org/4.10.0/da/d54/group__imgproc__transform.html#ga77576d06075c1a4b6ba1a608850cd614
    # Instances where source code follow this convention:
    #   cvGetOptimalNewCameraMatrix() https://github.com/opencv/opencv/blob/4.10.0/modules/calib3d/src/calibration.cpp#L2895
    #   cvInitIntrinsicParams2D() used by cv::initCameraMatrix2D() https://github.com/opencv/opencv/blob/4.10.0/modules/calib3d/src/calibration.cpp#L1400
    # Issues which discuss this convention:
    #   Absent documentation for sub-pixel coordinate system https://github.com/opencv/opencv/issues/10130
    #   cv2.pyrDown breaks the symmetry and shifts the data to the bottomright corner https://github.com/opencv/opencv/issues/25128
    #   warpAffine: correct coordinate system, documentation and incorrect usage https://github.com/opencv/opencv/issues/11784
    # Technical articles:
    #   most OpenCV functions use the "integer centers" convention https://ppwwyyxx.com/blog/2021/Where-are-Pixels/#Choices-of-Origin
    # Some OpenCV functions are agnostic of convention, provided consistent image coordinate and camera intrinsic arguments
    # are provided as input, for example:
    #   cv2.findEssentialMat()
    #   cv2.solvePnPRansac()
    #   cv2.recoverPose()
    #   cv2.triangulatePoints()

    return image_array_intrinsic + np.array([[0, 0, 0.5],
                                             [0, 0, 0.5],
                                             [0, 0, 0]],
                                            dtype=image_array_intrinsic.dtype)
