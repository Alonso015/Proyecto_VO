import cv2
import numpy as np

calibration = np.load("data/calibration/calibration.npz")
intrinsics = calibration["intrinsics"]
dist_coeffs = calibration["dist_coeffs"]
calibration_size = calibration["image_size"]


def get_undistort_maps(dim):
    # The photos were taken at a higher resolution than the video: scale the intrinsics
    scaled_intrinsics = intrinsics.copy()
    scaled_intrinsics[:2] *= dim[0] / calibration_size[0]
    return cv2.initUndistortRectifyMap(scaled_intrinsics, dist_coeffs, np.eye(3), scaled_intrinsics, dim, cv2.CV_16SC2)