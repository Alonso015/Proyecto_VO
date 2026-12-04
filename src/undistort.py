import cv2
import numpy as np

calibration = np.load("data/calibration/calibration.npz")
intrinsics = calibration["intrinsics"]
dist_coeffs = calibration["dist_coeffs"]
calibration_size = calibration["image_size"]


def get_undistort_maps(dim):
    """Calcula los mapas para corregir la distorsión a la resolución indicada."""
    # Las fotos tienen más resolución que el vídeo; adapta los parámetros internos al tamaño de trabajo.
    scaled_intrinsics = intrinsics.copy()
    scaled_intrinsics[:2] *= dim[0] / calibration_size[0]
    return cv2.initUndistortRectifyMap(scaled_intrinsics, dist_coeffs, np.eye(3), scaled_intrinsics, dim, cv2.CV_16SC2)