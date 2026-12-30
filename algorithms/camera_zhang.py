"""Camera calibration from several views of a flat checkerboard."""
import cv2
import numpy as np

from bench import H, W, Camera, board, corners3d, detect, look_pose, rand_cam
from classic_kit import outcome

INFO = dict(
    type="algorithm", family="sensor calibration",
    name="Camera calibration (Zhang)", paper="Zhang, A flexible new technique for camera calibration, IEEE TPAMI 2000",
    function="state_spatial.sensor_alignment_fusion", nodes=["E02", "E03", "E05"], inputs="board corners (3D) and image corners of 10-20 views",
    outputs="camera matrix, 5 distortion coefficients, reprojection error", origin="CALIB_Camera_Zhang (OpenCV)",
    limits="pinhole model: use a fisheye model for very wide lenses; views must differ in tilt and cover the image corners")


def calibrate(board_points, views, size):
    """Returns (K, distortion, RMS reprojection error in px)."""
    X = np.float32(board_points)
    e, K, d, _, _ = cv2.calibrateCamera([X] * len(views), [np.float32(v) for v in views], size, None, None)
    return K, d, e


def check(seed, cameras=3):
    rng, (tex, sc), X, e, ref, held = np.random.default_rng(seed), board(), corners3d().astype(np.float32), [], [], []
    for _ in range(cameras):
        K, dist = rand_cam(rng)
        cam, views, z = Camera(K, dist), [], K[0, 0] / 1100
        for _k in range(20):
            c = detect(cam.render(tex, sc, *look_pose(rng, K, 0.4 * z, 0.75 * z), rng))
            if c is not None:
                views.append(c)
        Ke, de, _r = calibrate(X, views[:15], (W, H))
        for c in views[15:]:                                  # views that were not used for the calibration
            _, r, t = cv2.solvePnP(X, c, Ke, de)
            held.append(np.sqrt(np.mean(np.sum((cv2.projectPoints(X, r, t, Ke, de)[0].reshape(-1, 2) - c) ** 2, 1))))
        e.append(100 * np.mean([abs(Ke[0, 0] / K[0, 0] - 1), abs(Ke[1, 1] / K[1, 1] - 1)]))
        ref.append(100 * np.mean([abs(W / K[0, 0] - 1), abs(W / K[1, 1] - 1)]))
    return outcome("focal length error (%)", np.mean(e), np.mean(ref), ok=np.mean(held) < 1,
                   notes=f"{cameras} simulated cameras, 15 rendered views each, error on held-out views {np.mean(held):.3f} px; "
                         "reference: focal length = image width")
