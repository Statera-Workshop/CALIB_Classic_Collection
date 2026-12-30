"""Compare this collection with OpenCV, AllanTools and the AprilTag 3 library.   pip install -r requirements-check.txt"""
import sys

import cv2
import numpy as np

import lib_kit
from classic_kit import so3_exp


def hand_eye():
    from hand_eye_tsai import hand_eye
    rng, worst = np.random.default_rng(777), 0.0
    for _ in range(20):
        Rx, tx, Rw, tw = so3_exp(rng.normal(0, 0.8, 3)), rng.uniform(-0.1, 0.1, 3), so3_exp(rng.normal(0, 0.5, 3)), rng.uniform(-0.5, 0.5, 3)
        D = []
        for _k in range(12):
            R, t = so3_exp(rng.normal(0, 0.4, 3)), np.r_[rng.uniform(-0.2, 0.2, 2), rng.uniform(0.4, 0.8)]
            Rg = Rw @ R.T @ Rx.T
            D.append((Rg @ so3_exp(rng.normal(0, 3e-4, 3)), tw - Rw @ R.T @ t - Rg @ tx + rng.normal(0, 3e-4, 3), R, t))
        a = hand_eye(*zip(*D))[1]
        b = cv2.calibrateHandEye(*[list(x) for x in zip(*D)], method=cv2.CALIB_HAND_EYE_TSAI)[1].ravel()
        worst = max(worst, 1000 * np.linalg.norm(a - b))
    return worst, 0.5


def allan():
    import allantools
    from imu_allan_variance import allan_deviation
    x, m = np.random.default_rng(777).normal(0, 1, 50000), np.array([1, 3, 10, 50, 200, 1000, 5000])
    ref = allantools.oadev(x, rate=100.0, data_type="freq", taus=m * 0.01)[1]
    return np.abs(allan_deviation(x, 0.01, m) / ref - 1).max(), 1e-8


def tag():
    from pupil_apriltags import Detector
    from marker_apriltag import TAGS, detect_tags
    rng, det, d = np.random.default_rng(777), Detector(families="tag36h11"), []
    for _ in range(20):
        k = int(rng.integers(587))
        img = np.full((480, 640), 255, np.uint8)
        img[140:340, 220:420] = cv2.aruco.generateImageMarker(TAGS, k, 200)
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [640, 0], [640, 480], [0, 480]]), np.float32([[0, 0], [640, 0], [640, 480], [0, 480]] + rng.uniform(-60, 60, (4, 2))))
        img = cv2.GaussianBlur(cv2.warpPerspective(img, H, (640, 480), borderValue=255), (0, 0), 0.8)
        a, b = detect_tags(img), {r.tag_id: r.corners - 0.5 for r in det.detect(img)}   # AprilTag counts from the pixel edge, OpenCV from the pixel centre
        if k not in a or k not in b:
            return np.inf, 1.0
        d.append(np.linalg.norm(a[k][:, None] - b[k][None], axis=2).min(1).max())
    return max(d), 1.0


checks = [("imu_allan_variance", "allantools", "relative Allan deviation", allan), ("marker_apriltag", "pupil-apriltags", "corner position (px)", tag)]
if hasattr(cv2, "calibrateHandEye"):
    checks.insert(0, ("hand_eye_tsai", "opencv-contrib-python", "translation (mm)", hand_eye))
sys.exit(lib_kit.run(checks))
