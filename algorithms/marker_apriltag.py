"""AprilTag 36h11 detection and marker pose."""
import cv2
import numpy as np

from bench import H, W, Camera
from classic_kit import outcome, so3_exp

INFO = dict(
    type="algorithm", family="object and marker pose",
    name="AprilTag", paper="Olson, AprilTag: a robust and flexible visual fiducial system, ICRA 2011",
    function="state_spatial.sensor_alignment_fusion", nodes=["E02", "E05"], inputs="grey image, camera matrix, marker edge length",
    outputs="marker id, corners, pose in the camera frame", origin="CALIB_Marker_AprilTag (AprilTag 3 library); here the OpenCV ArUco detector",
    limits="a flat marker seen from the front has two possible tilts; small or steep markers are missed")

TAGS = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)


def detect_tags(img):
    """{id: 4 corners in px}"""
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    c, i, _ = cv2.aruco.ArucoDetector(TAGS, p).detectMarkers(img)
    return {} if i is None else {int(k): v.reshape(4, 2) for k, v in zip(i.ravel(), c)}


def tag_pose(corners, K, dist, size):
    """R, t of the marker (x right, y down, z into the marker when seen from the front)."""
    s = size / 2
    X = np.float32([[-s, -s, 0], [s, -s, 0], [s, s, 0], [-s, s, 0]])
    _, r, t = cv2.solvePnP(X, np.float32(corners), K, dist)
    return cv2.Rodrigues(r)[0], t.ravel()


def check(seed, n=60, size=0.16):
    rng, hit, wrong, err = np.random.default_rng(seed), 0, 0, []
    K = np.array([[1000.0, 0, W / 2 - 0.5], [0, 1000.0, H / 2 - 0.5], [0, 0, 1]])
    cam, px = Camera(K, np.zeros(5)), 8 * 24
    for _ in range(n):
        ax = rng.normal(0, 1, 2)
        R = so3_exp(np.r_[ax / np.linalg.norm(ax) * np.radians(rng.uniform(0, 65)), 0]) @ so3_exp(np.array([0, 0, rng.uniform(-np.pi, np.pi)]))
        z, k = rng.uniform(0.5, 6.0), int(rng.integers(587))
        t = np.array([rng.uniform(-0.4, 0.4) * z, rng.uniform(-0.2, 0.2) * z, z])
        tex = np.full((px + 48, px + 48), 255, np.uint8)
        tex[24:-24, 24:-24] = cv2.aruco.generateImageMarker(TAGS, k, px)
        tex = (127 + (tex.astype(float) - 127) * rng.uniform(0.4, 1.0)).astype(np.uint8)
        off = np.array([size / 2 + 24 * size / px] * 2 + [0.0])
        D = detect_tags(cam.render(tex, px / size, R, t - R @ off, rng, rng.uniform(0.4, 1.8), rng.uniform(1, 10)))
        wrong += len(D) - (k in D)
        if k in D:
            hit += 1
            err.append(np.linalg.norm(tag_pose(D[k], K, None, size)[1] - t) / z)
    return outcome("detection rate with the correct id", hit / n, 1 / 587, "higher", ok=wrong <= 0.01 * n and hit > 0,
                   notes=f"{n} rendered markers at 0.5-6 m, up to 65 deg tilt, {wrong} wrong ids, median position error "
                         f"{100 * np.median(err):.1f} % of the distance; reference: guessing among 587 ids")
