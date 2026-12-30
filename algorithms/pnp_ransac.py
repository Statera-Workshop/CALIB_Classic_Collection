"""Object pose from 3D-2D point pairs with wrong matches (PnP with RANSAC)."""
import cv2
import numpy as np

from classic_kit import outcome, so3_exp, so3_log

INFO = dict(
    type="algorithm", family="object and marker pose",
    name="PnP with RANSAC", paper="Lepetit et al., EPnP: an accurate O(n) solution to the PnP problem, IJCV 2009",
    function="perception.pose_keypoint", nodes=["E05", "E02"], inputs="object points, matched image points, camera matrix",
    outputs="object pose in the camera frame, inliers", origin="new (OpenCV solver)",
    limits="needs a known object model and four or more correct matches; flat objects far away have two possible tilts")


def object_pose(X, u, K, dist=None, px=3.0):
    """Returns R, t, inlier indices, or None."""
    X, u = np.float64(X), np.float64(u)
    ok, r, t, i = cv2.solvePnPRansac(X, u, K, dist, iterationsCount=500, reprojectionError=px, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or i is None or len(i) < 6:
        return None
    i = i.ravel()
    r, t = cv2.solvePnPRefineLM(X[i], u[i], K, dist, r, t)
    return cv2.Rodrigues(r)[0], t.ravel(), i


def check(seed, n=100, points=60, wrong=0.4):
    cv2.setRNGSeed(seed)
    rng, K, a, b, et = np.random.default_rng(seed), np.array([[900.0, 0, 640], [0, 900, 360], [0, 0, 1]]), 0, 0, []
    for _ in range(n):
        X = rng.uniform(-0.15, 0.15, (points, 3))
        R, t = so3_exp(rng.normal(0, 1, 3)), np.array([rng.uniform(-0.4, 0.4), rng.uniform(-0.2, 0.2), rng.uniform(0.8, 2)])
        p = X @ R.T + t
        u = p[:, :2] / p[:, 2:] * 900 + [640, 360] + rng.normal(0, 0.7, (points, 2))
        k = rng.random(points) < wrong
        u[k] = rng.uniform([0, 0], [1280, 720], (k.sum(), 2))
        good = lambda R1, t1: np.linalg.norm(t1 - t) < 0.02 and np.linalg.norm(so3_log(R1.T @ R)) < np.radians(3)
        s = object_pose(X, u, K)
        a += s is not None and good(*s[:2])
        et += [1000 * np.linalg.norm(s[1] - t)] if s else []
        _, r, t0 = cv2.solvePnP(X, u, K, None, flags=cv2.SOLVEPNP_EPNP)
        b += good(cv2.Rodrigues(r)[0], t0.ravel())
    return outcome("poses within 2 cm and 3 deg", a / n, b / n, "higher", ok=a > 0.9 * n,
                   notes=f"{n} simulated objects, {100 * wrong:.0f} % wrong matches, median error {np.median(et):.1f} mm; reference: PnP on all matches")
