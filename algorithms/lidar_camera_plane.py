"""LiDAR-camera extrinsic calibration from a flat board seen by both sensors."""
import numpy as np
from scipy.optimize import least_squares

from classic_kit import outcome, rpy_to_R, so3_exp, so3_log

INFO = dict(
    type="algorithm", family="sensor calibration",
    name="LiDAR-camera plane calibration", paper="Zhang & Pless, Extrinsic calibration of a camera and laser range finder, IROS 2004",
    function="state_spatial.sensor_alignment_fusion", nodes=["E02", "E03"], inputs="board plane in the camera and LiDAR points on the board, 5 or more views",
    outputs="LiDAR pose in the camera frame", origin="new", limits="the board points must be cut out first; needs boards with clearly different normals")


def fit_plane(p):
    """Normal and offset of n . x = d."""
    n = np.linalg.svd(p - p.mean(0), full_matrices=False)[2][2]
    return n, n @ p.mean(0)


def calibrate(planes, clouds):
    """planes: (n, d) in the camera frame, d > 0. clouds: LiDAR points on the same board. Returns R, t, RMS distance."""
    N = np.array([n for n, _ in planes])
    d = np.array([d for _, d in planes])
    F = [fit_plane(c) for c in clouds]
    M = np.array([n * np.sign(e) for n, e in F])              # both normals point away from their sensor
    e = np.abs([e for _, e in F])
    U, _, Vt = np.linalg.svd(N.T @ M)
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt       # rotation from the normals
    t = np.linalg.lstsq(N, d - e, rcond=None)[0]              # translation from the offsets
    cost = lambda x: np.concatenate([(c @ (so3_exp(x[:3]) @ R).T + x[3:]) @ n - k for (n, k), c in zip(planes, clouds)])
    s = least_squares(cost, np.r_[0, 0, 0, t], loss="soft_l1", f_scale=0.02)
    return so3_exp(s.x[:3]) @ R, s.x[3:], float(np.sqrt(np.mean(cost(s.x) ** 2)))


def check(seed, setups=20, views=12):
    rng, et, er, ref = np.random.default_rng(seed), [], [], []
    nominal = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0.0]])  # LiDAR x forward -> camera z forward
    for _ in range(setups):
        R, t = so3_exp(rng.normal(0, 0.03, 3)) @ nominal, rng.uniform(-0.15, 0.15, 3)
        planes, clouds = [], []
        while len(planes) < views:
            c = np.array([rng.uniform(-0.8, 0.8), rng.uniform(-0.4, 0.4), rng.uniform(2, 4)])
            B = rpy_to_R(*rng.uniform(-0.7, 0.7, 2), rng.uniform(-3, 3))
            p = c + rng.uniform(-0.4, 0.4, (300, 2)) @ B[:, :2].T
            q = (p - t) @ R                                   # the same points in the LiDAR frame
            clouds.append(q * (1 + rng.normal(0, 0.015, len(q)) / np.linalg.norm(q, axis=1))[:, None])
            n = so3_exp(rng.normal(0, np.radians(0.15), 3)) @ B[:, 2]
            k = n @ c + rng.normal(0, 0.002)
            planes.append((n * np.sign(k), abs(k)))
        Re, te, _r = calibrate(planes, clouds)
        et.append(1000 * np.linalg.norm(te - t)), er.append(np.degrees(np.linalg.norm(so3_log(Re.T @ R)))), ref.append(1000 * np.linalg.norm(t))
    return outcome("translation error (mm)", np.mean(et), np.mean(ref), ok=np.mean(er) < 0.5,
                   notes=f"{setups} simulated set-ups with {views} board views, 15 mm range noise, rotation error {np.mean(er):.2f} deg; "
                         "reference: both sensors at the same point")
