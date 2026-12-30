"""Rendered cameras and calibration targets used by the checks of this collection (not an algorithm)."""
import cv2
import numpy as np

from classic_kit import so3_exp

W, H = 1280, 720


class Camera:
    """Renders a textured plane through a pinhole camera with lens distortion (2 x 2 supersampling)."""
    SS = 2

    def __init__(self, K, dist):
        self.K, self.dist = K, dist
        s = self.SS
        u, v = np.meshgrid((np.arange(W * s) + 0.5) / s - 0.5, (np.arange(H * s) + 0.5) / s - 0.5)
        xd = np.stack([(u.ravel() - K[0, 2]) / K[0, 0], (v.ravel() - K[1, 2]) / K[1, 1]], 1)
        k1, k2, p1, p2, k3 = dist
        q = xd.copy()
        for _ in range(40):  # fixed-point inverse distortion
            x, y = q.T
            r2 = x * x + y * y
            tg = np.stack([2 * p1 * x * y + p2 * (r2 + 2 * x * x), p1 * (r2 + 2 * y * y) + 2 * p2 * x * y], 1)
            q = (xd - tg) / (1 + r2 * (k1 + r2 * (k2 + r2 * k3)))[:, None]
        self.ray = np.c_[q, np.ones(len(q))]

    def render(self, tex, scale, R, t, rng, blur=0.6, noise=3.0, bg=110):
        """tex: uint8 image; texel (i, j) centre lies at ((j + .5) / scale, (i + .5) / scale) on the plane z = 0."""
        n, o = R[:, 2], t
        den = self.ray @ n
        lam = (o @ n) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        P = (self.ray * lam[:, None] - o) @ R[:, :2]
        P[lam <= 0] = -1e6
        P = np.clip(P * scale - 0.5, -1e4, 1e4)
        m = P.astype(np.float32).reshape(H * self.SS, W * self.SS, 2)
        im = cv2.remap(tex, m, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
        im = cv2.GaussianBlur(im, (0, 0), blur) + rng.normal(0, noise, (H, W)).astype(np.float32)
        return np.clip(im, 0, 255).astype(np.uint8)


NX, NY, SQ = 9, 6, 0.03  # inner corners, square size (m)


def board():
    px = 40
    b = np.indices((NY + 3, NX + 3)).sum(0) % 2 * 215 + 20
    b[[0, -1], :], b[:, [0, -1]] = 235, 235  # white margin
    return np.kron(b, np.ones((px, px))).astype(np.uint8), px / SQ


def corners3d():
    g = np.mgrid[0:NX, 0:NY].T.reshape(-1, 2)
    return np.c_[(g + 2) * SQ, np.zeros(NX * NY)]


def look_pose(rng, K, dmin=0.45, dmax=0.8, tilt=40):
    """Board pose in the camera frame with every inner corner inside the image."""
    X = corners3d()
    c = X.mean(0)
    while True:
        ax = rng.normal(0, 1, 2)
        R = so3_exp(np.r_[ax / np.linalg.norm(ax) * np.radians(rng.uniform(5, tilt)), 0]) @ \
            so3_exp(np.array([0, 0, rng.uniform(-0.5, 0.5)]))
        z = rng.uniform(dmin, dmax)
        t = np.array([rng.uniform(-0.35, 0.35) * z * W / K[0, 0], rng.uniform(-0.35, 0.35) * z * H / K[1, 1], z]) - R @ c
        P = X @ R.T + t
        u = P[:, :2] / P[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]
        if (u > 45).all() and (u < [W - 45, H - 45]).all():
            return R, t


def detect(im, K=None, dist=None):
    ok, c = cv2.findChessboardCornersSB(im, (NX, NY), flags=cv2.CALIB_CB_ACCURACY)
    if not ok:
        return None
    c = c.reshape(-1, 2)
    if c[-1] @ [1, 1] < c[0] @ [1, 1] and abs(c[-1, 0] - c[0, 0]) + abs(c[-1, 1] - c[0, 1]) > 0:
        c = c[::-1]  # 180 deg symmetric board
    return c.astype(np.float32)


def rand_cam(rng):
    f = rng.uniform(700, 1500)
    K = np.array([[f, 0, W / 2 + rng.uniform(-25, 25)], [0, f * rng.uniform(0.99, 1.01), H / 2 + rng.uniform(-25, 25)],
                  [0, 0, 1]])
    return K, np.array([rng.uniform(-0.25, 0.05), rng.uniform(-0.05, 0.1), *rng.uniform(-1e-3, 1e-3, 2), 0.0])
