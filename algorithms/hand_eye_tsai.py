"""Hand-eye calibration after Tsai and Lenz: pose of a camera on the robot flange."""
import cv2
import numpy as np

from bench import Camera, board, corners3d, detect, look_pose, rand_cam
from classic_kit import outcome, skew, so3_exp, so3_log

INFO = dict(
    type="algorithm", family="sensor calibration",
    name="Hand-eye calibration (Tsai-Lenz)", paper="Tsai & Lenz, A new technique for fully autonomous and efficient 3D robotics hand/eye calibration, 1989",
    function="state_spatial.sensor_alignment_fusion", nodes=["E05", "E13"], inputs="flange poses in the base, target poses in the camera",
    outputs="camera pose in the flange frame", origin="CALIB_HandEye_TsaiLenz (OpenCV), rewritten in numpy",
    limits="needs rotations about at least two different axes; rotation error goes into the translation")


def hand_eye(Rg, tg, Rc, tc):
    """Solve A X = X B over all pose pairs. Rg, tg: flange in base; Rc, tc: target in camera."""
    n, S, b, pairs = len(Rg), [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            A, B = Rg[j].T @ Rg[i], Rc[j] @ Rc[i].T
            wa, wb = so3_log(A), so3_log(B)
            a = np.linalg.norm(wa)
            if a < 0.1 or a > 3.0:                            # too small or too close to half a turn
                continue
            Pa, Pb = (2 * np.sin(np.linalg.norm(w) / 2) * w / np.linalg.norm(w) for w in (wa, wb))
            S.append(skew(Pa + Pb)), b.append(Pb - Pa)
            pairs.append((A, Rg[j].T @ (tg[i] - tg[j]), tc[j] - B @ tc[i]))
    p = np.linalg.lstsq(np.vstack(S), np.concatenate(b), rcond=None)[0]
    P = 2 * p / np.sqrt(1 + p @ p)
    R = (1 - P @ P / 2) * np.eye(3) + (np.outer(P, P) + np.sqrt(4 - P @ P) * skew(P)) / 2
    M, r = np.vstack([A - np.eye(3) for A, _, _ in pairs]), np.concatenate([R @ tb - ta for _, ta, tb in pairs])
    return R, np.linalg.lstsq(M, r, rcond=None)[0]


def check(seed, setups=6):
    rng, (tex, sc), X, et, er = np.random.default_rng(seed), board(), corners3d().astype(np.float32), [], []
    for i in range(setups):
        if i % 3 == 0:
            K, dist = rand_cam(rng)
            cam = Camera(K, dist)
        Rx, tx = so3_exp(rng.normal(0, 0.8, 3)), rng.uniform(-0.1, 0.1, 3)      # true camera pose in the flange frame
        Rw, tw, z = so3_exp(rng.normal(0, 0.5, 3)), rng.uniform(-0.5, 0.5, 3), K[0, 0] / 1100
        data = []
        for _ in range(15):
            R, t = look_pose(rng, K, 0.4 * z, 0.75 * z, 45)
            c = detect(cam.render(tex, sc, R, t, rng))
            if c is None:
                continue
            _, rv, tv = cv2.solvePnP(X, c, K, dist)
            Rg = Rw @ R.T @ Rx.T
            tg = tw - Rw @ R.T @ t - Rg @ tx
            data.append((Rg @ so3_exp(rng.normal(0, np.radians(0.02), 3)), tg + rng.normal(0, 3e-4, 3), cv2.Rodrigues(rv)[0], tv.ravel()))
        Re, te = hand_eye(*zip(*data))
        et.append(1000 * np.linalg.norm(te - tx)), er.append(np.degrees(np.linalg.norm(so3_log(Re.T @ Rx))))
    return outcome("translation error (mm)", np.mean(et), 20.0, ok=np.mean(er) < 3,
                   notes=f"{setups} simulated set-ups with 15 rendered views, rotation error {np.mean(er):.3f} deg; reference: "
                         "mounting guess, 20 mm off")
