"""Point pair features: pose of a known 3D object in a point cloud, without training."""
import numpy as np
from scipy.spatial import cKDTree

from classic_kit import outcome, so3_exp, so3_log

INFO = dict(
    type="algorithm", family="object and marker pose",
    name="Point pair features (PPF)", paper="Drost et al., Model globally, match locally: efficient and robust 3D object recognition, CVPR 2010",
    function="perception.pose_keypoint", nodes=["E05", "E11"], inputs="object model and scene, both points with normals", outputs="object pose, score",
    origin="new", limits="needs good normals and a shape with structure: flat or symmetric objects are ambiguous; one object per call")


def align_x(p, n):
    """Transform that moves p to the origin and turns its normal onto the x axis."""
    v, c = np.cross(n, [1.0, 0, 0]), n[0]
    s = np.linalg.norm(v)
    R = so3_exp(v / s * np.arctan2(s, c)) if s > 1e-9 else np.diag([np.sign(c), 1.0, np.sign(c)])
    return R, -R @ p


def rot_x(a):
    return so3_exp(np.array([a, 0, 0]))


class PPF:
    def __init__(self, P, N, step=0.05, angles=30):
        """step: distance bin as a share of the object diameter."""
        self.P, self.N, self.na = P, N, angles
        self.diameter = np.linalg.norm(P[:, None] - P[None], axis=2).max()
        self.ds, self.tree = step * self.diameter, cKDTree(P)
        self.local, self.table = [align_x(p, n) for p, n in zip(P, N)], {}
        for i in range(len(P)):
            j = np.delete(np.arange(len(P)), i)
            for k, m, a in zip(self.keys(P[i], N[i], P[j], N[j]), j, self.angle(self.local[i], P[j])):
                self.table.setdefault(k, []).append((i, a))
        self.table = {k: (np.array([x[0] for x in v]), np.array([x[1] for x in v])) for k, v in self.table.items()}

    def keys(self, p, n, Q, M):
        """Distance and three angles of the pairs (p, Q), as one number."""
        d = Q - p
        r = np.linalg.norm(d, axis=1) + 1e-12
        u, ang = d / r[:, None], lambda c: (np.arccos(np.clip(c, -1, 1)) / np.pi * (self.na / 2 - 1e-6)).astype(int)
        return ((r / self.ds).astype(int) * 1000003 + ang(u @ n) * 10007 + ang((u * M).sum(1)) * 101 + ang(M @ n)).tolist()

    @staticmethod
    def angle(T, Q):
        q = Q @ T[0].T + T[1]
        return np.arctan2(-q[:, 2], q[:, 1])

    def find(self, S, M, every=8, refine=10):
        """Best object pose (R, t) and the share of model points that lie on the scene."""
        tree, found = cKDTree(S), []
        for i in range(0, len(S), every):
            T = align_x(S[i], M[i])
            j = np.array([k for k in tree.query_ball_point(S[i], self.diameter) if k != i])
            if len(j) < 10:
                continue
            votes = np.zeros((len(self.P), self.na))
            for k, a in zip(self.keys(S[i], M[i], S[j], M[j]), self.angle(T, S[j])):
                if k in self.table:
                    m, b = self.table[k]
                    np.add.at(votes, (m, ((a - b) % (2 * np.pi) / (2 * np.pi) * self.na).astype(int) % self.na), 1)
            m, b = np.unravel_index(votes.argmax(), votes.shape)
            R = T[0].T @ rot_x(-(b + 0.5) * 2 * np.pi / self.na) @ self.local[m][0]
            found.append((votes[m, b], R, S[i] - R @ self.P[m]))
        found.sort(key=lambda f: -f[0])
        best = (np.eye(3), np.zeros(3), -1.0)
        for _, R, t in found[:refine]:
            R, t = self.icp(R, t, S, M, tree)
            s = self.score(R, t, tree, M)
            best = (R, t, s) if s > best[2] else best
        return best

    def score(self, R, t, tree, M):
        d, j = tree.query(self.P @ R.T + t)
        return float(((d < 0.03 * self.diameter) & (((self.N @ R.T) * M[j]).sum(1) > 0.8)).mean())

    def icp(self, R, t, S, M, tree, iters=20):
        """Point-to-plane refinement of the model on the scene."""
        for k in range(iters):
            q = self.P @ R.T + t
            d, j = tree.query(q)
            m = (d < self.diameter * max(0.03, 0.12 * 0.85 ** k)) & (((self.N @ R.T) * M[j]).sum(1) > 0.5)
            if m.sum() < 10:
                break
            n, c = M[j[m]], q[m].mean(0)
            J = np.c_[np.cross(q[m] - c, n), n]
            x = -np.linalg.solve(J.T @ J + 1e-9 * np.eye(6), J.T @ ((q[m] - S[j[m]]) * n).sum(1))
            D = so3_exp(x[:3])
            R, t = D @ R, D @ (t - c) + c + x[3:]
        return R, t


def boxes_surface(B, step):
    """Points and normals on the outer surface of a union of boxes (rows: lower corner, upper corner)."""
    P, N = [], []
    for b in B:
        for ax in range(3):
            o = [k for k in range(3) if k != ax]
            g = [np.arange(b[k] + step / 2, b[k + 3], step) for k in o]
            U, V = (x.ravel() for x in np.meshgrid(*g))
            for side in (0, 1):
                p, n = np.zeros((len(U), 3)), np.zeros((len(U), 3))
                p[:, o[0]], p[:, o[1]], p[:, ax], n[:, ax] = U, V, b[ax + 3 * side], 2 * side - 1
                q = p + 1e-6 * n                              # drop points covered by another box
                k = ~np.any([(q > c[:3]).all(1) & (q < c[3:]).all(1) for c in B], axis=0)
                P.append(p[k]), N.append(n[k])
    return np.vstack(P), np.vstack(N)


PART = np.array([[0, 0, 0, 0.12, 0.06, 0.02], [0, 0, 0.02, 0.03, 0.06, 0.09], [0.08, 0.02, 0.02, 0.12, 0.04, 0.05]])   # bracket (m)


def view(P, N, rng, noise=5e-4):
    """Points that face a camera at the origin, with measurement noise."""
    k = (P * N).sum(1) < -0.1 * np.linalg.norm(P, axis=1)
    return P[k] + rng.normal(0, noise, (k.sum(), 3)), N[k] + rng.normal(0, 0.05, (k.sum(), 3))


def check(seed, n=15):
    rng, a, b, et = np.random.default_rng(seed), 0, 0, []
    P, N = boxes_surface(PART, 0.01)
    model, c = PPF(P, N), P.mean(0)
    for _ in range(n):
        R, center = so3_exp(rng.normal(0, 1.5, 3)), np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(0.6, 0.9)])
        t = center - R @ c
        S, M = view(*(lambda q: (q[0] @ R.T + t, q[1] @ R.T))(boxes_surface(PART, 0.009)), rng)
        Q = [(S, M)]
        for _k in range(2):                                   # other boxes beside the part
            q, m = boxes_surface(np.r_[np.zeros(3), rng.uniform(0.04, 0.12, 3)][None], 0.012)
            Rk, o = so3_exp(rng.normal(0, 1.5, 3)), rng.uniform(0, 2 * np.pi)
            Q.append(view((q - q.mean(0)) @ Rk.T + center + 0.17 * np.array([np.cos(o), np.sin(o), 0]), m @ Rk.T, rng))
        A, B = (np.vstack(x) for x in zip(*Q))
        B /= np.linalg.norm(B, axis=1, keepdims=True)
        good = lambda R1, t1: np.linalg.norm(R1 @ c + t1 - center) < 0.01 and np.linalg.norm(so3_log(R1.T @ R)) < np.radians(5)
        R1, t1, _s = model.find(A, B)
        a += good(R1, t1)
        et.append(1000 * np.linalg.norm(R1 @ c + t1 - center))
        ax = [np.linalg.svd(x - x.mean(0), full_matrices=False)[2].T for x in (P, S)]           # even with the clutter removed
        R0 = ax[1] @ np.diag([1, 1, np.linalg.det(ax[1] @ ax[0])]) @ ax[0].T
        b += good(R0, S.mean(0) - R0 @ c)
    return outcome("poses within 1 cm and 5 deg", a / n, b / n, "higher",
                   notes=f"{n} simulated views of a bracket beside two boxes, median error {np.median(et):.1f} mm; reference: main axes of the "
                         "object points without clutter")
