"""Allan deviation: noise parameters of a gyro or accelerometer from a recording at rest."""
import numpy as np

from classic_kit import outcome

INFO = dict(
    type="algorithm", family="sensor calibration",
    name="IMU Allan variance", paper="IEEE Std 952, Specification format guide for single-axis fiber optic gyros, 1997",
    function="state_spatial.state_estimation", nodes=["E01"], inputs="signal of one axis at rest, sample time",
    outputs="white noise density, bias random walk", origin="CALIB_IMU_AllanVariance",
    limits="record for one hour or more at constant temperature; bias instability is not fitted")


def allan_deviation(signal, dt, m):
    """Overlapping Allan deviation for the cluster sizes m (samples)."""
    th = np.r_[0, np.cumsum(signal) * dt]
    return np.array([np.sqrt(np.mean((th[2 * k:] - 2 * th[k:-k] + th[:-2 * k]) ** 2) / 2) / (k * dt) for k in m])


def noise_parameters(signal, dt):
    """White noise N (unit/sqrt(Hz)) and bias random walk K (unit/s/sqrt(Hz)): sigma^2 = N^2 / tau + K^2 tau / 3."""
    m = np.unique(np.round(np.logspace(0, np.log10(len(signal) // 9), 60)).astype(int))
    tau, ad = m * dt, allan_deviation(signal, dt, m)
    s, *_ = np.linalg.lstsq(np.c_[1 / tau, tau / 3] / ad[:, None] ** 2, np.ones(len(tau)), rcond=None)
    return np.sqrt(np.maximum(s, 0))


def check(seed, sensors=20, dt=0.01, n=360000):
    rng, eN, eK, ref = np.random.default_rng(seed), [], [], []
    for _ in range(sensors):
        N, K = 10 ** rng.uniform(-4.2, -3.2), 10 ** rng.uniform(-5.2, -4.4)
        x = rng.normal(0, N / np.sqrt(dt), n) + np.cumsum(rng.normal(0, K * np.sqrt(dt), n)) + rng.normal(0, 0.01)
        Ne, Ke = noise_parameters(x, dt)
        eN.append(abs(Ne / N - 1)), eK.append(abs(Ke / K - 1)), ref.append(abs(x.std() * np.sqrt(dt) / N - 1))
    return outcome("relative error of the angle random walk", np.mean(eN), np.mean(ref),
                   notes=f"{sensors} simulated gyros, 1 h at 100 Hz, bias random walk error {np.mean(eK):.2f}; reference: plain standard deviation")
