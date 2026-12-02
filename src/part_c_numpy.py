import numpy as np

try:
    from numba import njit
except ImportError:
    njit = None


def sliding_windows(signal, window_size=128, step=32):
    """Create overlapping, read-only strided windows without copying the signal."""
    signal = np.asarray(signal, dtype=np.float64)
    if len(signal) < window_size:
        return np.empty((0, window_size))
    view = np.lib.stride_tricks.sliding_window_view(signal, window_size)[::step]
    return view


def sensor_transfer_outer(sensor_a, sensor_b):
    """Cross-sensor pairwise differences using a NumPy ufunc outer method."""
    return np.subtract.outer(np.asarray(sensor_a), np.asarray(sensor_b))


def window_features(signal, window_size=128, step=32):
    windows = sliding_windows(signal, window_size, step)
    if len(windows) == 0:
        return np.empty((0, 3))
    rms = np.sqrt(np.mean(windows ** 2, axis=1))
    peak = np.max(np.abs(windows), axis=1)
    energy = np.sum(np.abs(np.fft.rfft(windows, axis=1)) ** 2, axis=1)
    return np.column_stack((rms, peak, energy))


if njit is not None:
    @njit
    def fast_rms(values):
        return np.sqrt(np.mean(values * values))
else:
    def fast_rms(values):
        values = np.asarray(values)
        return np.sqrt(np.mean(values * values))
