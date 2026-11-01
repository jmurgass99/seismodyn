import numpy as np
from scipy.fft import fft, fftfreq
from scipy.signal import butter, filtfilt


class SignalProcessor:
    @staticmethod
    def get_fft(signal: np.ndarray, dt: float):
        """
        Computes FFT of a signal.
        Returns:
            freqs: Frequencies (Hz)
            amplitude: Magnitude of FFT
        """
        n = len(signal)
        yf = fft(signal)
        xf = fftfreq(n, dt)[:n // 2]

        amplitude = 2.0 / n * np.abs(yf[0:n // 2])
        return xf, amplitude

    @staticmethod
    def apply_butterworth_filter(
        signal: np.ndarray,
        dt: float,
        low_cut: float = None,
        high_cut: float = None,
        order: int = 4,
    ):
        """
        Applies a Butterworth filter (bandpass, lowpass, or highpass).
        """
        nyquist = 0.5 / dt

        if low_cut and high_cut:
            b, a = butter(order, [low_cut / nyquist, high_cut / nyquist], btype="band")
        elif low_cut:
            b, a = butter(order, low_cut / nyquist, btype="high")
        elif high_cut:
            b, a = butter(order, high_cut / nyquist, btype="low")
        else:
            return signal

        return filtfilt(b, a, signal)

    @staticmethod
    def baseline_correction(
        signal: np.ndarray,
        velocity_detrend: bool = False,
        dt: float = 0.01,
    ) -> np.ndarray:
        """
        Removes mean and linear trend from acceleration signal.
        If velocity_detrend=True, also fits a quadratic acceleration correction
        so that the integrated velocity has zero linear drift and zero end residual.
        """
        signal = np.asarray(signal, dtype=float)
        signal = signal - np.mean(signal)
        x = np.arange(len(signal), dtype=float)
        p = np.polyfit(x, signal, 1)
        signal = signal - (p[0] * x + p[1])

        if velocity_detrend and len(signal) >= 3:
            t = x * dt
            vel = np.zeros_like(signal)
            vel[1:] = np.cumsum(0.5 * (signal[:-1] + signal[1:]) * dt)
            # Fit quadratic polynomial to velocity v(t) ≈ c2*t^2 + c1*t + c0
            # Its time derivative 2*c2*t + c1 subtracted from acceleration removes velocity trend
            c2, c1, _ = np.polyfit(t, vel, 2)
            signal = signal - (2.0 * c2 * t + c1)
        return signal
