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
        # Compute FFT
        yf = fft(signal)
        xf = fftfreq(n, dt)[:n//2]
        
        amplitude = 2.0/n * np.abs(yf[0:n//2])
        return xf, amplitude

    @staticmethod
    def apply_butterworth_filter(signal: np.ndarray, dt: float, low_cut: float = None, high_cut: float = None, order: int = 4):
        """
        Applies a Butterworth filter (bandpass, lowpass, or highpass).
        """
        nyquist = 0.5 / dt
        
        if low_cut and high_cut:
            # Bandpass
            b, a = butter(order, [low_cut / nyquist, high_cut / nyquist], btype='band')
        elif low_cut:
            # Highpass
            b, a = butter(order, low_cut / nyquist, btype='high')
        elif high_cut:
            # Lowpass
            b, a = butter(order, high_cut / nyquist, btype='low')
        else:
            return signal
            
        return filtfilt(b, a, signal)

    @staticmethod
    def baseline_correction(signal: np.ndarray):
        """
        Removes mean and linear trend from signal.
        """
        # Remove mean
        signal = signal - np.mean(signal)
        # Remove linear trend
        x = np.arange(len(signal))
        p = np.polyfit(x, signal, 1)
        signal = signal - (p[0] * x + p[1])
        return signal
