"""
Structural Health Monitoring (SHM) by frequency shift method.

The simplest, most robust SHM technique compares the measured natural
frequencies of an instrumented structure against those of an as-designed
(healthy) numerical model. A drop in frequency f_n indicates a loss of
modal stiffness, which can be back-traced to a damage index per mode.

Frequency-shift damage index for mode n (Cawley-Adams 1979):

    D_n = 1 - (omega_damaged_n / omega_healthy_n)^2

D_n in [0, 1) -> stiffness drop (10% = mild, 30%+ = severe).
"""
from __future__ import annotations
import numpy as np
from typing import List, Dict
from scipy.signal import find_peaks

from ..utils.signal import SignalProcessor


class FrequencyIdentifier:
    """Pick up the dominant peaks of an FFT of a measured response."""

    @staticmethod
    def from_response(signal: np.ndarray, dt: float,
                      n_peaks: int = 5,
                      prominence_ratio: float = 0.05) -> np.ndarray:
        """
        Return the `n_peaks` most prominent natural-frequency candidates
        (Hz) of a measured displacement/acceleration time history.
        """
        signal = signal - np.mean(signal)
        freqs, amp = SignalProcessor.get_fft(signal, dt)
        # Skip the DC component
        amp_thresh = prominence_ratio * np.max(amp[1:])
        peaks, props = find_peaks(amp, prominence=amp_thresh)
        if peaks.size == 0:
            return np.array([])
        order = np.argsort(props["prominences"])[::-1]
        peaks = peaks[order][:n_peaks]
        return np.sort(freqs[peaks])


class DamageDetector:
    """
    Compare measured frequencies against a healthy baseline (from the model).

    A measured frequency vector m = [f_1, f_2, ...] is paired with the closest
    healthy frequency h = [f_1_h, f_2_h, ...]. The damage index per matched
    mode is:

        D_n = 1 - (m_n / h_n)^2
    """

    SEVERITY_THRESHOLDS = (0.05, 0.15, 0.30)   # mild, moderate, severe

    def __init__(self, healthy_frequencies_hz: np.ndarray,
                 alert_threshold: float = 0.05):
        self.healthy = np.asarray(healthy_frequencies_hz, dtype=float)
        self.alert = float(alert_threshold)

    def evaluate(self, measured_frequencies_hz: np.ndarray) -> Dict:
        meas = np.asarray(measured_frequencies_hz, dtype=float)
        # Pair each measured frequency with the closest healthy one (greedy)
        pairs = []
        used = set()
        for fm in meas:
            distances = np.abs(self.healthy - fm)
            for k in np.argsort(distances):
                if k not in used:
                    used.add(int(k))
                    pairs.append((float(fm), float(self.healthy[k]), int(k)))
                    break
        damages: List[Dict] = []
        worst_index = 0.0
        for fm, fh, idx in pairs:
            d = max(1.0 - (fm / fh) ** 2, 0.0)
            severity = self._severity(d)
            damages.append({
                "mode_id": idx + 1,
                "f_healthy_hz": fh,
                "f_measured_hz": fm,
                "damage_index": d,
                "severity": severity,
            })
            worst_index = max(worst_index, d)
        return {
            "per_mode": damages,
            "worst_damage_index": worst_index,
            "alert": worst_index > self.alert,
            "verdict": self._verdict(worst_index),
        }

    def _severity(self, d: float) -> str:
        if d < self.SEVERITY_THRESHOLDS[0]: return "healthy"
        if d < self.SEVERITY_THRESHOLDS[1]: return "mild"
        if d < self.SEVERITY_THRESHOLDS[2]: return "moderate"
        return "severe"

    def _verdict(self, d: float) -> str:
        if d < self.alert:
            return "OK - no significant frequency shift"
        if d < self.SEVERITY_THRESHOLDS[1]:
            return "Watch - mild stiffness loss detected"
        if d < self.SEVERITY_THRESHOLDS[2]:
            return "Inspect - moderate damage suspected"
        return "Critical - severe damage indicated, halt operations"
