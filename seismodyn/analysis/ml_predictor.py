"""
Machine-learning predictor for fast vulnerability screening (stub).

Given a population of buildings described by:
    [n_stories, T1, total_mass, base_shear_capacity, PGA]
this module exposes:
  - a feature extractor that turns a building/site into a feature vector,
  - a training helper that fits a regression on (features -> max_drift),
  - a fast predict() that estimates max drift in microseconds.

Out of the box we train on a small physics-based synthetic dataset so the
class is usable immediately; users can pass their own labelled dataset.
"""
from __future__ import annotations
import numpy as np
from typing import Dict, Optional


class DriftMLPredictor:
    FEATURE_NAMES = ("n_stories", "T1_s", "total_mass_t",
                     "base_shear_capacity_kN", "pga_g")

    def __init__(self):
        self._model = None
        self._scaler = None
        self.fitted = False

    # --------------- Feature engineering ---------------
    @staticmethod
    def features(
        n_stories: int,
        T1: float,
        total_mass: float,
        base_shear_capacity: float,
        pga: float,
        *,
        mass_unit: str = "kg",
        force_unit: str = "N",
    ) -> np.ndarray:
        """Build the 5-element feature vector ``[n_stories, T1_s, total_mass_t, Vb_cap_kN, pga_g]``.

        Parameters
        ----------
        n_stories : int
            Number of stories [-].
        T1 : float
            Fundamental period [s].
        total_mass : float
            Total seismic mass in ``mass_unit`` (default ``"kg"``; also accepts ``"t"``).
        base_shear_capacity : float
            Base shear capacity in ``force_unit`` (default ``"N"``; also accepts ``"kN"``).
        pga : float
            Peak ground acceleration [g].
        mass_unit : {"kg", "t"}, default "kg"
            Unit of ``total_mass``.
        force_unit : {"N", "kN"}, default "N"
            Unit of ``base_shear_capacity``.
        """
        if mass_unit == "kg":
            mass_t = float(total_mass) / 1e3
        elif mass_unit == "t":
            mass_t = float(total_mass)
        else:
            raise ValueError(
                f"mass_unit no soportada: {mass_unit!r}. Esperado 'kg' o 't'."
            )

        if force_unit == "N":
            vb_kN = float(base_shear_capacity) / 1e3
        elif force_unit == "kN":
            vb_kN = float(base_shear_capacity)
        else:
            raise ValueError(
                f"force_unit no soportada: {force_unit!r}. Esperado 'N' o 'kN'."
            )

        return np.array([n_stories, T1, mass_t, vb_kN, pga], dtype=float)

    # --------------- Synthetic training set ---------------
    @staticmethod
    def synthetic_dataset(n_samples: int = 800, seed: int = 0):
        """Generate (X, y) using a physics-inspired heuristic for max drift."""
        rng = np.random.default_rng(seed)
        n_stories = rng.integers(2, 16, size=n_samples)
        T1 = 0.07 * n_stories ** 0.9 * rng.uniform(0.7, 1.3, n_samples)
        m_total = n_stories * rng.uniform(100, 400, n_samples) * 1e3   # kg
        Vb_cap = rng.uniform(800, 6000, n_samples) * 1e3               # N
        pga = rng.uniform(0.05, 0.45, n_samples)                       # g
        # Pseudo-spectral acceleration shape with plateau at 1.0 g for T<0.6
        Sa = np.where(T1 < 0.6, 2.5 * pga,
                       2.5 * pga * 0.6 / np.maximum(T1, 0.1))
        # Demand vs capacity ratio drives drift
        ratio = (m_total * 9.81 * Sa) / Vb_cap
        drift = 0.002 + 0.012 * ratio + 0.001 * rng.normal(size=n_samples)
        X = np.column_stack([n_stories, T1, m_total / 1e3,
                             Vb_cap / 1e3, pga])
        y = np.clip(drift, 0.0005, 0.06)
        return X, y

    # --------------- Training ---------------
    def fit(self, X: Optional[np.ndarray] = None,
            y: Optional[np.ndarray] = None):
        try:
            from sklearn.ensemble import GradientBoostingRegressor
            from sklearn.preprocessing import StandardScaler
        except ImportError as e:
            raise ImportError("sklearn is required for ML predictor: " + str(e))
        if X is None or y is None:
            X, y = self.synthetic_dataset()
        self._scaler = StandardScaler().fit(X)
        Xs = self._scaler.transform(X)
        self._model = GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            random_state=0).fit(Xs, y)
        self.fitted = True
        return self

    # --------------- Inference ---------------
    def predict(
        self,
        n_stories: int,
        T1: float,
        total_mass: float,
        base_shear_capacity: float,
        pga: float,
        *,
        mass_unit: str = "kg",
        force_unit: str = "N",
    ) -> Dict:
        """Predict maximum interstory drift ratio.

        Parameters
        ----------
        total_mass : float
            Total seismic mass in ``mass_unit`` (default ``"kg"``; also accepts ``"t"``).
        base_shear_capacity : float
            Base shear capacity in ``force_unit`` (default ``"N"``; also accepts ``"kN"``).
        """
        if not self.fitted:
            self.fit()
        x = self.features(
            n_stories, T1, total_mass, base_shear_capacity, pga,
            mass_unit=mass_unit, force_unit=force_unit,
        ).reshape(1, -1)
        xs = self._scaler.transform(x)
        drift_pred = float(self._model.predict(xs)[0])
        return {
            "max_drift_pred": drift_pred,
            "category": ("low"  if drift_pred < 0.005 else
                         "moderate" if drift_pred < 0.012 else
                         "high"     if drift_pred < 0.020 else "extreme"),
            "exceeds_1pct_limit": drift_pred > 0.010,
            "input_units": {
                "T1": "s",
                "total_mass": mass_unit,
                "base_shear_capacity": force_unit,
                "pga": "g",
            },
        }

    def feature_importance(self) -> Dict[str, float]:
        if not self.fitted:
            self.fit()
        imps = self._model.feature_importances_
        return {name: float(v) for name, v in zip(self.FEATURE_NAMES, imps)}
