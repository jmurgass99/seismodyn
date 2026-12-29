import numpy as np

class SeismicCode:
    @staticmethod
    def nsr10_spectrum(aa: float, av: float, fa: float, fv: float, i: float = 1.0, periods: np.ndarray = None):
        """
        Computes the Design Spectrum according to NSR-10 (Colombia).
        aa, av: Acceleration coefficients
        fa, fv: Site amplification factors
        i: Importance factor

        NSR-10 A.2.6.1: TC = 0.48·Av·Fv/(Aa·Fa), TL = 2.4·Fv, T0 = 0.1·Av·Fv/(Aa·Fa).
        The rising branch T < T0 (A.2.6-7) is only allowed by A.2.6.1.3 in dynamic
        analysis and for modes other than the fundamental one; for the fundamental
        mode or the equivalent static force use the plateau 2.5·Aa·Fa·I.
        """
        if periods is None:
            periods = np.linspace(0.01, 5.0, 500)
            
        sa = np.zeros(len(periods))
        
        tc = 0.48 * (av * fv) / (aa * fa)      # (A.2.6-2)
        tl = 2.4 * fv                          # (A.2.6-4)
        to = 0.1 * (av * fv) / (aa * fa)       # (A.2.6-6)
        
        for idx, t in enumerate(periods):
            if t < to:
                sa[idx] = 2.5 * aa * fa * i * (0.4 + 0.6 * t / to)
            elif t < tc:
                sa[idx] = 2.5 * aa * fa * i
            elif t < tl:
                sa[idx] = 1.2 * av * fv * i / t
            else:
                sa[idx] = 1.2 * av * fv * i * tl / (t**2)
                
        return periods, sa

    @staticmethod
    def ec8_elastic_spectrum(ag: float, soil: str = "B", spectrum_type: int = 1,
                             eta: float = 1.0, periods: np.ndarray = None):
        """
        Eurocode 8 (EN 1998-1) horizontal elastic response spectrum, in g.

        ag : design ground acceleration on type A ground (in g).
        soil : 'A', 'B', 'C', 'D', or 'E'.
        spectrum_type : 1 (Ms > 5.5) or 2 (Ms <= 5.5).
        eta : damping correction factor, sqrt(10/(5+xi%)) >= 0.55.
        """
        # Soil factor table (S, Tb, Tc, Td)
        type1 = {
            "A": (1.00, 0.15, 0.4, 2.0),
            "B": (1.20, 0.15, 0.5, 2.0),
            "C": (1.15, 0.20, 0.6, 2.0),
            "D": (1.35, 0.20, 0.8, 2.0),
            "E": (1.40, 0.15, 0.5, 2.0),
        }
        type2 = {
            "A": (1.00, 0.05, 0.25, 1.2),
            "B": (1.35, 0.05, 0.25, 1.2),
            "C": (1.50, 0.10, 0.25, 1.2),
            "D": (1.80, 0.10, 0.30, 1.2),
            "E": (1.60, 0.05, 0.25, 1.2),
        }
        table = type1 if spectrum_type == 1 else type2
        if soil not in table:
            raise ValueError(f"Unknown soil class {soil!r}.")
        S, Tb, Tc, Td = table[soil]
        if periods is None:
            periods = np.linspace(0.01, 5.0, 500)

        sa = np.zeros_like(periods, dtype=float)
        for idx, T in enumerate(periods):
            if T < Tb:
                sa[idx] = ag * S * (1 + (T / Tb) * (eta * 2.5 - 1))
            elif T < Tc:
                sa[idx] = ag * S * eta * 2.5
            elif T < Td:
                sa[idx] = ag * S * eta * 2.5 * (Tc / T)
            else:
                sa[idx] = ag * S * eta * 2.5 * (Tc * Td / T ** 2)
        return periods, sa

    @staticmethod
    def asce7_spectrum(sds: float, sd1: float, i: float = 1.0, periods: np.ndarray = None):
        """
        Computes the Design Spectrum according to ASCE 7-22.
        sds, sd1: Design spectral acceleration parameters
        """
        if periods is None:
            periods = np.linspace(0.01, 5.0, 500)
            
        sa = np.zeros(len(periods))
        
        ts = sd1 / sds
        to = 0.2 * ts
        
        for idx, t in enumerate(periods):
            if t < to:
                sa[idx] = sds * i * (0.4 + 0.6 * t / to)
            elif t < ts:
                sa[idx] = sds * i
            else:
                sa[idx] = sd1 * i / t
                
        return periods, sa
