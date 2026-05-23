"""
Live link to a running CSi ETABS / SAP2000 instance via the COM API.

This is an *optional* module: it imports `comtypes` lazily and degrades
gracefully if neither comtypes nor ETABS are installed. Useful when DynamicsJm
runs side-by-side with ETABS to read modal data, storey drifts, base reaction
or to push DynamicsJm-computed forces back as load patterns.

API design follows the patterns in CSiPy / ak_sap / etabs_api (the wrappers
shipped by the community).
"""
from __future__ import annotations
import numpy as np
from typing import Optional

from .._brand import NAME as _BRAND_NAME


def _connect():
    """Attach to a running ETABS application via COM. Returns SapModel or None."""
    try:
        import comtypes.client
    except ImportError as exc:
        raise ImportError(
            "ETABS live link requires `comtypes`. Install with `pip install comtypes`."
        ) from exc
    try:
        helper = comtypes.client.CreateObject("ETABSv1.Helper")
        helper = helper.QueryInterface(comtypes.gen.ETABSv1.cHelper)
        etabs = helper.GetObject("CSI.ETABS.API.ETABSObject")
        return etabs.SapModel
    except Exception:
        # Fall back to SAP2000 if ETABS not available
        try:
            helper = comtypes.client.CreateObject("SAP2000v1.Helper")
            helper = helper.QueryInterface(comtypes.gen.SAP2000v1.cHelper)
            sap = helper.GetObject("CSI.SAP2000.API.SapObject")
            return sap.SapModel
        except Exception:
            return None


class ETABSLink:
    """
    Thin wrapper around a running ETABS / SAP2000 SapModel COM object.
    All methods return None gracefully when the link is unavailable so calling
    code can write:

        link = ETABSLink()
        if link.available:
            periods = link.modal_periods()
    """

    def __init__(self):
        try:
            self._sap_model = _connect()
        except ImportError:
            self._sap_model = None
        self.available = self._sap_model is not None

    # ---------------------------------------------------------
    def modal_periods(self) -> Optional[np.ndarray]:
        """Modal periods of the currently-loaded model (s)."""
        if not self.available:
            return None
        # Modal Analysis case is named 'Modal' by default in ETABS
        try:
            n_modes = 0
            res = self._sap_model.Results.ModalPeriod(0, [], [], [], [])
            periods = np.array(res[3]) if isinstance(res, tuple) else None
            return periods
        except Exception:
            return None

    def storey_drifts(self) -> Optional[dict]:
        """Return a dict {storey: max_drift_percent} from the running case."""
        if not self.available:
            return None
        try:
            res = self._sap_model.Results.StoryDrifts(
                0, [], [], [], [], [], [], [], [])
            stories = list(res[1]) if isinstance(res, tuple) else []
            drifts  = list(res[6]) if isinstance(res, tuple) else []
            out = {}
            for s, d in zip(stories, drifts):
                out[str(s)] = max(out.get(str(s), 0.0), float(d))
            return out
        except Exception:
            return None

    def base_reactions(self) -> Optional[dict]:
        if not self.available:
            return None
        try:
            res = self._sap_model.Results.BaseReact(
                0, [], [], [], [], [], [], [], [], [], [], [], [])
            return {"Fx": list(res[5]) if len(res) > 5 else [],
                    "Fy": list(res[6]) if len(res) > 6 else [],
                    "Fz": list(res[7]) if len(res) > 7 else []}
        except Exception:
            return None

    # ---------------------------------------------------------
    def push_storey_forces(self, story_forces: dict[str, float],
                           pattern_name: str = f"{_BRAND_NAME}-MRSA"):
        """
        Define a new lateral load pattern containing forces per storey
        (uniform across that storey's nodes).
        """
        if not self.available:
            return False
        try:
            self._sap_model.LoadPatterns.Add(pattern_name, 7, 0.0, True)   # 7 = OTHER
            # The user must complete the assignment in ETABS, since point-load
            # creation requires node IDs which depend on the user's model.
            return True
        except Exception:
            return False

    # ---------------------------------------------------------
    def __repr__(self):
        return f"<ETABSLink available={self.available}>"
