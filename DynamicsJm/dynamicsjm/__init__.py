import numpy as np

from ._brand import NAME as _BRAND_NAME

class Config:
    def __init__(self):
        self.mode = "standard" # standard, review, teaching, technical_review, exploration
        self.profile = None

    def set_mode(self, mode: str):
        valid_modes = ["standard", "review", "teaching", "technical_review", "exploration"]
        if mode in valid_modes:
            self.mode = mode
            print(f"{_BRAND_NAME}: Modo cambiado a '{mode}'")
        else:
            print("Error: Modo no reconocido.")

    def load_engineer_profile(self, name: str):
        from .analysis.solo import EngineerProfile
        self.profile = EngineerProfile(name)
        print(f"{_BRAND_NAME}: Perfil de criterio '{name}' cargado.")

config = Config()

def log_review(message: str):
    if config.mode in ["review", "technical_review"]:
        print(f"[AUDIT] {message}")

def log_teaching(message: str, equation: str = None):
    if config.mode == "teaching":
        print(f"\n--- EXPLICACIÓN DOCENTE ---")
        print(message)
        if equation:
            print(f"Ecuación: {equation}")
        print("---------------------------\n")

from .systems.sdof import SDOFSystem
from .systems.mdof import MDOFSystem
from .systems.generators import BuildingGenerator
from .systems.nonlinear_sdof import NonlinearSDOF
from .solvers.direct import DirectSolver
from .solvers.duhamel import DuhamelSolver
from .seismology.spectra import ResponseSpectrum
from .seismology.codes import SeismicCode
from .seismology.fourier import FourierSeries, HarmonicSDOFResponse, WalkingPulse
from .seismology.sweep import FrequencySweep
from .seismology.pulses import Pulse, ShockSpectrum
from .seismology.inelastic import InelasticSpectrum
from .analysis.results import DynamicResults
from .analysis.interpreter import StructuralDiagnosisEngine
from .analysis.ida import IncrementalDynamicAnalysis
from .analysis.review import TechnicalReview
from .analysis.interventoria import InterventoriaReviewEngine
from .analysis.solo import EngineerSoloEngine, EngineerProfile
from .analysis.mrsa import ModalResponseSpectrumAnalysis
from .methods.rayleigh import RayleighMethod, ShapeFunctions, CrossSection
from .methods.ritz import RitzRayleighReduction
from .methods.condensation import StaticCondensation, CaugheyDamping
from .continuum.beam import ContinuousBeam, AxialBar
from .continuum.moving_load import MovingLoadOnBeam
from .fem.beam2d import Beam2DElement, FrameAssembler
# Roadmap items v5.5.0
from .seismology.nsr10_map import NSR10SeismicMap
from .utils.cost_optimization import CostOptimizer
from .analysis.shm import DamageDetector, FrequencyIdentifier
from .utils.report import ReportGenerator
from .analysis.ml_predictor import DriftMLPredictor
# Roadmap v5.6.0 — extracted from external structural-engineering repos
from .control.tmd import TunedMassDamper
from .control.damper import ViscousDamper, FrictionPendulumIsolator
from .control.response import ControlledMDOFResponse
from .pbee.fragility import FragilityCurve, DamageState
from .pbee.loss import LossEstimator
from .pbee.hazard import HazardCurve
from .sections.calculator import (
    Rectangular, Circular, HollowCircular, HollowRectangular,
    IShape, TShape, CompositeSection, SectionProperties,
)
from .utils.etabs_live import ETABSLink
from .utils.signal import SignalProcessor
from .utils.visualizer import Visualizer
from .utils.interop import SAP2000Interop
from .utils.optimization import StructuralOptimizer
from .utils.benchmark import DynamicsBenchmarks
from .utils.records import AccelerogramLoader

__version__ = "5.6.0"

# -----------------------------------------------------------------------------
# Logging centralizado (Mejora B)
# -----------------------------------------------------------------------------
import logging as _logging


def configure_logging(level: int = _logging.INFO,
                      fmt: str | None = None) -> _logging.Logger:
    """Configura el logger raíz del paquete.

    Llamar UNA VEZ al inicio de la app (desktop / dashboard / worker).
    Por defecto el logger no propaga ni emite (NullHandler) — silencioso
    cuando se usa como librería.
    """
    logger = _logging.getLogger("dynamicsjm")
    if logger.handlers and any(not isinstance(h, _logging.NullHandler)
                               for h in logger.handlers):
        return logger  # ya configurado
    handler = _logging.StreamHandler()
    if fmt is None:
        fmt = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    handler.setFormatter(_logging.Formatter(fmt, datefmt="%H:%M:%S"))
    # quitar NullHandler si lo añadimos antes
    logger.handlers = [h for h in logger.handlers
                       if not isinstance(h, _logging.NullHandler)]
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


# NullHandler por defecto (silencioso al import como librería)
_root_logger = _logging.getLogger("dynamicsjm")
if not _root_logger.handlers:
    _root_logger.addHandler(_logging.NullHandler())


# Re-exportar excepciones
from .exceptions import (
    DynamicsJmError, ModelError, SolverError,
    ConvergenceError, IntegrationError,
    DependencyError, ConfigurationError,
)

# DDBD + condensation + period estimation (v5.6.0 academic extensions)
from .services.ddbd import DDBDInput, DDBDResult, design_ddbd
from .services.period_estimation import (
    PeriodEstimationInput, PeriodEstimationResult, estimate_periods,
)
from .analysis.condensation import static_condensation, condense_mass_lumped
from .analysis.pushover import (
    CapacityCurve, PushoverN2Input, PushoverN2Result, BilinearSDOF,
    analyze_pushover_n2,
)
from .integration.fastsap_pushover import (
    extract_pushover_curve, PushoverExtractionResult,
)
from .memos import ddbd_4story_memo, DDBDMemoResult

# DJ-003: Hinge States parser vectorizado
from .analysis.hinge_states import (
    parse_hinge_states_vectorized, hinge_summary, hinge_max_states,
    HINGE_STATE_ORDER,
)

# DJ-006: IDA con aislamiento sismico
from .analysis.ida_isolated import run_ida_isolated, run_ida_fixed_base
