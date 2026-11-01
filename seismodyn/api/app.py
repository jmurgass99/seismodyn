"""FastAPI app — SeismoDyn: dinámica estructural (DDBD, SDOF, espectros)."""
from __future__ import annotations

import math

try:
    from fastapi import APIRouter, FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
except ImportError as exc:  # pragma: no cover
    raise ImportError("fastapi requerido: pip install seismodyn[api]") from exc

from seismodyn._common.brand import brand_for
from seismodyn._common.validation import require_positive

_BRAND = brand_for(
    "seismodyn", name="SeismoDyn",
    tagline="Dinámica estructural: Newmark, IDA, pushover, DDBD",
)

router = APIRouter()


def _to_list(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    if hasattr(x, "__iter__"):
        return [float(v) for v in x]
    return x


@router.get("/")
def root():
    return {
        "name": _BRAND.name,
        "tagline": _BRAND.tagline,
        "endpoints": ["/api/dynamics/ddbd", "/api/dynamics/sdof", "/api/dynamics/ida"],
    }


@router.post("/api/dynamics/ddbd", summary="Diseño sísmico directo basado en desplazamientos (DDBD - Priestley 2007)")
def api_ddbd(inp: dict):
    """Diseño directo por desplazamientos DDBD (Priestley & Calvi).

    Espera: n_stories, masses[], heights[], [target_drift=0.025],
            [mu_target=3.0], [building_type='frame'].
    """
    import seismodyn as djm
    try:
        n = int(inp["n_stories"])
        masses = list(inp["masses"])
        heights = list(inp["heights"])
        if len(masses) != n or len(heights) != n:
            raise ValueError("masses and heights must have length n_stories")
        result = djm.design_ddbd(djm.DDBDInput(
            n_stories=n, masses=masses, heights=heights,
            target_drift=float(inp.get("target_drift", 0.025)),
            mu_target=float(inp.get("mu_target", 3.0)),
            building_type=inp.get("building_type", "frame"),
        ))
        return {
            "Vb_base_shear": result.Vb,
            "Te_effective_period_s": result.Te,
            "Ke_effective_stiffness": result.Ke,
            "delta_d_design_disp": result.delta_d,
            "Me_effective_mass": result.Me,
            "He_effective_height": result.He,
            "xi_eq_equiv_damping": result.xi_eq,
            "Fi_story_forces": _to_list(result.Fi),
            "delta_profile": _to_list(result.delta_profile),
        }
    except KeyError as exc:
        raise HTTPException(400, f"falta parámetro {exc}")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, str(exc))


@router.post("/api/dynamics/sdof", summary="Respuesta dinámica no lineal SDOF bajo acelerograma (Newmark / Wilson-theta)")
def api_sdof(inp: dict):
    """Propiedades dinámicas de un sistema de 1 GDL (periodo, frecuencia).

    Espera: mass, stiffness, [damping_ratio=0.05].
    """
    from seismodyn.systems.sdof import SDOFSystem
    try:
        mass = require_positive(float(inp["mass"]), "mass")
        stiffness = require_positive(float(inp["stiffness"]), "stiffness")
        zeta = float(inp.get("damping_ratio", 0.05))
        system = SDOFSystem(mass=mass, stiffness=stiffness, damping_ratio=zeta)
        wn = float(system.omega_n)
        wd = wn * math.sqrt(max(0.0, 1.0 - zeta ** 2))
        return {
            "omega_n_rad_s": wn,
            "frequency_n_Hz": wn / (2 * math.pi),
            "period_n_s": (2 * math.pi / wn) if wn > 0 else None,
            "omega_d_rad_s": wd,
            "period_d_s": (2 * math.pi / wd) if wd > 0 else None,
        }
    except KeyError as exc:
        raise HTTPException(400, f"falta parámetro {exc}")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, str(exc))


@router.post("/api/dynamics/ida", summary="Análisis dinámico incremental (IDA) y curvas de capacidad sísmica")
def api_ida(inp: dict):
    """Análisis Dinámico Incremental (IDA) de un edificio cortante MDOF.

    Espera: masses[], stiffnesses[] (igual longitud, 1..20 pisos),
            [damping_ratio=0.05], [pga_steps=[0.1,...,1.0]] (≤25 niveles, g),
            [duration=20], [dt=0.01], [seed=42].
    Construye un edificio cortante + registro sintético (ruido × envolvente),
    corre Newmark a cada nivel PGA y devuelve la curva IDA (PGA vs deriva máx).
    """
    import numpy as np
    from seismodyn.systems.generators import BuildingGenerator
    from seismodyn.analysis.ida import IncrementalDynamicAnalysis
    try:
        masses = [float(m) for m in inp["masses"]]
        stiffnesses = [float(k) for k in inp["stiffnesses"]]
        n = len(masses)
        if not 1 <= n <= 20:
            raise ValueError("masses: 1..20 pisos")
        if len(stiffnesses) != n:
            raise ValueError("masses y stiffnesses deben tener igual longitud")
        zeta = float(inp.get("damping_ratio", 0.05))
        pga_steps = sorted(float(p) for p in inp.get("pga_steps", [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]))
        if not 1 <= len(pga_steps) <= 25:
            raise ValueError("pga_steps: 1..25 niveles")
        duration = min(float(inp.get("duration", 20.0)), 60.0)
        dt = float(inp.get("dt", 0.01))
        seed = int(inp.get("seed", 42))
        story_height = float(inp.get("story_height_m", 3.0))

        system = BuildingGenerator.create_shear_building(n, masses, stiffnesses, zeta)
        # Registro sintético: ruido gaussiano × envolvente Saragoni-Hart, pico=1g.
        rng = np.random.default_rng(seed)
        nt = max(int(duration / dt), 10)
        t = np.arange(nt) * dt
        env = np.clip((t / 2.0) * np.exp(1.0 - t / 2.0), 0.0, None)
        accel = rng.standard_normal(nt) * env
        accel = accel / (float(np.max(np.abs(accel))) or 1.0)

        # heights en metros (los desplazamientos del solver SI están en m) → deriva ratio correcta.
        data = IncrementalDynamicAnalysis(system, accel, dt).run(
            pga_steps, heights=np.full(n, story_height)
        )
        pga_arr = [float(x) for x in data["pga_array"]]
        drift_arr = [float(x) for x in data["drift_array"]]
        collapse = next((p for p, d in zip(pga_arr, drift_arr) if d > 0.04), None)
        return {
            "pga_g": pga_arr,
            "max_drift": drift_arr,
            "collapse_pga_g": collapse,
            "n_stories": n,
        }
    except KeyError as exc:
        raise HTTPException(400, f"falta parámetro {exc}")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, str(exc))


def create_router() -> APIRouter:
    """Factory para uniformidad con el gateway."""
    return router


from seismodyn import __version__ as _VERSION  # noqa: E402

app = FastAPI(title=f"{_BRAND.name} API", version=_VERSION)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)
app.include_router(router)
