"""FastAPI app — DynamicsJm: dinámica estructural (DDBD, SDOF, espectros)."""
from __future__ import annotations

import math

try:
    from fastapi import APIRouter, FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
except ImportError as exc:  # pragma: no cover
    raise ImportError("fastapi requerido: pip install dynamicsjm[api]") from exc

from jmstructural_common.brand import brand_for
from jmstructural_common.validation import require_positive

import dynamicsjm as djm

_BRAND = brand_for(
    "dynamicsjm", name="DynamicsJm",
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
        "endpoints": ["/api/dynamics/ddbd", "/api/dynamics/sdof"],
    }


@router.post("/api/dynamics/ddbd")
def api_ddbd(inp: dict):
    """Diseño directo por desplazamientos DDBD (Priestley & Calvi).

    Espera: n_stories, masses[], heights[], [target_drift=0.025],
            [mu_target=3.0], [building_type='frame'].
    """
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


@router.post("/api/dynamics/sdof")
def api_sdof(inp: dict):
    """Propiedades dinámicas de un sistema de 1 GDL (periodo, frecuencia).

    Espera: mass, stiffness, [damping_ratio=0.05].
    """
    try:
        mass = require_positive(float(inp["mass"]), "mass")
        stiffness = require_positive(float(inp["stiffness"]), "stiffness")
        zeta = float(inp.get("damping_ratio", 0.05))
        system = djm.SDOFSystem(mass=mass, stiffness=stiffness, damping_ratio=zeta)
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


def create_router() -> APIRouter:
    """Factory para uniformidad con el gateway."""
    return router


app = FastAPI(title=f"{_BRAND.name} API", version="0.1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)
app.include_router(router)
