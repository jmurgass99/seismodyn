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
        "endpoints": [
            "/api/dynamics/ddbd",
            "/api/dynamics/sdof",
            "/api/dynamics/ida",
            "/api/dynamics/frame-earthquake",
        ],
    }


@router.post("/api/dynamics/ddbd", summary="Diseño sísmico directo basado en desplazamientos (DDBD - Priestley 2007)")
def api_ddbd(inp: dict):
    """Diseño directo por desplazamientos DDBD (Priestley & Calvi).

    Espera: n_stories, masses[], heights[], [target_drift=0.025],
            [mu_target=3.0], [building_type='frame'], [ag_g], [soil_factor=1.0],
            [Tc=0.6], [TD=2.0].

    Sin ag_g (aceleración en roca, en g) se usa 0,30 g y `warnings` lo avisa.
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
            ag_g=None if inp.get("ag_g") is None else float(inp["ag_g"]),
            soil_factor=float(inp.get("soil_factor", 1.0)),
            Tc=float(inp.get("Tc", 0.6)),
            TD=float(inp.get("TD", 2.0)),
        ))
        return {
            "warnings": result.warnings,
            "Vb_base_shear": result.Vb,
            "Te_effective_period_s": result.Te,
            "Ke_effective_stiffness": result.Ke,
            "delta_d_design_disp": result.delta_d,
            "Me_effective_mass": result.Me,
            "He_effective_height": result.He,
            "xi_eq_equiv_damping": result.xi_eq,
            "Fi_story_forces": _to_list(result.Fi),
            "delta_profile": _to_list(result.delta_profile),
            "notes": result.notes,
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
    """Análisis Dinámico Incremental (IDA) de un edificio cortante MDOF."""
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
        rng = np.random.default_rng(seed)
        nt = max(int(duration / dt), 10)
        t = np.arange(nt) * dt
        env = np.clip((t / 2.0) * np.exp(1.0 - t / 2.0), 0.0, None)
        accel = rng.standard_normal(nt) * env
        accel = accel / (float(np.max(np.abs(accel))) or 1.0)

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


@router.post("/api/dynamics/frame-earthquake", summary="Simulación sísmica 2D/3D con GeometryMapping y Newmark-beta")
def api_frame_earthquake(inp: dict):
    """Resuelve un pórtico semántico subdividido mediante GeometryMapping bajo acelerograma."""
    from seismodyn.fem.geometry_mapping import (
        SemanticFrameModel,
        solve_frame_earthquake_newmark,
    )
    try:
        raw_pts = inp.get("points") or {
            "1": [2.5, 0.0, 0.0], "2": [7.5, 0.0, 0.0],
            "3": [2.5, 0.0, 3.0], "4": [7.5, 0.0, 3.0],
            "5": [2.5, 0.0, 6.0], "6": [7.5, 0.0, 6.0],
            "7": [2.5, 0.0, 9.0], "8": [7.5, 0.0, 9.0],
        }
        raw_lines = inp.get("lines") or {
            "1": [1, 3], "2": [3, 5], "3": [5, 7],
            "4": [2, 4], "5": [4, 6], "6": [6, 8],
            "7": [3, 4], "8": [5, 6], "9": [7, 8],
        }
        raw_supp = inp.get("supports") or {"1": [True, True, True], "2": [True, True, True]}
        raw_mass = inp.get("nodal_masses_kg") or {
            "3": 7650.0, "4": 7650.0,
            "5": 7650.0, "6": 7650.0,
            "7": 7650.0, "8": 7650.0,
        }
        divisions = int(inp.get("divisions", 5))
        dt = float(inp.get("dt", 0.02))
        zeta = float(inp.get("damping_ratio", 0.05))
        ag = [float(a) for a in inp.get("ground_acceleration", [0.0, 1.5, -1.2, 0.8, -0.4, 0.0])]

        model = SemanticFrameModel(
            points={int(k): (float(v[0]), float(v[1]), float(v[2])) for k, v in raw_pts.items()},
            lines={int(k): (int(v[0]), int(v[1])) for k, v in raw_lines.items()},
            supports={int(k): (bool(v[0]), bool(v[1]), bool(v[2])) for k, v in raw_supp.items()},
            nodal_masses_kg={int(k): float(v) for k, v in raw_mass.items()},
            divisions=divisions,
        )
        return solve_frame_earthquake_newmark(
            model=model,
            ground_accel_m_s2=ag,
            dt=dt,
            damping_ratio=zeta,
        )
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
