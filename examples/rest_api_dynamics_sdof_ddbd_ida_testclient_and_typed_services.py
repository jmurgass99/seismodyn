"""API REST sin servidor y servicios tipados: propiedades de un SDOF, DDBD de un pórtico e IDA de un edificio cortante con TestClient.

La aplicación FastAPI (`seismodyn.api.app`, extra `api`) expone `/api/dynamics/sdof`, `/ddbd` e
`/ida`. Se llaman con el TestClient (sin uvicorn): un SDOF de 3 t y 600 kN/m (T = 0,444 s), el
DDBD del pórtico de 4 pisos y un IDA de 3 pisos con registro sintético de 10 s en seis niveles de
PGA. También la validación: un parámetro ausente devuelve 400 con el nombre del campo.
Después la capa de servicios `compute_modal` sobre el mismo edificio, que devuelve un
`ModalSummary` serializable.

Ejecutar:  python examples/rest_api_dynamics_sdof_ddbd_ida_testclient_and_typed_services.py
"""
import json
import warnings

warnings.filterwarnings("ignore")
from fastapi.testclient import TestClient  # noqa: E402

from seismodyn.api.app import app  # noqa: E402
from seismodyn.services.analysis import ShearBuildingInput, compute_modal  # noqa: E402


def show(title: str, r) -> None:
    print(f"{title} → {r.status_code}")
    print("  ", json.dumps(r.json(), ensure_ascii=False, default=lambda o: round(o, 4) if isinstance(o, float) else o)[:420])


def main() -> None:
    c = TestClient(app)
    show("GET  /", c.get("/"))
    show("POST /api/dynamics/sdof", c.post("/api/dynamics/sdof", json={"mass": 3000, "stiffness": 600e3, "damping_ratio": 0.05}))
    show("POST /api/dynamics/ddbd", c.post("/api/dynamics/ddbd", json={"n_stories": 4, "masses": [117.6e3, 116.7e3, 116.7e3, 102.4e3], "heights": [3.5, 6.5, 9.5, 12.5], "target_drift": 0.02, "mu_target": 3.0, "ag_g": 0.30}))
    r = c.post("/api/dynamics/ida", json={"masses": [2e5, 1.5e5, 1e5], "stiffnesses": [3e7, 2e7, 1e7], "pga_steps": [0.1, 0.2, 0.3, 0.5, 0.7, 1.0], "duration": 10, "dt": 0.01, "seed": 42})
    show("POST /api/dynamics/ida", r)
    body = r.json()
    print("   curva IDA: " + ", ".join(f"{p:.1f} g → {d * 100:.2f} %" for p, d in zip(body["pga_g"], body["max_drift"])) + f"; colapso en {body['collapse_pga_g']} g")
    show("POST /api/dynamics/sdof sin stiffness", c.post("/api/dynamics/sdof", json={"mass": 3000}))
    ms = compute_modal(ShearBuildingInput(3, [2e5, 1.5e5, 1e5], [3e7, 2e7, 1e7]))
    print(f"\ncompute_modal: periodos {[round(p, 3) for p in ms.periods]} s, M_eff {[round(m, 1) for m in ms.meff_percentage]} %, masa total {ms.total_mass / 1e3:.0f} t")
    print("El IDA de la API usa un registro sintético (ruido × envolvente) para no transportar acelerogramas; para un registro real se usa `IncrementalDynamicAnalysis` directamente.")


if __name__ == "__main__":
    main()
