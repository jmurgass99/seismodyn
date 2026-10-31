# seismodyn

Motor de dinámica estructural y sísmica: sistemas de uno y varios grados de libertad, integración directa (Newmark, Runge-Kutta, ZOH), análisis modal y espectral, espectros de diseño por norma (EC8, ASCE 7, NSR-10, AS 1170.4, NCh 433), pushover y método N2, análisis dinámico incremental (IDA), aislamiento de base (LRB, FPS), amortiguadores y TMD, estimación de periodo, DDBD, PBEE y curvas de fragilidad, modelos de barra y FEM continuo, procesamiento de señales de laboratorio.

[![CI](https://github.com/jmurgass99/seismodyn/actions/workflows/ci.yml/badge.svg)](https://github.com/jmurgass99/seismodyn/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Paquete independiente. Dependencias: `numpy`, `scipy`, `pandas`, `matplotlib`, `pydantic`, `forallpeople`.

## Instalación

```bash
pip install git+https://github.com/jmurgass99/seismodyn.git
```

Extras: `ui` (tablero Streamlit y Plotly), `ml` (predictor con scikit-learn), `memos` (memorias con handcalcs), `api` (REST con FastAPI), `test`.

```bash
git clone https://github.com/jmurgass99/seismodyn.git
cd seismodyn
pip install -e ".[test,api,memos,ui,ml]"
pytest -q
```

## Inicio rápido

### Oscilador de un grado de libertad: vibración libre, forzada y espectro

```python
import numpy as np
from seismodyn import SDOFSystem, DirectSolver, ResponseSpectrum

m = 1.0e6                                   # kg (tablero de puente)
k = (2 * np.pi / 2.0) ** 2 * m              # rigidez para T ≈ 2,0 s
sdof = SDOFSystem(mass=m, stiffness=k, damping_ratio=0.02)
print(sdof.period_n, sdof.frequency_n)      # 2,0 s, 0,5 Hz

t = np.linspace(0.0, 10.0, 1000)
u_free = sdof.free_vibration(t, u0=0.005, v0=0.0)                   # 5 mm iniciales
F = 1.0e5 * np.sin(0.9 * sdof.omega_n * t)                          # cerca de resonancia
u, v, a = DirectSolver.newmark_beta(sdof, t, F)                     # Newmark β

ag = 0.5 * np.sin(2 * np.pi * t)                                    # aceleración del suelo [m/s²]
periods = np.linspace(0.1, 3.0, 30)
psa = ResponseSpectrum.compute_pseudo_spectral_acceleration(ag, t[1] - t[0], periods)
```

### Espectro de diseño por norma

```python
import numpy as np
from seismodyn.seismology.codes_multi import design_spectrum

T = np.linspace(0.05, 4.0, 80)
Sa_eu = design_spectrum("EU", ag_g=0.25, periods=T, soil_class="C", importance=1.0, R_or_q=3.0)
Sa_co = design_spectrum("CO", ag_g=0.25, periods=T, soil_class="D")       # NSR-10
```

Los 14 scripts de `examples/` cubren el flujo completo: análisis modal y espectral, pushover, IDA, histéresis, aislamiento con LRB, riesgo FEMA P-58, procesamiento de datos de laboratorio, problemas resueltos de la UPC y un informe profesional. Todos se ejecutan tal cual (`python examples/<script>.py`).

## Módulos

| Paquete | Contenido |
|---|---|
| `systems` | SDOF, SDOF no lineal, MDOF, aisladores (LRB, FPS), TMD, TLD, generadores de edificios |
| `solvers` | Integración directa (Newmark, RK), ZOH |
| `analysis` | Modal, MRSA, pushover y N2, IDA (paralelo), condensación, auditoría de derivas, estados de rótula, PBSD, intensidad wavelet, SHM |
| `seismology` | Espectros por norma, espectros estocásticos, Fourier, mapas NSR-10 |
| `control` | Aislamiento de base, amortiguadores |
| `pbee`, `risk` | Fragilidad, pérdidas FEMA P-58 |
| `methods` | Rayleigh, Ritz |
| `continuum`, `fem`, `stick_models` | Vigas continuas, cargas móviles, modelos de barra |
| `services`, `api/`, `memos/`, `jobs` | Capa de servicio, REST, memorias de cálculo, tareas |
| `app/` | Tablero Streamlit y aplicación de escritorio (extra `ui`) |

## Validación

Los tests golden anclan soluciones cerradas de dinámica (Chopra), oráculos analíticos de EC8, respuesta a escalón y balance de energía, y fichas resueltas del máster. Consulta `docs/TESTING.md`, `docs/THEORY_PUSHOVER_N2.md` y `docs/THEORY_DDBD.md`.

## Licencia

MIT. Consulta [LICENSE](LICENSE).

---

Parte del toolkit estructural de código abierto **Loadpath**, de [Jesús Murgas](https://github.com/jmurgass99).
