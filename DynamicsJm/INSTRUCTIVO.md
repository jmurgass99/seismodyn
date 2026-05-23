# 📘 Instructivo de Uso: DynamicsJm v5.2.0
**Librería Profesional de Dinámica Estructural, Auditoría y Diseño**

DynamicsJm es una suite avanzada para el análisis sísmico y dinámico de estructuras, diseñada con enfoque en el criterio profesional, la interventoría técnica y el flujo de trabajo de diseño personal.

---

## 🚀 1. Instalación y Requisitos

La librería requiere Python 3.10+ y las siguientes dependencias:
- `numpy`, `scipy`, `matplotlib` (Cálculo y gráficas)
- `pandas` (Gestión de datos e interoperabilidad)
- `pydantic` (Validación de datos)
- `plotly` (Gráficos interactivos opcionales)

**Instalación rápida:**
```bash
pip install -r requirements.txt
```

---

## 📂 2. Estructura del Proyecto

- `dynamicsjm/systems/`: SDOF, MDOF, No Lineal, Generadores de edificios.
- `dynamicsjm/solvers/`: Newmark-Beta, Duhamel, Diferencias Centrales, Scipy IVP.
- `dynamicsjm/seismology/`: Espectros de respuesta (Sd/Sv/Sa), códigos normativos (NSR-10, ASCE 7, Eurocódigo 8), Series de Fourier y barridos de frecuencia.
- `dynamicsjm/methods/`: Método de Rayleigh (continuo→SDOF) y reducción Ritz-Rayleigh (MDOF).
- `dynamicsjm/analysis/`: Diagnóstico senior, Auditoría, Interventoría, IDA, Modo Solo y MRSA (SRSS/CQC).
- `dynamicsjm/utils/`: Procesamiento de señales, Visualización, Interoperabilidad SAP2000, cargador de acelerogramas.

---

## 🛠️ 3. Módulos Principales

### A. Generación de Modelos
```python
from dynamicsjm import BuildingGenerator
# Crea un edificio de 5 pisos automáticamente
building = BuildingGenerator.create_shear_building(n_stories=5, mass_per_floor=20000, stiffness_per_floor=50000000)
```

### B. Análisis Sísmico Normativo
```python
from dynamicsjm import SeismicCode
# Espectro NSR-10 (Colombia)
periods, sa = SeismicCode.nsr10_spectrum(aa=0.15, av=0.20, fa=1.2, fv=1.6)
```

### C. Solución en el Tiempo
```python
from dynamicsjm import DirectSolver
# Resolución por Newmark-Beta (Incondicionalmente estable)
u, v, a = DirectSolver.solve_mdof_newmark(building, t, F_seismica)
```

---

## 🧠 4. Modos de Operación

DynamicsJm se adapta a tu rol mediante `config.set_mode(modo)`:

1.  **`standard`**: Uso general para diseño y cálculo.
2.  **`review`**: Muestra logs de auditoría matemática básica.
3.  **`technical_review`**: Modo Auditoría Total. Activa la detección de malas prácticas y prepara el terreno para peritajes.
4.  **`teaching`**: Modo Docente. Explica pasos y muestra ecuaciones en consola.
5.  **`exploration`**: Modo "What if". Permite tanteos rápidos con menos restricciones formales.

---

## ⚖️ 5. Auditoría e Interventoría

Ideal para revisores independientes y supervisores técnicos.

- **`TechnicalReview`**: Genera huellas digitales (SHA-256) de reproducibilidad y detecta errores numéricos (paso de tiempo alto, falta de masa).
- **`InterventoriaReviewEngine`**: Genera conceptos técnicos formales (FAVORABLE / NO FAVORABLE) y matrices de hallazgos para informes legales.

---

## ⚡ 6. Modo Ingeniero Solo (Personalización)

Diseñado para tu flujo de trabajo privado.

- **Perfiles**: Carga tu propio criterio (derivas límites personales, conservadurismo).
  `djm.config.load_engineer_profile("mi_perfil")`
- **Voz Interior**: Diagnóstico ultra-rápido basado en intuición estructural.
  `solo.inner_voice()`
- **Bitácora**: Guarda un registro de tus decisiones y tanteos.
  `solo.log_session("Nota: Probando reducción de sección en columnas")`

---

## 🎬 7. Visualización y Resultados

- **Animación**: `Visualizer.animate_building(t, u)` genera un GIF/Video del edificio moviéndose.
*   **Histéresis**: `Visualizer.plot_hysteresis(u, fs)` para ver la energía disipada en modelos no lineales.
- **Interop**: `SAP2000Interop.import_from_csv()` para conectar con modelos de ETABS/SAP2000.

---

## 📑 8. Ejemplos Incluidos

Revisa la carpeta `examples/` para ver plantillas listas para usar:
- `advanced_design.py`: Diseño completo de una zapata (del proyecto gemelo).
- `professional_report.py`: Generación de informe senior automático.
- `audit_session.py`: Sesión completa de revisión técnica.
- `vulnerability_study.py`: Análisis Incremental Dinámico (IDA).
- `structural_optimization.py`: Optimización automática de rigidez.
- `modal_response_spectrum.py`: MRSA estilo UPC Ex.18 con SRSS y CQC.

---

## 🆕 9. Novedades v5.2.0

### A. Rayleigh y Ritz-Rayleigh
```python
from dynamicsjm import RayleighMethod, ShapeFunctions, RitzRayleighReduction

# Continuo → SDOF (señal de tránsito, viga simple, voladizo)
psi, d2 = ShapeFunctions.cantilever_polynomial(L=3.5)
sdof = RayleighMethod.equivalent_sdof(L=3.5, EI=..., rho_A=..., psi=psi, d2psi=d2,
                                       point_masses=[(3.5, top_mass)])

# Reducción MDOF con vector(es) Ritz
red = RitzRayleighReduction(building, [RitzRayleighReduction.linear_height(n)])
omegas, periods, modes = red.solve()
```

### B. Series de Fourier y respuesta armónica
```python
from dynamicsjm import FourierSeries, HarmonicSDOFResponse, WalkingPulse

pulse = WalkingPulse(weight=75*9.81, frequency=2.0, contact_ratio=0.5)
F = pulse(t)
a0, an, bn, Omega = FourierSeries.decompose(F, t, n_terms=6, period=0.5)
u = HarmonicSDOFResponse.steady_state(sdof, t, a0, an, bn, Omega)
```

### C. Barrido de frecuencia
```python
from dynamicsjm import FrequencySweep
gamma, table = FrequencySweep.sweep([0.02, 0.05, 0.10])
H_u, H_a, TR = table[0.05]
```

### D. Espectros completos (Sd, Sv, Sa) y Eurocódigo 8
```python
from dynamicsjm import ResponseSpectrum, SeismicCode, AccelerogramLoader

acc, dt, units = AccelerogramLoader.load_upc("AcMx1985.txt")
Sd, Sv, Sa = ResponseSpectrum.compute_spectra(acc, dt, periods=np.linspace(0.05,4,30))

periods, sa = SeismicCode.ec8_elastic_spectrum(ag=0.25, soil="C", spectrum_type=1)
```

### E. MRSA (SRSS / CQC)
```python
from dynamicsjm import ModalResponseSpectrumAnalysis
mrsa = ModalResponseSpectrumAnalysis(building, sa_function, damping=0.05,
                                     storey_heights=np.array([3,6,9]))
res = mrsa.run("CQC")
print(res["base_shear"], res["u_comb"])
```

---
**Desarrollado por Antigravity para DynamicsJm Suite.**
