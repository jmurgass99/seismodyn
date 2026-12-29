# Changelog

## 5.6.3 — 2026-12-23

Fuentes: NSR-10 Título A (texto de la norma); EN 1998-1 §3.2.2.5 por fuentes secundarias (ayuda de Tekla y SCIA,
trabajos de la UPC), sin consultar la norma; Ejemplo 7 (Python) de la OAPI de CSI. DDBD: Castellanos y Ayala (WCEE 2012), que recoge
Priestley et al. (2007); el libro no se ha consultado.

### Corregido
- `StoryDriftAuditor.extract_from_sap2000` devolvía desplazamientos inventados (0,002·z y 0,001·z). Ahora lee
  `Results.JointDispl`, contrastado con las tablas de SAP2000 26.0.0. **Cambia la firma**: exige `joints`, `base_joint`,
  `load_case_x` y `load_case_y`; alturas y desplazamientos se miden respecto al nudo de la base. Rechaza envolventes,
  combinaciones, casos con varios pasos, sin analizar o sin desplazamiento en su dirección, nudos con ejes locales
  girados y nudos que no estén en la misma vertical.
- `design_spectrum("EU"/"SG", …)` con q > 1 usa el espectro de diseño (§3.2.2.5) en vez del elástico dividido por q,
  que quedaba del lado inseguro en T < T_B y donde rige β·a_g. Un suelo desconocido o q < 1 lanzan `ValueError`.
- `SeismicCode.nsr10_spectrum`: T_L = 2,4·Fv (era 2,4·Fv/Fa) y T_0 = 0,1·Av·Fv/(Aa·Fa) (era 0,1·T_C).
- `design_spectrum("CO", …)`: Fa y Fv salen de las Tablas A.2.4-3 y A.2.4-4 según Aa y Av (eran fijos) y T_L = 2,4·Fv
  (era 4 s). Un perfil desconocido, o el F, lanza `ValueError`.
- El extra `memos` exige `handcalcs<2`: con la 2.x falla la memoria DDBD.
- `MDOFSystem.perform_nonlinear_pushover`: el cortante seguía creciendo tras la fluencia (1200 kN con Vy = 500 kN en un
  caso de 2 pisos) y la curva se cortaba sin aviso en `max_steps`·100 N. Ahora es la solución exacta del edificio cortante
  elastoplástico: lineal hasta V_max = min(Vy_i/S_i) y meseta hasta la deriva objetivo. `max_steps` pasa a ser el número
  de intervalos de la curva. Una K que no sea de edificio cortante lanza `ValueError`.
- `MDOFSystem.compute_modal_properties`: usaba un vector de influencia de unos también en GDL verticales y giros, con
  masas efectivas falsas en pórticos (45/6/48 % en vez de 89/11/0 % en uno de 2 pisos). `FrameAssembler.to_mdof_system`
  pasa ahora el vector correcto y la masa total es rᵀ·M·r. Los edificios cortantes no cambian.
- `ModalResponseSpectrumAnalysis` e `IncrementalDynamicAnalysis` lanzan `ValueError` con GDL verticales o de giro: sus
  cortantes y derivas por piso no tenían sentido ahí.
- `design_ddbd`: el perfil se escala con el piso crítico (Δ_i = δ_i·Δ_c/δ_c). Antes la deriva máxima superaba la objetivo
  (×1,3 en un pórtico de 10 pisos, ×1,9 en un muro). **Cambian los resultados** de pórticos de más de 4 pisos, muros y
  duales. T_e se interpola en el primer cruce con el espectro, el aviso de espectro insuficiente mira el máximo y no
  el último periodo, y un `building_type` desconocido lanza `ValueError`.
- `ControlledMDOFResponse.seismic_response`: la masa del TMD no recibía su fuerza de inercia −m_t·a_g. En el ejemplo de
  5 pisos la carrera del TMD pasa de 210 a 235 mm y el pico de cubierta de 92,5 a 94,6 mm: **cambian los resultados**.
- `/api/dynamics/ddbd` diseñaba siempre con a_g = 0,30 g. Acepta `ag_g`, `soil_factor`, `Tc` y `TD`, y devuelve
  `warnings` y `notes`; sin `ag_g` mantiene 0,30 g con aviso.

### Añadido
- `StoryDriftAuditor(torsional_irregularity=True)`: combina X e Y con la ecuación A.6.3-1 (irregularidades 1aP y 1bP).
- `design_spectrum(…, beta=, av_g=)`.
- `MDOFSystem.influence_vector` y `seismic_influence()`; `DDBDInput(ag_g=, soil_factor=, Tc=, TD=)`;
  `DDBDResult.warnings`.

## 5.6.2 — 2026-11-02

Fuente: Tabla 6.4 de AS 1170.4-2007 tal como la recoge la ayuda de RAM Structural System (fuente secundaria;
la norma no se ha consultado).

### Corregido
- `design_spectrum("AU", …)`: tres clases se apartaban de la Tabla 6.4 (rama c/T de Ae 0,70 en vez de 0,704, Be 0,94
  en vez de 0,88, Ee 1,98 en vez de 3,08, con su rama d/T²). Ahora usa la tabla completa
  (`AS1170_4_TABLE_6_4`, `as1170_4_spectral_shape`). Una clase desconocida lanza `ValueError`; antes pasaba a Be
  sin aviso.

## 5.6.1 — 2026-11-01

Correcciones encontradas al ejecutar los casos de uso del README.

- `analysis.results.DynamicResults.story_drifts`: las alturas de entrepiso por defecto pasan de 3000 («3 m en mm») a 3,0 m. Todo el paquete trabaja en SI (desplazamientos en m), así que el defecto antiguo daba derivas mil veces menores en los llamadores que no pasan alturas: `MultiRecordIDA.run`, `IncrementalDynamicAnalysis.run_parallel`, `services.run_ida`, `CostOptimizer` y `StructuralOptimizer` no detectaban nunca el colapso (deriva > 4 %) ni activaban la restricción de deriva. El endpoint `/api/dynamics/ida` ya pasaba las alturas y no cambia.
- `services.ddbd._default_ec8_displacement_spectrum`: para T > T_D el espectro de desplazamiento es constante (S_e ∝ 1/T² ⇒ S_d = S_e·(T/2π)² = cte., meseta de EC8 entre T_D y T_E); antes se multiplicaba por (T_D/2π)² y S_d decaía como 1/T², con lo que la búsqueda de T_e no podía pasar de T_D y el aviso «espectro no contiene la demanda» saltaba también con demandas que sí estaban en la meseta.
- `systems.tld.design_tld`: un objetivo por encima del techo de aguas profundas f_max = (1/2π)·√(g/L) lanza `ValueError` con el L máximo admisible; antes «saturaba» a h = 5·L y devolvía la frecuencia objetivo como si se hubiera alcanzado. El resultado publica la frecuencia realmente obtenida.
- Documentado, sin corregir: la rama AU (AS 1170.4) de `_common.seismic_spectra` no está acotada en 0,1–1,5 s (8,9 g en T = 0,1 s para a_g = 0,25 g); hace falta la Tabla 6.4 para rehacerla.
- `api.app`: la raíz lista las tres rutas (faltaba `/api/dynamics/ida`) y la versión de la aplicación es la del paquete (antes `0.1.0` fijo).
- Versión única: `pyproject.toml` decía 5.2.0 y `__version__` 5.6.0; ahora 5.6.1 en ambos.
- 35 casos de uso ejecutados en `examples/` (SDOF e integradores; MDOF, modal, FEM y continuo; sismología y espectros; no lineal y desempeño; control estructural; PBEE, riesgo y entregables), con su salida en `examples/output/`. Se conserva el solucionario de los 19 problemas de la UPC (renombrado `upc_problems_in_structural_dynamics_19_exercises_solved.py`); los trece ejemplos genéricos de demostración («SeismoDyn vX.Y», MRSA de demostración incluido) se retiran. README reescrito; `examples/pbee_*` etiqueta los costes HAZUS en USD.

## 5.6.0

Versión publicada como repositorio independiente (origen: DynamicsJm del monorepo Structural JM): DDBD, condensación, estimación de periodo, pushover N2, hinge states, IDA con aislamiento, control (TMD, dampers, FPS), PBEE y secciones.
