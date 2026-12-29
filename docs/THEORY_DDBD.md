# Direct Displacement-Based Design (DDBD)

> Implementación: `seismodyn.services.ddbd.design_ddbd`
> Referencia: Priestley, M.J.N., Calvi, G.M., Kowalsky, M.J. (2007).
> *Displacement-Based Seismic Design of Structures*. IUSS Press.

## Motivación

Los métodos basados en fuerza (FBD) asignan rigidez **antes** de conocer la
respuesta inelástica. DDBD invierte la lógica: parte del **desplazamiento
admisible** (drift limit) y deriva la rigidez/resistencia necesaria.

## Procedimiento de 6 pasos

### Paso 1 — Perfil de desplazamiento target

Para un edificio shear-frame regular de N pisos:

$$\Delta_i = \delta_i \cdot \frac{\Delta_c}{\delta_c}$$

donde:
- $c$ = piso crítico, el de mayor deriva de entrepiso en la forma $\delta$ (el primero en pórticos
  regulares, la cubierta en muros)
- $\Delta_c/\delta_c$ se fija para que la deriva de ese entrepiso sea $\theta_c$ (drift limit); con perfil
  lineal equivale a $\Delta_{top} = \theta_c H$
- $\delta_i$ = shape function (lineal para N≤4, modificada para N>4)

El factor por modos superiores $\omega_\theta = 1.15 - 0.0034 H \leq 1$ no se aplica: solo reduce el perfil en
edificios de más de unos 44 m.

### Paso 2 — Sistema SDOF equivalente

$$\Delta_d = \frac{\sum m_i \Delta_i^2}{\sum m_i \Delta_i}$$
$$M_e = \frac{(\sum m_i \Delta_i)^2}{\sum m_i \Delta_i^2}$$
$$H_e = \frac{\sum m_i \Delta_i z_i}{\sum m_i \Delta_i}$$

### Paso 3 — Amortiguamiento equivalente

Para RC frames (Priestley Eq. 3.17a):
$$\xi_{eq} = 0.05 + 0.565 \cdot \frac{\mu - 1}{\mu \pi}$$

### Paso 4-5 — Período efectivo desde espectro reducido

Reducción EC8:
$$\eta = \sqrt{\frac{10}{5 + \xi \cdot 100}}, \quad \eta \geq 0.55$$

Buscar $T_e$ tal que $S_d(T_e, \xi_{eq}) = \Delta_d$.

### Paso 6 — Cortante basal + distribución

$$K_e = \frac{4\pi^2 M_e}{T_e^2}$$
$$V_b = K_e \cdot \Delta_d$$
$$F_i = V_b \cdot \frac{m_i \Delta_i}{\sum m_j \Delta_j}$$

## Ejemplo de uso

```python
from seismodyn.services.ddbd import DDBDInput, design_ddbd

inp = DDBDInput(
    n_stories=4,
    masses=(117600., 116700., 116700., 102400.),
    heights=(3.5, 6.5, 9.5, 12.5),
    target_drift=0.02,
    mu_target=3.0,
    ag_g=0.30,
)
res = design_ddbd(inp)
print(f"Vb = {res.Vb/1e3:.1f} kN")
print(f"Te = {res.Te:.3f} s, ξeq = {res.xi_eq*100:.1f}%")
```

## Comparación con FBD

| Aspecto | FBD (RSA) | DBD |
|---|---|---|
| Variable de partida | T1 (eigen con Icr) | Δd (drift limit) |
| Espectro usado | Aceleración Sa(T) | Desplazamiento Sd(T, ξ) |
| Ductilidad | Factor q a priori | ξeq derivado de μ |
| Iteración | Típicamente no | Sí (Δd ↔ ξeq ↔ Te) |
| Resultado | V por modal + comb. | V directo del SDOF |

## Referencias

- Priestley, Calvi, Kowalsky (2007). *Displacement-Based Seismic Design*. IUSS Press.
- Eurocode 8-1 (2004) §3.2.2.2 (espectro), Annex B (N2 method).
- HW2 UPC Master en Ingeniería Sísmica (2026): caso 4-storey RC DCM.

## Limitaciones de esta implementación (v1)

- Solo `building_type ∈ {frame, wall, dual}` regulares en planta y elevación.
- El espectro por defecto es EC8 con `ag_g`, `soil_factor`, `Tc` y `TD`. Sin `ag_g` usa 0,30 g y añade un
  AVISO. Un `Sd_spectrum` propio tiene que venir ya reducido por ξeq.
- Si el espectro no llega a Δd no hay solución: devuelve el inicio de la meseta con un AVISO.
- Los perfiles de muro y dual son parábolas simplificadas, no el de fluencia más rótula en la base.
- No incluye $\omega_\theta$ ni la fuerza adicional en cubierta para modos superiores.
- No itera ξeq → Te → δ_profile (asume μ_target conocido).
