# Pushover (NSP) — Método N2 (Fajfar)

> Implementación: `dynamicsjm.analysis.pushover.PushoverN2`
> Referencia: Fajfar, P. (2000). *A nonlinear analysis method for performance-based
> seismic design*. Earthquake Spectra, 16(3), 573-592.
> EC8-1 Annex B.

## Esencia del N2

Combina dos análisis no lineales:
1. **Pushover** del modelo MDOF → curva V-Δtop.
2. **Sistema equivalente SDOF** bilinealizado.
3. **Target displacement** leído del espectro inelástico Sa-Sd con ξ derivado de μ.

## Pasos

### 1. Análisis pushover MDOF
Aplica patrón de carga lateral proporcional a forma modal Φ₁. Obtén curva
$V_{base}(\Delta_{top})$.

### 2. Bilinealización (equal-energy)
Punto de fluencia $(\Delta_y^*, F_y^*)$ con criterio energía igual.

### 3. Conversión MDOF → SDOF
$$\Gamma = \frac{\sum m_i \phi_i}{\sum m_i \phi_i^2}$$
$$\Delta^* = \Delta / \Gamma, \quad F^* = V / \Gamma, \quad m^* = \sum m_i \phi_i$$

### 4. Target displacement (EC8 Annex B)
Determinado de la intersección de la curva SDOF bilineal con el espectro
inelástico Sa-Sd.

Caso T* ≥ TC:
$$d_t^* = d_{el}^*$$

Caso T* < TC (período corto):
$$d_t^* = \frac{d_{el}^*}{q_u} (1 + (q_u - 1) \frac{T_C}{T^*}) \geq d_{el}^*$$

### 5. Verificación
Comparar $d_t = \Gamma \cdot d_t^*$ contra capacidad $\Delta_{u}$ del pushover.

## Comparación con otros métodos

| Método | Norma | Característica |
|---|---|---|
| **N2** | EC8 Annex B | Espectro Sa-Sd inelástico (Fajfar) |
| **Capacity Spectrum** | ATC-40 | Iterativo, ξ-effective |
| **Coefficient Method** | ASCE 41-23 §7 | C0·C1·C2 ajustes |

## Ejemplo de uso

```python
from dynamicsjm.analysis.pushover import PushoverN2

n2 = PushoverN2(
    capacity_curve=(deltas, base_shears),  # del análisis MDOF
    mode_shape=(0.25, 0.55, 0.80, 1.00),
    masses=(117e3, 117e3, 117e3, 102e3),
    Sa_spectrum=Sa_func,  # callable T -> Sa
    Tc=0.6,
)
result = n2.compute_target_displacement()
```

## Limitaciones

- Asume modo fundamental dominante (Γ del 1er modo).
- No captura "p-Δ" automáticamente — necesita estar en el pushover input.
- Adaptive pushover (Antoniou & Pinho, 2004) no implementado.

## Referencias

- Fajfar, P. (2000). Earthquake Spectra, 16(3), 573-592.
- EC8-1 (2004) Annex B.
- ATC-40, FEMA 356, ASCE 41-23 §7.
