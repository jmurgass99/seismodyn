# DynamicsJm — Testing Guide

## Markers disponibles

| Marker | Cuando aplicar |
|---|---|
| `@pytest.mark.slow` | Test que tarda > 5s |
| `@pytest.mark.integration` | Requiere stack completo (scipy, matplotlib) |
| `@pytest.mark.examples` | Ejecuta un archivo de `examples/` como subprocess |
| `@pytest.mark.gpu` | Requiere GPU (futuros solvers GPU) |

## Comandos rapidos

```bash
# Suite rapida (excluye lentos y examples)
pytest -m "not slow and not examples and not gpu"

# Suite completa (incluye examples)
pytest -m "not gpu"

# Solo examples (validan que la documentacion corre)
pytest -m examples --timeout=60

# Con coverage
.\scripts\run_coverage.ps1 -Open
```

## Gate de cobertura

Hoy: **fail_under = 50%** (gate inicial conservador).

Roadmap: subir incrementalmente a 65% -> 80% conforme se cubran ramas
en `solvers/`, `analysis/`, `control/` y `pbee/`.

## Examples como tests

Cada archivo en `examples/*.py` se ejecuta como subprocess en
`tests/test_examples.py`. Si rompe, fail. Esto garantiza que la
documentacion nunca queda obsoleta sin que CI lo detecte.

Para excluir un example del CI (porque requiere GUI bloqueante o
recursos especiales), anadirlo a `_SKIP_EXAMPLES` en
`tests/test_examples.py`.
