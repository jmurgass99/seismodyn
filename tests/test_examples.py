"""Cada examples/*.py debe ejecutarse limpio (exit 0).

Si un ejemplo falla, la documentacion del manual esta mintiendo: se
beneficia de un test que lo detecte en CI.

Cada ejemplo corre como subprocess aislado para evitar contaminacion
de sys.modules. Skipea ejemplos que requieren GUI interactiva o GPU.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


# Ejemplos que NO pueden correrse en CI (requieren GUI bloqueante, etc.)
_SKIP_EXAMPLES: set[str] = set()


def _list_examples() -> list[Path]:
    root = Path(__file__).resolve().parents[1] / "examples"
    if not root.exists():
        return []
    return sorted(root.glob("*.py"))


_EXAMPLES = _list_examples()
_IDS = [p.name for p in _EXAMPLES]


@pytest.mark.examples
@pytest.mark.slow
@pytest.mark.parametrize("example_path", _EXAMPLES, ids=_IDS)
def test_example_runs_clean(example_path: Path, tmp_path: Path) -> None:
    """Cada example.py debe terminar con exit 0 en <= 100 s (el más lento, la optimización de coste, tarda ~16 s en local)."""
    if example_path.name in _SKIP_EXAMPLES:
        pytest.skip(f"Marcado como no-CI: {example_path.name}")
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env.setdefault("PYTHONUTF8", "1")
    env["JM_EXAMPLES_OUT_DIR"] = str(tmp_path)
    try:
        result = subprocess.run(
            [sys.executable, str(example_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=100,
            env=env,
            cwd=str(example_path.parent.parent),
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"Timeout 100 s: {example_path.name}")
    if result.returncode != 0:
        msg = (
            f"Example {example_path.name} exit={result.returncode}\n"
            f"STDOUT: {result.stdout[-500:]}\n"
            f"STDERR: {result.stderr[-500:]}"
        )
        pytest.fail(msg)
