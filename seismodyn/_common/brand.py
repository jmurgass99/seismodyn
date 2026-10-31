"""Branding centralizado — reemplazo del patrón ``_brand.py`` por-módulo.

Cada repo tiene hoy su propio ``_brand.py`` (single source of truth con
NAME/SLUG/EXE/APPDATA_DIR/ORG/REPO/URL/TAGLINE). Este módulo provee una factory
con los MISMOS campos para que la migración sea un cambio de una línea cuando un
módulo toque su branding:

    # antes (_brand.py):
    NAME = "WindLoadJm"; SLUG = "windloads"; ...

    # después:
    from seismodyn._common.brand import brand_for
    _b = brand_for("windloads", name="WindLoadJm", tagline="...")
    NAME, SLUG = _b.name, _b.slug

No se migran los 22 ``_brand.py`` existentes en este round (riesgo sobre suites
verdes); la migración ocurre orgánicamente. Ver README.
"""
from __future__ import annotations

from dataclasses import dataclass

DEFAULT_ORG = "jmurgass99"


@dataclass(frozen=True)
class Brand:
    """Metadatos de marca de un producto del ecosistema."""

    name: str
    slug: str
    exe: str
    appdata_dir: str
    org: str
    repo: str
    url: str
    tagline: str


def brand_for(
    slug: str,
    *,
    name: str | None = None,
    tagline: str = "",
    org: str = DEFAULT_ORG,
    repo: str | None = None,
) -> Brand:
    """Construye un :class:`Brand` derivando defaults sensatos desde el slug.

    Args:
        slug: identificador lowercase (= nombre del paquete Python).
        name: nombre visible (por defecto = slug).
        tagline: descripción corta del producto.
        org: organización/usuario de GitHub.
        repo: nombre del repo (por defecto = slug).
    """
    if not slug:
        raise ValueError("slug must be non-empty")
    display = name or slug
    repo_name = repo or slug
    return Brand(
        name=display,
        slug=slug,
        exe=f"{display}.exe",
        appdata_dir=slug,
        org=org,
        repo=repo_name,
        url=f"https://github.com/{org}/{repo_name}",
        tagline=tagline,
    )
