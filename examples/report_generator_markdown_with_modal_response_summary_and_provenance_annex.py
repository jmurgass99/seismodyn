"""Memoria de cálculo automática en Markdown y HTML con resumen modal y de respuesta, huella de reproducibilidad y anexo de procedencia del paquete.

Edificio de 4 pisos bajo El Centro a 0,25 g: `ReportGenerator` añade la descripción, la tabla
modal y de respuesta máxima (`add_dynamic_summary`), una tabla de derivas por piso y una
sección de hipótesis; `fingerprint()` es un hash SHA-256 del contenido que identifica la
memoria. Se guarda en `JM_EXAMPLES_OUT_DIR` (o `examples/output/`). Al final, el anexo de
procedencia del paquete: cuántos coeficientes tienen cita confirmada y cuántos no, y que cada
test citado existe en el repositorio.

Ejecutar:  python examples/report_generator_markdown_with_modal_response_summary_and_provenance_annex.py
"""
import os
from pathlib import Path

import numpy as np

from seismodyn import BuildingGenerator, DirectSolver, DynamicResults, ReportGenerator
from seismodyn.analysis.transient_csv import parse_accelerogram
from seismodyn.provenance_annex import contar_por_estado, render_provenance_annex, verificar_fuentes, verificar_motores

ROOT = Path(__file__).resolve().parents[1]
REC = parse_accelerogram(ROOT / "tests" / "data" / "El_Centro.m")


def main() -> None:
    ag, t = REC.a_g * 9.81 * (0.25 / REC.pga_g), REC.t
    b = BuildingGenerator.create_shear_building(4, 25_000.0, 35.0e6, damping_ratio=0.05)
    F = (-b.mass_matrix @ np.outer(ag, np.ones(4)).T).T
    u, v, a = DirectSolver.solve_mdof_newmark(b, t, F)
    res = DynamicResults(t, u, v, a, b)
    s = res.get_max_summary(np.full(4, 3.0))
    rep = ReportGenerator("Edificio de oficinas 4 plantas — respuesta sísmica", engineer="J. Murgas")
    rep.add_section("Modelo", "Edificio cortante de 4 pisos, 25 t y 35 MN/m por piso, Rayleigh 5 % en modos 1 y 2. Registro El Centro 1940 NS escalado a PGA 0,25 g; Newmark β = 1/4.")
    rep.add_dynamic_summary(b, res)
    rep.add_table("Derivas máximas por piso", ["Piso", "Deriva [%]", "Límite 1 %"], [[i + 1, f"{d * 100:.3f}", "OK" if d <= 0.01 else "NO"] for i, d in enumerate(s["max_drifts_per_floor"])])
    rep.add_section("Hipótesis", "Modelo lineal; masas concentradas por piso; alturas de 3 m para la deriva; sin interacción suelo-estructura.")
    md = rep.to_markdown()
    out_dir = Path(os.environ.get("JM_EXAMPLES_OUT_DIR") or ROOT / "examples" / "output")
    out_dir.mkdir(parents=True, exist_ok=True)
    files = rep.save(str(out_dir / "memoria_edificio_4_plantas"))
    print(f"Memoria generada: {len(md.splitlines())} líneas de Markdown, huella {rep.fingerprint()}; ficheros: {sorted(files)}")
    print("Extracto:")
    for line in md.splitlines()[:4] + [l for l in md.splitlines() if l.startswith("| T1") or l.startswith("| Max story drift") or l.startswith("| Max base shear")]:
        print("  ", line)

    conf, no_conf = contar_por_estado()
    print(f"\nAnexo de procedencia del paquete: {conf} coeficientes con cita confirmada y {no_conf} sin confirmar (dos números, nunca sumados);")
    print(f"  tests citados que no existen: {len(verificar_fuentes())}; motores que no existen: {len(verificar_motores())}")
    annex = render_provenance_annex()
    print(f"  anexo en Markdown de {len(annex.splitlines())} líneas; primera línea: {annex.strip().splitlines()[0][:80]}")
    print("python-docx y markdown no están instalados aquí, así que `save` deja .md y .html (el HTML cae a <pre>); con ellos añade el .docx.")


if __name__ == "__main__":
    main()
