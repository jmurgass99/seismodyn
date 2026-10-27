"""
Modal Response Spectrum Analysis for a 3-storey shear building using:
 - BuildingGenerator
 - Eurocode 8 design spectrum (soil C, ag = 0.25 g, type 1)
 - ModalResponseSpectrumAnalysis with SRSS and CQC

Mirrors the workflow of UPC Problems PDF Ex.18 / Ex.19.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dynamicsjm import (
    BuildingGenerator, SeismicCode,
    ModalResponseSpectrumAnalysis,
)


def main():
    print("=== UPC Ex.18-style MRSA on a 3-storey building ===")
    # Storey masses 200, 150, 100 tons; inter-storey stiffness 3 / 2 / 1 e7 N/m
    masses = np.array([2e5, 1.5e5, 1e5])
    stiffs = np.array([3e7, 2e7, 1e7])
    storey_h = np.array([3.0, 6.0, 9.0])  # m from base

    building = BuildingGenerator.create_shear_building(
        n_stories=3,
        mass_per_floor=masses,
        stiffness_per_floor=stiffs,
        damping_ratio=0.05,
    )
    modal = building.compute_modal_properties()
    print(f"Periods : {modal['periods']}")
    print(f"Meff %  : {modal['meff_percentage']}")

    # Eurocode 8 design spectrum
    p, sa_g = SeismicCode.ec8_elastic_spectrum(ag=0.25, soil="C", spectrum_type=1)
    sa_func = lambda T: float(np.interp(T, p, sa_g)) * 9.80665  # g -> m/s^2

    mrsa = ModalResponseSpectrumAnalysis(
        building, sa_func, damping=0.05, storey_heights=storey_h)
    res_srss = mrsa.run("SRSS")
    res_cqc  = mrsa.run("CQC")

    print("\n--- Modal periods & Sa(T) ---")
    for T, Sa in zip(res_srss["periods"], res_srss["Sa"]):
        print(f"  T = {T:.3f} s -> Sa = {Sa:.3f} m/s^2 ({Sa/9.80665:.3f} g)")

    print("\n--- Storey peak displacements (mm) ---")
    print(f"  SRSS : {res_srss['u_comb']*1e3}")
    print(f"  CQC  : {res_cqc['u_comb']*1e3}")

    print("\n--- Storey shears (kN) ---")
    print(f"  SRSS : {res_srss['V_comb']/1e3}")
    print(f"  CQC  : {res_cqc['V_comb']/1e3}")

    print(f"\nBase shear: SRSS {res_srss['base_shear']/1e3:.1f} kN | "
          f"CQC {res_cqc['base_shear']/1e3:.1f} kN")
    print(f"Overturning moment: SRSS {res_srss['overturning_moment']/1e3:.1f} kN.m")

    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    ax[0].plot(p, sa_g, label="EC8 elastic, soil C")
    ax[0].set_xlabel("Period T [s]")
    ax[0].set_ylabel("Sa/g")
    ax[0].grid(True)
    ax[0].legend()
    ax[0].set_title("Design spectrum")

    floors = np.arange(1, 4)
    ax[1].plot(res_srss["u_comb"] * 1e3, floors, "o-", label="SRSS")
    ax[1].plot(res_cqc["u_comb"]  * 1e3, floors, "s-", label="CQC")
    ax[1].set_xlabel("Floor displacement [mm]")
    ax[1].set_ylabel("Floor")
    ax[1].set_title("Modal response")
    ax[1].grid(True)
    ax[1].legend()

    # JM_EXAMPLES_OUT_DIR: los tests escriben en tmp (antes reescribian el PNG versionado).
    out = os.path.join(os.environ.get("JM_EXAMPLES_OUT_DIR") or ROOT, "mrsa_demo.png")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
