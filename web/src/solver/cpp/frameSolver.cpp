// frameSolver.cpp — C++ WebAssembly kernel for SeismoDyn 2D/3D frame Newmark-beta
// and Euler-Bernoulli flexural stiffness evaluation.
// Compile with Emscripten:
//   emcc frameSolver.cpp -o built/frameSolver.wasm -O3 -s STANDALONE_WASM --no-entry
//     -s EXPORTED_FUNCTIONS=_newmarkEffectiveStiffness,_beamFlexuralStiffness

extern "C" {

// Computes effective Newmark-beta stiffness contribution:
//   k_eff = k + (1 / (beta * dt * dt)) * m + (gamma / (beta * dt)) * c
double newmarkEffectiveStiffness(
    double k,
    double m,
    double c,
    double dt,
    double beta,
    double gamma
) {
    double dt2 = dt * dt;
    double c0 = 1.0 / (beta * dt2);
    double c1 = gamma / (beta * dt);
    return k + c0 * m + c1 * c;
}

// Computes Euler-Bernoulli shear stiffness term 12 * E * I / L^3
double beamFlexuralStiffness(double E, double I, double L) {
    double L3 = L * L * L;
    return (12.0 * E * I) / L3;
}

}
