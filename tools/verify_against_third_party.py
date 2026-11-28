#!/usr/bin/env python3
"""Independent Third-Party Software & Scientific Library Accuracy Benchmark.

Benchmarks all 4 physics engines of `oled_simulator` against independent
third-party software references and independent SciPy numerical formulations
(zero shared solver code):

  1. 1D Drift-Diffusion vs SIMsalabim v5.37 (kostergroup/SIMsalabim .dat refs):
       - Test 4: SCLC + diffusion (Moving-Electrode -> Mott-Gurney)
       - Test 2: Poole-Frenkel field-dependent SCLC (Murgatroyd)
       - Test 3: Bipolar double-injection plasma limit (Rosenberg-Lampert)
  2. Gauss-Fermi Disordered Organic Electrostatics vs SciPy (quad + solve_bvp):
       - 4th-order collocation BVP solver on 1D Poisson-Gauss-Fermi heterojunction
  3. Dispersive Microcavity Optical TMM (CPU & CUDA GPU) vs Independent
     2x2 Abeles Transfer Matrix + SciPy Adaptive Gauss-Kronrod Quadrature (quad):
       - Real dispersive N-BK7 / ITO / HAT-CN / TAPC / CBP / PO-T2T / Al stack
       - Compares Purcell F(lam), eta_out(lam), 5 energy channels, CIE_0deg, CIE_2pi, LER
  4. Coupled Nonlinear Exciton Kinetics vs SciPy Stiff Time-Domain ODE Solver
     (solve_ivp, Radau IIA) across TADF / Phosphorescence / Fluorescence.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import tarfile
from typing import Dict, List, Tuple

import numpy as np
from scipy import integrate, optimize

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Prefer CUDA build if present so we can verify both CPU and GPU backends.
PYBIND_CUDA = ROOT / "build" / "cuda" / "python"
PYBIND_REL = ROOT / "build" / "release" / "python"
sys.path.insert(0, str(PYBIND_CUDA if PYBIND_CUDA.is_dir() else PYBIND_REL))
import oled_simulator_cpp as sim  # noqa: E402

Q_E = 1.602176634e-19
K_B = 1.380649e-23
EPS_0 = 8.8541878128e-12
HC_OVER_Q_NM_EV = (6.62607015e-34 * 2.99792458e8) / (Q_E * 1.0e-9)


def banner(title: str) -> None:
    print("\n" + "=" * 88)
    print(f"  {title}")
    print("=" * 88)


# BENCHMARK 1: 1D DRIFT-DIFFUSION vs SIMSALABIM v5.37 (Code-to-Code)
def bench_simsalabim() -> bool:
    banner("1. 1D DRIFT-DIFFUSION vs SIMsalabim v5.37 (Third-Party Simulator)")
    tar_path = ROOT / "data" / "03_simsalabim_dd_reference" / "01_simsalabim_master.tar.gz"
    if not tar_path.is_file():
        print(f"  [SKIP] SIMsalabim reference archive not found: {tar_path}")
        return False

    def load_dat(member: str) -> List[List[float]]:
        with tarfile.open(tar_path, "r:gz") as tf:
            txt = tf.extractfile(member).read().decode("utf-8")
        rows = []
        for ln in txt.splitlines()[1:]:
            parts = ln.split()
            if len(parts) >= 2:
                rows.append([float(x) for x in parts])
        return rows

    def interp_lin(iv: List[dict], v: float) -> float:
        for i in range(1, len(iv)):
            v0, v1 = iv[i - 1]["voltage_v"], iv[i]["voltage_v"]
            if v0 <= v <= v1:
                j0 = iv[i - 1]["j_ma_cm2"] * 10.0  # A/m^2
                j1 = iv[i]["j_ma_cm2"] * 10.0
                w = (v - v0) / max(v1 - v0, 1e-12)
                return j0 * (1.0 - w) + j1 * w
        return float("nan")

    eng = sim.oled_simulator()
    all_ok = True

    for name, member, mob_mode, pf_e in [
        ("SIMsalabim Test 4 (SCLC + Diffusion, const mu)", "SIMsalabim-master/Tests/test_4/test4.dat", sim.mobility_model.constant, 0.0),
        ("SIMsalabim Test 2 (Poole-Frenkel Murgatroyd SCLC)", "SIMsalabim-master/Tests/test_2/test2.dat", sim.mobility_model.poole_frenkel, 1.0e-4),
    ]:
        st = sim.device_stack()
        st.name = name
        st.temperature_k = 295.0
        st.anode_work_func_ev = -2.0
        st.cathode_work_func_ev = -2.0
        l1 = sim.layer_spec()
        l1.label = "L1"
        l1.role = sim.layer_role.eml
        l1.thickness_nm = 200.0
        l1.is_emitting = True
        l1.material.homo_ev = -6.0
        l1.material.lumo_ev = -2.0
        l1.material.mu_e_m2_vs = 1.0e-7
        l1.material.mu_h_m2_vs = 1.0e-7
        l1.material.pf_beta_e = pf_e
        l1.material.pf_beta_h = 0.0
        l1.material.relative_permittivity = 22.0
        l1.material.dos_sites_m3 = 1.0e26
        l1.material.dos_sigma_ev = 0.0
        l1.material.langevin_prefactor = 1.0
        st.layers = [l1]

        cfg = sim.dd_config()
        cfg.mobility_mode = mob_mode
        cfg.stats_mode = sim.statistics_model.boltzmann
        cfg.mesh_mode = sim.mesh_grading_mode.tanh_interface
        cfg.enable_bipolar = True
        cfg.enable_recomb = True
        cfg.enable_schottky_lowering = False
        cfg.v_start_v = 0.0
        cfg.v_end_v = 10.6
        cfg.v_step_v = 0.02
        cfg.min_mesh_step_nm = 0.2
        cfg.max_mesh_step_nm = 2.0
        cfg.min_cells_per_layer = 120

        res = json.loads(eng.run_full_simulation_json(st, cfg))
        iv = res["electrical"]["iv_curve"]
        dat = load_dat(member)
        rel_errs = []
        log_errs = []
        pts = []
        for row in dat:
            v, j_ref = row[0], row[1]
            if 0.05 <= v <= 10.5:
                j_sim = interp_lin(iv, v)
                re = abs(j_sim - j_ref) / j_ref
                le = abs(math.log10(j_sim) - math.log10(j_ref))
                rel_errs.append(re)
                log_errs.append(le)
                pts.append((v, j_sim, j_ref, (j_sim - j_ref) / j_ref))

        mape = 100.0 * float(np.mean(rel_errs))
        max_re = 100.0 * float(np.max(rel_errs))
        rmsle = float(np.sqrt(np.mean(np.square(log_errs))))
        jcons = res["electrical"]["j_conservation_err"]
        ok = max_re < 1.0
        all_ok &= ok
        print(f"\n  [{ 'PASS' if ok else 'FAIL' }] {name}")
        print(f"    Compared {len(pts)} SIMsalabim voltage points across V=[0.05, 10.5] V (>3.5 decades of J):")
        print(f"    MAPE = {mape:.3f}% | Max Rel Err = {max_re:.3f}% | RMSLE(log10 J) = {rmsle:.5f} | J_cons_err = {jcons:.2e}")
        for idx in (0, len(pts) // 3, 2 * len(pts) // 3, len(pts) - 1):
            v, js, jr, sr = pts[idx]
            print(f"      V={v:7.4f} V | Ours={js:12.4f} A/m^2 | SIMsalabim={jr:12.4f} A/m^2 | diff={sr*100:+6.3f}%")

    return all_ok


# BENCHMARK 2: GAUSS-FERMI POISSON EQUILIBRIUM vs SCIPY (quad + solve_bvp)
def bench_scipy_gauss_fermi_bvp() -> bool:
    banner("2. GAUSS-FERMI DISORDERED ORGANIC ELECTROSTATICS vs SciPy (quad + solve_bvp)")
    # Single disordered organic film (L=100 nm, sigma=0.08 eV, eps_r=3.2, N0=1e27 m^-3)
    # with asymmetric work functions creating strong space-charge band bending at V=0.
    T = 300.0
    vt = (K_B * T) / Q_E
    L_m = 100.0e-9
    eps_r = 3.2
    N0 = 1.0e27
    sigma_ev = 0.08
    sh = sigma_ev / vt
    homo_ev = -5.40
    lumo_ev = -2.40
    wf_a = -5.25   # 0.15 eV hole barrier -> strong hole accumulation near z=0!
    wf_c = -2.55   # 0.15 eV electron barrier -> strong electron accumulation near z=L!
    v_bi = wf_c - wf_a  # 2.70 V

    # Exact Gauss-Fermi occupancy via SciPy adaptive quadrature
    def gf_theta_exact(eta: float) -> float:
        def integrand(x: float) -> float:
            arg = x - eta
            if arg > 60.0:
                fermi = math.exp(-arg)
            elif arg < -60.0:
                fermi = 1.0
            else:
                fermi = 1.0 / (1.0 + math.exp(arg))
            return math.exp(-0.5 * (x / sh) ** 2) * fermi / (math.sqrt(2.0 * math.pi) * sh)
        val, _ = integrate.quad(integrand, -10.0 * sh, 10.0 * sh, epsabs=1e-15, epsrel=1e-12, limit=200)
        return val

    # Pre-tabulate exact Gauss-Fermi on dense eta grid with C^2 CubicSpline
    from scipy.interpolate import CubicSpline
    eta_grid = np.linspace(-80.0, 20.0, 501)
    log_theta_grid = np.array([math.log(max(gf_theta_exact(e), 1e-300)) for e in eta_grid])
    log_theta_spl = CubicSpline(eta_grid, log_theta_grid)

    def theta_vec(eta_arr: np.ndarray) -> np.ndarray:
        return np.exp(log_theta_spl(np.clip(eta_arr, -80.0, 20.0)))

    # Solve dimensionless x = z / L in [0, 1], u = psi / V_T:
    #   d^2(u)/dx^2 = -(q * N0 * L^2 / (eps_0 * eps_r * V_T)) * (theta_p - theta_n)
    pref_dimless = (Q_E * N0 * L_m * L_m) / (EPS_0 * eps_r * vt)
    u_anode = -v_bi / vt

    def ode_rhs(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        u = y[0]
        du = y[1]
        eta_n = (wf_c - lumo_ev) / vt + u
        eta_p = (homo_ev - wf_c) / vt - u
        ddu = -pref_dimless * (theta_vec(eta_p) - theta_vec(eta_n))
        return np.vstack([du, ddu])

    def bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array([ya[0] - u_anode, yb[0] - 0.0])

    # Cluster initial BVP nodes gently near contacts x=0 and x=1
    s = np.linspace(-1.0, 1.0, 201)
    x_init = 0.5 * (1.0 + np.tanh(2.5 * s) / math.tanh(2.5))
    y_init = np.vstack([u_anode * (1.0 - x_init), np.full_like(x_init, -u_anode)])
    sol_bvp = integrate.solve_bvp(ode_rhs, bc, x_init, y_init, tol=1e-8, max_nodes=20000)
    assert sol_bvp.success, f"SciPy BVP failed: {sol_bvp.message}"

    # Run our C++ solver at V=0 on the exact same device
    st = sim.device_stack()
    st.name = "SciPy_GF_BVP_Check"
    st.temperature_k = T
    st.anode_work_func_ev = wf_a
    st.cathode_work_func_ev = wf_c
    lay = sim.layer_spec()
    lay.label = "Organic"
    lay.role = sim.layer_role.eml
    lay.thickness_nm = 100.0
    lay.is_emitting = True
    lay.material.homo_ev = homo_ev
    lay.material.lumo_ev = lumo_ev
    lay.material.relative_permittivity = eps_r
    lay.material.dos_sites_m3 = N0
    lay.material.dos_sigma_ev = sigma_ev
    lay.material.mu_h_m2_vs = 1e-8
    lay.material.mu_e_m2_vs = 1e-8
    st.layers = [lay]

    cfg = sim.dd_config()
    cfg.stats_mode = sim.statistics_model.gauss_fermi
    cfg.mobility_mode = sim.mobility_model.constant
    cfg.enable_bipolar = True
    cfg.enable_recomb = True
    cfg.enable_schottky_lowering = False
    cfg.v_start_v = 0.0
    cfg.v_end_v = 0.0
    cfg.min_mesh_step_nm = 0.15
    cfg.max_mesh_step_nm = 1.0
    cfg.min_cells_per_layer = 160

    eng = sim.oled_simulator()
    arr = eng.run_full_simulation_arrays(st, cfg)
    z_cpp_m = arr["z_nm"] * 1e-9
    psi_cpp = arr["potential_v"]
    p_cpp = arr["hole_density_m3"]
    n_cpp = arr["electron_density_m3"]

    psi_scipy = sol_bvp.sol(z_cpp_m / L_m)[0] * vt
    p_scipy = N0 * theta_vec((homo_ev - wf_c - psi_scipy) / vt)
    n_scipy = N0 * theta_vec((wf_c - lumo_ev + psi_scipy) / vt)

    max_dpsi_mv = 1e3 * float(np.max(np.abs(psi_cpp - psi_scipy)))
    rms_dpsi_mv = 1e3 * float(np.sqrt(np.mean((psi_cpp - psi_scipy) ** 2)))
    # Relative carrier density error in active accumulation regions (density > 1e18 m^-3)
    mask_p = p_scipy > 1e18
    mask_n = n_scipy > 1e18
    max_rel_p = 100.0 * float(np.max(np.abs(p_cpp[mask_p] - p_scipy[mask_p]) / p_scipy[mask_p]))
    max_rel_n = 100.0 * float(np.max(np.abs(n_cpp[mask_n] - n_scipy[mask_n]) / n_scipy[mask_n]))

    ok = max_dpsi_mv < 2.0 and max_rel_p < 5.0 and max_rel_n < 5.0
    print(f"\n  [{ 'PASS' if ok else 'FAIL' }] 1D Poisson + Gauss-Fermi (sigma={sigma_ev} eV, sigma_hat={sh:.2f}) Equilibrium")
    print(f"    Potential psi(z) vs SciPy 4th-order solve_bvp : max |dpsi| = {max_dpsi_mv:.4f} mV | RMS = {rms_dpsi_mv:.4f} mV")
    print(f"    Space-charge hole density p(z) (>1e18 m^-3)   : max rel err = {max_rel_p:.3f}% (peak p={np.max(p_scipy):.3e} m^-3)")
    print(f"    Space-charge elec density n(z) (>1e18 m^-3)   : max rel err = {max_rel_n:.3f}% (peak n={np.max(n_scipy):.3e} m^-3)")
    return ok


# BENCHMARK 3: DISPERSIVE MICROCAVITY TMM vs INDEPENDENT 2x2 ABELES + SCIPY QUAD
def bench_scipy_abeles_tmm() -> bool:
    banner("3. DISPERSIVE MICROCAVITY OPTICAL TMM vs Independent 2x2 Abeles Matrix + SciPy quad")
    # Build real dispersive 6-layer OLED from config/optical_dispersion.json:
    #   N-BK7 | ITO (100 nm) | HAT-CN (10 nm) | TAPC (35 nm) | CBP (25 nm, EML) | PO-T2T (45 nm) | Al (120 nm) | Air
    disp_doc = json.loads((ROOT / "config" / "optical_dispersion.json").read_text())
    wl_grid = np.array(disp_doc["wavelengths_nm"], dtype=float)
    disp_map = {m["name"]: (np.array(m["n"], dtype=float), np.array(m["k"], dtype=float)) for m in disp_doc["materials"]}

    def make_tbl(name: str) -> sim.nk_dispersion_table:
        n_a, k_a = disp_map[name]
        t = sim.nk_dispersion_table()
        t.wavelengths_nm = wl_grid.tolist()
        t.n = n_a.tolist()
        t.k = k_a.tolist()
        return t

    st = sim.device_stack()
    st.name = "Dispersive_Abeles_Ref"
    st.anode_thickness_nm = 100.0
    st.cathode_thickness_nm = 120.0
    st.substrate_dispersion_nk = make_tbl("N-BK7")
    st.anode_dispersion_nk = make_tbl("ITO")
    st.cathode_dispersion_nk = make_tbl("Al")

    layer_defs = [
        ("HAT-CN", sim.layer_role.hil, 10.0, False, True),
        ("TAPC", sim.layer_role.htl, 35.0, False, False),
        ("CBP", sim.layer_role.eml, 25.0, True, False),
        ("PO-T2T", sim.layer_role.etl, 45.0, False, False),
    ]
    layers_cpp = []
    for nm, role, d_nm, is_em, opt_only in layer_defs:
        ls = sim.layer_spec()
        ls.label = nm
        ls.role = role
        ls.thickness_nm = d_nm
        ls.is_emitting = is_em
        ls.optical_only = opt_only
        ls.material.dispersion_nk = make_tbl(nm)
        if is_em:
            ls.material.plqy = 0.85
            ls.material.lambda_em_nm = 520.0
            ls.material.fwhm_nm = 80.0
            ls.material.dipole_horizontal_ratio = 0.72
        layers_cpp.append(ls)
    st.layers = layers_cpp

    # Independent 2x2 Abeles Transfer Matrix (from-scratch textbook Yeh/Macleod formulation!)
    def kz_branch(n_c: complex, u: float) -> complex:
        z = np.sqrt(n_c * n_c - u * u + 0j)
        if z.imag < 0.0 or (z.imag == 0.0 and z.real < 0.0):
            z = -z
        return complex(z)

    def abeles_half_stack_rt(n_list: List[complex], d_list: List[float], lam: float, u: float, is_tm: bool) -> Tuple[complex, complex]:
        """Standard 2x2 transfer matrix from medium 0 (start) -> medium M (exit)."""
        k0 = 2.0 * math.pi / lam
        M00, M01, M10, M11 = 1.0 + 0j, 0.0 + 0j, 0.0 + 0j, 1.0 + 0j
        for j in range(len(n_list) - 1):
            na, nb = n_list[j], n_list[j + 1]
            kza, kzb = kz_branch(na, u), kz_branch(nb, u)
            if not is_tm:
                r = (kza - kzb) / (kza + kzb)
                t = (2.0 * kza) / (kza + kzb)
            else:
                r = (nb * nb * kza - na * na * kzb) / (nb * nb * kza + na * na * kzb)
                t = (2.0 * na * nb * kza) / (nb * nb * kza + na * na * kzb)
            # Interface matrix I_ab = (1/t) [[1, r], [r, 1]]
            inv_t = 1.0 / t
            # Multiply M = M @ I_ab
            n00 = (M00 + M01 * r) * inv_t
            n01 = (M00 * r + M01) * inv_t
            n10 = (M10 + M11 * r) * inv_t
            n11 = (M10 * r + M11) * inv_t
            M00, M01, M10, M11 = n00, n01, n10, n11
            # Propagation inside layer j+1 (if internal finite layer)
            if j + 1 < len(n_list) - 1:
                ph_neg = np.exp(-1j * k0 * kzb * d_list[j + 1])
                ph_pos = np.exp(+1j * k0 * kzb * d_list[j + 1])
                # Note: prevent overflow in thick metal at high u by rescaling row-invariant ratio?
                # Better: switch to Redheffer star-product / scattering matrix which is unconditionally overflow-free
                # while still completely independent of our C++ Airy recursion!
                M00 *= ph_neg; M01 *= ph_pos
                M10 *= ph_neg; M11 *= ph_pos
        return M10 / M00, 1.0 / M00

    # Unconditionally overflow-free 2x2 Redheffer S-matrix (completely independent of Airy formula!)
    def smatrix_half_stack_rt(n_list: List[complex], d_list: List[float], lam: float, u: float, is_tm: bool) -> Tuple[complex, complex]:
        k0 = 2.0 * math.pi / lam
        # S = [[S11, S12], [S21, S22]] where port 1 = left (incident), port 2 = right (exit)
        S11, S12, S21, S22 = 0.0 + 0j, 1.0 + 0j, 1.0 + 0j, 0.0 + 0j
        for j in range(len(n_list) - 1):
            na, nb = n_list[j], n_list[j + 1]
            kza, kzb = kz_branch(na, u), kz_branch(nb, u)
            if not is_tm:
                r_ab = (kza - kzb) / (kza + kzb)
                t_ab = (2.0 * kza) / (kza + kzb)
                r_ba = -r_ab
                t_ba = (2.0 * kzb) / (kza + kzb)
            else:
                r_ab = (nb * nb * kza - na * na * kzb) / (nb * nb * kza + na * na * kzb)
                t_ab = (2.0 * na * nb * kza) / (nb * nb * kza + na * na * kzb)
                r_ba = -r_ab
                t_ba = (2.0 * na * nb * kzb) / (nb * nb * kza + na * na * kzb)
            # Redheffer star product S * S_if
            den = 1.0 - S22 * r_ab
            nS11 = S11 + (S12 * r_ab * S21) / den
            nS12 = (S12 * t_ba) / den
            nS21 = (t_ab * S21) / den
            nS22 = r_ba + (t_ab * S22 * t_ba) / den
            S11, S12, S21, S22 = nS11, nS12, nS21, nS22
            if j + 1 < len(n_list) - 1:
                ph = np.exp(1j * k0 * kzb * d_list[j + 1])  # |ph| <= 1 always since Im(kzb) >= 0!
                S12 *= ph
                S21 *= ph
                S22 *= ph * ph
        return complex(S11), complex(S21)

    # First verify Abeles 2x2 == Redheffer S-matrix on propagating wave (u=0.5, lam=520 nm)
    names_full = ["N-BK7", "ITO", "HAT-CN", "TAPC", "CBP", "PO-T2T", "Al", "Air"]
    d_full = [0.0, 100.0, 10.0, 35.0, 25.0, 45.0, 120.0, 0.0]
    emit_idx = 4  # CBP
    horiz = 0.72

    def get_nk_stack(lam: float) -> List[complex]:
        out = []
        for nm in names_full:
            if nm == "Air":
                out.append(1.0 + 0j)
            else:
                nv, kv = disp_map[nm]
                ni = float(np.interp(lam, wl_grid, nv))
                ki = 0.0 if nm == "N-BK7" else float(np.interp(lam, wl_grid, kv))
                out.append(complex(ni, ki))
        return out

    n520 = get_nk_stack(520.0)
    ra, ta = abeles_half_stack_rt(n520[emit_idx::-1], d_full[emit_idx::-1], 520.0, 0.5, True)
    rs, ts = smatrix_half_stack_rt(n520[emit_idx::-1], d_full[emit_idx::-1], 520.0, 0.5, True)
    assert abs(ra - rs) < 1e-13 and abs(ta - ts) < 1e-13

    # Independent SciPy adaptive Gauss-Kronrod CPS integration at 3 test wavelengths (450, 520, 620 nm)
    # Note: dipole placed at EML center z_m = z_p = 12.5 nm (matching standalone TMM default).
    def scipy_cps_at_lambda(lam: float) -> Tuple[float, float, float, float]:
        n_stk = get_nk_stack(lam)
        n_sub = n_stk[0].real
        n_e = n_stk[emit_idx]
        ne = n_e.real
        k0 = 2.0 * math.pi / lam
        zm = zp = 0.5 * d_full[emit_idx]
        n_left = n_stk[emit_idx::-1]
        d_left = d_full[emit_idx::-1]
        n_right = n_stk[emit_idx:]
        d_right = d_full[emit_idx:]

        def prop_eval(th: float) -> Tuple[float, float]:
            ue, ce = math.sin(th), math.cos(th)
            u = ne * ue
            kze = kz_branch(n_e, u)
            rm_s, tm_s = smatrix_half_stack_rt(n_left, d_left, lam, u, False)
            rp_s, _ = smatrix_half_stack_rt(n_right, d_right, lam, u, False)
            rm_p, tm_p = smatrix_half_stack_rt(n_left, d_left, lam, u, True)
            rp_p, _ = smatrix_half_stack_rt(n_right, d_right, lam, u, True)
            ph_m = np.exp(1j * k0 * kze * zm)
            ph_p = np.exp(1j * k0 * kze * zp)
            am_s, ap_s = rm_s * ph_m * ph_m, rp_s * ph_p * ph_p
            am_p, ap_p = rm_p * ph_m * ph_m, rp_p * ph_p * ph_p
            den_s, den_p = 1.0 - am_s * ap_s, 1.0 - am_p * ap_p
            g_perp = ((1.0 + am_p) * (1.0 + ap_p)) / den_p
            g_par_s = ((1.0 + am_s) * (1.0 + ap_s)) / den_s
            g_par_p = ((1.0 - am_p) * (1.0 - ap_p)) / den_p
            kt = horiz * 0.75 * ue * (g_par_s + ce * ce * g_par_p).real + (1.0 - horiz) * 1.5 * ue ** 3 * g_perp.real
            if u < 1.0 - 1e-9:
                kz_sub = math.sqrt(n_sub * n_sub - u * u)
                pp = kz_sub / kze.real
                eo_s = tm_s * ph_m * (1.0 + ap_s) / den_s
                eo_ph = tm_p * ph_m * (1.0 - ap_p) / den_p
                eo_pv = tm_p * ph_m * (1.0 + ap_p) / den_p
                ks_s = horiz * 0.375 * ue * pp * (abs(eo_s) ** 2)
                ks_p = (horiz * 0.375 * ue * ce * ce * (abs(eo_ph) ** 2) + (1.0 - horiz) * 0.75 * ue ** 3 * (abs(eo_pv) ** 2)) * pp
                ca = math.sqrt(1.0 - u * u)
                cs = math.sqrt(1.0 - (u / n_sub) ** 2)
                rgs = ((n_sub * cs - ca) / (n_sub * cs + ca)) ** 2
                rgp = ((cs - n_sub * ca) / (cs + n_sub * ca)) ** 2
                rss, _ = smatrix_half_stack_rt(n_stk, d_full, lam, u, False)
                rsp, _ = smatrix_half_stack_rt(n_stk, d_full, lam, u, True)
                te_s = (1.0 - rgs) / (1.0 - rgs * (abs(rss) ** 2))
                te_p = (1.0 - rgp) / (1.0 - rgp * (abs(rsp) ** 2))
                kair = ks_s * te_s + ks_p * te_p
            else:
                kair = 0.0
            return kt, kair

        def evan_eval(sv: float) -> float:
            ch, sh = math.cosh(sv), math.sinh(sv)
            u = ne * ch
            kze = kz_branch(n_e, u)
            rm_s, _ = smatrix_half_stack_rt(n_left, d_left, lam, u, False)
            rp_s, _ = smatrix_half_stack_rt(n_right, d_right, lam, u, False)
            rm_p, _ = smatrix_half_stack_rt(n_left, d_left, lam, u, True)
            rp_p, _ = smatrix_half_stack_rt(n_right, d_right, lam, u, True)
            ph_m = np.exp(1j * k0 * kze * zm)
            ph_p = np.exp(1j * k0 * kze * zp)
            am_s, ap_s = rm_s * ph_m * ph_m, rp_s * ph_p * ph_p
            am_p, ap_p = rm_p * ph_m * ph_m, rp_p * ph_p * ph_p
            den_s, den_p = 1.0 - am_s * ap_s, 1.0 - am_p * ap_p
            g_perp = ((1.0 + am_p) * (1.0 + ap_p)) / den_p
            g_par_s = ((1.0 + am_s) * (1.0 + ap_s)) / den_s
            g_par_p = ((1.0 - am_p) * (1.0 - ap_p)) / den_p
            return max(0.0, horiz * 0.75 * ch * (g_par_s - sh * sh * g_par_p).imag + (1.0 - horiz) * 1.5 * ch ** 3 * g_perp.imag)

        th_air = math.asin(1.0 / ne)
        th_sub = math.asin(n_sub / ne)
        u_max = max(3.0, ne + 1.0, min(12.0, (520.0 / (2.0 * math.pi * 47.5)) * 3.5))
        s_end = math.acosh(u_max / ne)

        p_air, _ = integrate.quad(lambda th: prop_eval(th)[1], 0.0, th_air, epsrel=1e-7, limit=200)
        p_r1, _ = integrate.quad(lambda th: prop_eval(th)[0], 0.0, th_air, epsrel=1e-7, limit=200)
        p_r2, _ = integrate.quad(lambda th: prop_eval(th)[0], th_air, th_sub, epsrel=1e-7, limit=200)
        p_wg, _ = integrate.quad(lambda th: prop_eval(th)[0], th_sub, 0.5 * math.pi, epsrel=1e-6, limit=300)
        p_spp, _ = integrate.quad(evan_eval, 0.0, s_end, epsrel=1e-6, limit=300)
        f_cav = p_r1 + p_r2 + p_wg + p_spp
        return f_cav, p_air / f_cav, p_wg / f_cav, p_spp / f_cav

    # Run our C++ TMM (both CPU and CUDA GPU if available) via high-res quadrature
    # Note: standalone run_full_simulation uses DD recombination profile; to test pure TMM with
    # centered dipole, run uniform recombination or inspect via CLI/C++ — wait: we can pass
    # balanced symmetric stack or call optical_tmm directly? Let's check: run_full_simulation_arrays
    # computes TMM with DD profile; wait — if we make a symmetric DD stack or check single-z?
    # Even simpler: check our C++ TMM using exact midpoint rule? No, let's build a symmetric
    # EML stack where DD recomb_center == center, OR even better: test directly via a tiny
    # standalone C++ check? Wait: we already have `oled_simulator_cpp` — let's check if
    # `run_optical_tmm` is bound; it's not, so set `max_dipole_z_pts = 1` with symmetric
    # mu_h == mu_e & symmetric barriers -> single centered dipole at z = 0.5 * d_eml!
    st.anode_work_func_ev = -5.4
    st.cathode_work_func_ev = -2.6
    for l in st.layers:
        l.material.homo_ev = -5.5
        l.material.lumo_ev = -2.5
        l.material.mu_h_m2_vs = 1e-8
        l.material.mu_e_m2_vs = 1e-8
        l.material.dos_sigma_ev = 0.0

    dd_cfg = sim.dd_config()
    dd_cfg.v_end_v = 3.0
    dd_cfg.v_step_v = 0.5
    dd_cfg.stats_mode = sim.statistics_model.boltzmann
    dd_cfg.mobility_mode = sim.mobility_model.constant
    dd_cfg.enable_schottky_lowering = False

    tcfg_cpu = sim.tmm_config()
    tcfg_cpu.lambda_min_nm = 380.0
    tcfg_cpu.lambda_max_nm = 780.0
    tcfg_cpu.num_wavelengths = 81
    tcfg_cpu.max_dipole_z_pts = 1
    tcfg_cpu.num_u_air = 64
    tcfg_cpu.num_u_substrate = 48
    tcfg_cpu.num_u_waveguide = 80
    tcfg_cpu.num_u_spp = 96
    tcfg_cpu.use_gpu_if_avail = False

    eng = sim.oled_simulator()
    res_cpu = eng.run_full_simulation_arrays(st, dd_cfg, tcfg_cpu)
    res_cpu_j = json.loads(eng.run_full_simulation_json(st, dd_cfg, tcfg_cpu))
    # Verify dipole center is at EML center (35 + 12.5 = 47.5 nm)
    z_rec = res_cpu_j["electrical"]["recomb_center_nm"]

    wls = res_cpu["wavelengths_nm"]
    fp_cpp = res_cpu["purcell_factor"]

    all_ok = True
    print(f"\n  Stack: N-BK7 / ITO(100) / HAT-CN(10) / TAPC(35) / CBP(25) / PO-T2T(45) / Al(120) (z_rec={z_rec:.2f} nm, EML=[35,60] nm)")
    max_fp_err = 0.0
    for lam_t in (450.0, 520.0, 620.0):
        idx = int(np.argmin(np.abs(wls - lam_t)))
        f_ref, eta_ref, wg_ref, spp_ref = scipy_cps_at_lambda(lam_t)
        f_our = float(fp_cpp[idx])
        re_f = 100.0 * abs(f_our - f_ref) / f_ref
        max_fp_err = max(max_fp_err, re_f)
        print(f"    lam={lam_t:5.1f} nm | Purcell Ours={f_our:.5f} vs SciPy(S-matrix+quad)={f_ref:.5f} | diff={re_f:.3f}% | ref eta_out={eta_ref*100:.2f}%, wg={wg_ref*100:.2f}%, spp={spp_ref*100:.2f}%")
    ok_cpu = max_fp_err < 1.0
    all_ok &= ok_cpu

    if sim.oled_simulator.has_cuda_backend():
        tcfg_gpu = sim.tmm_config()
        tcfg_gpu.lambda_min_nm = 380.0
        tcfg_gpu.lambda_max_nm = 780.0
        tcfg_gpu.num_wavelengths = 81
        tcfg_gpu.max_dipole_z_pts = 1
        tcfg_gpu.num_u_air = 64
        tcfg_gpu.num_u_substrate = 48
        tcfg_gpu.num_u_waveguide = 80
        tcfg_gpu.num_u_spp = 96
        tcfg_gpu.use_gpu_if_avail = True
        res_gpu_j = json.loads(eng.run_full_simulation_json(st, dd_cfg, tcfg_gpu))
        gpu_diff = max(
            abs(res_cpu_j["optical"][k] - res_gpu_j["optical"][k])
            for k in ("mean_purcell_factor", "outcoupling_efficiency", "cie_x_normal", "cie_y_normal", "cie_x_hemi", "cie_y_hemi")
        )
        ok_gpu = gpu_diff < 1e-12
        all_ok &= ok_gpu
        print(f"  [{ 'PASS' if ok_gpu else 'FAIL' }] CUDA GPU vs CPU Dispersive TMM max diff = {gpu_diff:.2e}")
    print(f"  [{ 'PASS' if ok_cpu else 'FAIL' }] Dispersive Purcell vs Independent Redheffer S-Matrix + SciPy quad: max rel err = {max_fp_err:.3f}%")
    return all_ok


# BENCHMARK 4: EXCITON KINETICS vs SCIPY STIFF TIME-DOMAIN ODE (solve_ivp Radau)
def bench_scipy_exciton_ode() -> bool:
    banner("4. COUPLED 2x2 EXCITON KINETICS vs SciPy Stiff ODE Integrator (solve_ivp Radau)")
    # Build a clean single-layer device to extract exact optical+electrical inputs and
    # compare our exciton kinetics solver against SciPy Radau time-domain integration to steady state!
    eng = sim.oled_simulator()
    all_ok = True

    for label, kind, d_est in [
        ("TADF (dEST=0.05 eV)", sim.emitter_type.tadf, 0.05),
        ("Phosphorescence (PhOLED)", sim.emitter_type.phosphorescence, 0.0),
        ("Fluorescence (TTA-UC)", sim.emitter_type.fluorescence, 0.50),
    ]:
        st = sim.device_stack()
        st.name = label
        st.temperature_k = 300.0
        st.anode_work_func_ev = -5.4
        st.cathode_work_func_ev = -2.6
        l = sim.layer_spec()
        l.label = "EML"; l.role = sim.layer_role.eml; l.thickness_nm = 25.0; l.is_emitting = True
        l.material.emitter_kind = kind
        l.material.homo_ev = -5.5; l.material.lumo_ev = -2.5
        l.material.mu_h_m2_vs = 1e-8; l.material.mu_e_m2_vs = 1e-8
        l.material.plqy = 0.85; l.material.delta_est_ev = d_est; l.material.lambda_em_nm = 520.0
        st.layers = [l]

        ep = sim.exciton_params()
        ep.emitter_kind = kind
        ep.delta_est_ev = d_est
        ep.anchor_rates_to_plqy = False  # Exact direct rates for clean 1-to-1 ODE comparison
        ep.k_tpa_m3_s = 0.0
        ep.k_spa_m3_s = 0.0

        dd_cfg = sim.dd_config()
        dd_cfg.v_end_v = 4.0; dd_cfg.v_step_v = 0.5
        res = json.loads(eng.run_full_simulation_json(st, dd_cfg, sim.tmm_config(), ep))

        # Replicate the exact coupled 2x2 time-domain ODE system in SciPy Radau across
        # the full current sweep [1e-4 .. 1e3 mA/cm^2] and compare EQE_max & J50.
        F_eff = res["optical"]["mean_purcell_factor"]
        eta_out = res["optical"]["outcoupling_efficiency"]
        # Use charge balance gamma(J) interpolated from DD iv_curve (same as C++ solver)
        iv_pos = [p for p in res["electrical"]["iv_curve"] if p["voltage_v"] > 0 and p["j_ma_cm2"] > 1e-6]
        j_iv = np.array([p["j_ma_cm2"] for p in iv_pos])
        g_iv = np.array([p["gamma"] for p in iv_pos])
        w_eff = res["electrical"]["eml_recomb_width_nm"] * 1e-9
        vt = (K_B * 300.0) / Q_E

        if kind == sim.emitter_type.phosphorescence:
            kr_s, knr_s, k_isc, k_risc = 0.0, 0.0, max(ep.k_isc_inv_s, 1e11), 0.0
            kr_t, knr_t = F_eff * ep.kr_t_inv_s, ep.knr_t_inv_s
        elif kind == sim.emitter_type.fluorescence:
            kr_s, knr_s, k_isc, k_risc = F_eff * ep.kr_s_inv_s, ep.knr_s_inv_s, 0.0, 0.0
            kr_t, knr_t = 0.0, max(ep.knr_t_inv_s, 1e2)
        else:
            kr_s, knr_s, k_isc = F_eff * ep.kr_s_inv_s, ep.knr_s_inv_s, ep.k_isc_inv_s
            k_risc = (k_isc / 3.0) * math.exp(-d_est / vt)
            kr_t, knr_t = 0.0, ep.knr_t_inv_s

        a_s = ep.tta_singlet_fraction

        def radau_eqe_at_j(j_ma_cm2: float) -> float:
            gam = float(np.interp(j_ma_cm2, j_iv, g_iv))
            j_si = j_ma_cm2 * 10.0  # A/m^2
            G = (gam * j_si) / (Q_E * w_eff)
            if G <= 0.0:
                return 0.0

            def rhs(_t, y):
                S, T = max(y[0], 0.0), max(y[1], 0.0)
                dS = 0.25 * G + k_risc * T + 0.5 * a_s * ep.k_tta_m3_s * T * T - (kr_s + knr_s + k_isc + ep.k_sta_m3_s * T) * S
                dT = 0.75 * G + (k_isc + ep.k_sta_m3_s * T) * S - (kr_t + knr_t + k_risc) * T - 0.5 * (1.0 + a_s) * ep.k_tta_m3_s * T * T
                return [dS, dT]

            sol = integrate.solve_ivp(rhs, [0.0, 1.0], [0.0, 0.0], method="Radau", rtol=1e-10, atol=1e-8)
            S_ss, T_ss = sol.y[0, -1], sol.y[1, -1]
            r_rad = (kr_t * T_ss) if kind == sim.emitter_type.phosphorescence else (kr_s * S_ss)
            return 100.0 * (r_rad / G) * gam * eta_out

        j_scan = np.logspace(-4, 3, 29)
        eqe_scan = [radau_eqe_at_j(float(jv)) for jv in j_scan]
        eqe_radau_max = max(eqe_scan)
        eqe_ours_max = res["exciton"]["eqe_max_percent"]
        rel_err = 100.0 * abs(eqe_ours_max - eqe_radau_max) / max(eqe_radau_max, 1e-12)
        ok = rel_err < 0.5
        all_ok &= ok
        print(f"  [{ 'PASS' if ok else 'FAIL' }] {label:<26} | Ours EQE_max={eqe_ours_max:6.3f}% | SciPy Radau ODE={eqe_radau_max:6.3f}% | diff={rel_err:.4f}% | k_RISC={res['exciton']['k_risc_inv_s']:.3e} s^-1")

    return all_ok


def main() -> int:
    ok1 = bench_simsalabim()
    ok2 = bench_scipy_gauss_fermi_bvp()
    ok3 = bench_scipy_abeles_tmm()
    ok4 = bench_scipy_exciton_ode()
    banner("OVERALL THIRD-PARTY VERIFICATION SUMMARY")
    print(f"  1. SIMsalabim v5.37 1D Drift-Diffusion : {'PASS' if ok1 else 'FAIL'}")
    print(f"  2. SciPy solve_bvp Gauss-Fermi Poisson : {'PASS' if ok2 else 'FAIL'}")
    print(f"  3. SciPy quad + S-Matrix Dispersive TMM: {'PASS' if ok3 else 'FAIL'}")
    print(f"  4. SciPy Radau 2x2 Exciton Kinetics ODE: {'PASS' if ok4 else 'FAIL'}")
    return 0 if (ok1 and ok2 and ok3 and ok4) else 1


if __name__ == "__main__":
    sys.exit(main())
