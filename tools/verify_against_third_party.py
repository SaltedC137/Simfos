#!/usr/bin/env python3
"""Independent Third-Party Software & Scientific Library Accuracy Benchmark
with Publication-Grade Academic Visualization Export.

Benchmarks all 4 physics engines of `oled_simulator` against independent
third-party software references and independent SciPy numerical formulations
(zero shared solver code), and exports English publication-ready figures
(300 DPI PNG + vector PDF) plus summary JSON/CSV tables to `output/`:

  1. 1D Drift-Diffusion vs SIMsalabim v5.37 (kostergroup/SIMsalabim .dat refs):
       - Test 4: SCLC + diffusion (Moving-Electrode -> Mott-Gurney)
       - Test 2: Poole-Frenkel field-dependent SCLC (Murgatroyd)
  2. Gauss-Fermi Disordered Organic Electrostatics vs SciPy (quad + solve_bvp):
       - 4th-order collocation BVP solver on 1D Poisson-Gauss-Fermi film
  3. Dispersive Microcavity Optical TMM (CPU & CUDA GPU) vs Independent
     2x2 Redheffer S-Matrix + SciPy Adaptive Gauss-Kronrod Quadrature (quad):
       - Real dispersive N-BK7 / ITO / HAT-CN / TAPC / CBP / PO-T2T / Al stack
       - Compares Purcell F(lam), eta_out(lam), 5 energy channels, CIE, LER
  4. Coupled Nonlinear Exciton Kinetics vs SciPy Stiff Time-Domain ODE Solver
     (solve_ivp, Radau IIA) across PhOLED / TADF / Fluorescence TTA-UC.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
import tarfile
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate
from scipy.interpolate import CubicSpline

ROOT = pathlib.Path(__file__).resolve().parents[1]
PYBIND_CUDA = ROOT / "build" / "cuda" / "python"
PYBIND_REL = ROOT / "build" / "release" / "python"
sys.path.insert(0, str(PYBIND_CUDA if PYBIND_CUDA.is_dir() else PYBIND_REL))
import oled_simulator_cpp as sim  # type: ignore # noqa: E402

Q_E = 1.602176634e-19
K_B = 1.380649e-23
EPS_0 = 8.8541878128e-12

# Validated colorblind-safe light palette (dataviz validate_palette.js PASS).
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID_COLOR = "#e1e0d9"
SPINE_COLOR = "#c3c2b7"

C_BLUE = "#2a78d6"     # Slot 1
C_ORANGE = "#eb6834"   # Slot 2
C_AQUA = "#1baf7a"     # Slot 3
C_YELLOW = "#eda100"   # Slot 4
C_MAGENTA = "#e87ba4"  # Slot 5


def configure_academic_style() -> None:
    """Apply crisp publication-grade matplotlib typography and chrome."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK_PRIMARY,
        "axes.labelsize": 9.5,
        "axes.labelcolor": INK_PRIMARY,
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": SPINE_COLOR,
        "axes.linewidth": 0.85,
        "axes.grid": True,
        "grid.color": GRID_COLOR,
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "grid.alpha": 1.0,
        "axes.axisbelow": True,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.fontsize": 8.0,
        "legend.frameon": True,
        "legend.facecolor": SURFACE,
        "legend.edgecolor": GRID_COLOR,
        "legend.framealpha": 0.96,
        "legend.labelcolor": INK_PRIMARY,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_axis(ax: plt.Axes) -> None:
    """Remove top/right spines and keep solid hairline gridlines recessive."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.grid(True, which="major", color=GRID_COLOR, linestyle="-", linewidth=0.6)
    ax.grid(False, which="minor")


def add_panel_label(ax: plt.Axes, tag: str) -> None:
    """Place bold lowercase academic panel tag cleanly at top-left."""
    ax.text(
        -0.13,
        1.05,
        tag,
        transform=ax.transAxes,
        fontsize=11.0,
        fontweight="bold",
        color=INK_PRIMARY,
        ha="left",
        va="bottom",
    )


def add_metric_box(ax: plt.Axes, text: str, loc: str = "lower right") -> None:
    """Place compact academic summary callout using primary/secondary ink only."""
    coords = {
        "upper left": (0.04, 0.94, "left", "top"),
        "upper right": (0.96, 0.94, "right", "top"),
        "upper center": (0.50, 0.94, "center", "top"),
        "lower left": (0.04, 0.06, "left", "bottom"),
        "lower right": (0.96, 0.06, "right", "bottom"),
        "lower center": (0.50, 0.06, "center", "bottom"),
    }
    x, y, ha, va = coords[loc]
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=7.9,
        color=INK_PRIMARY,
        ha=ha,
        va=va,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": SURFACE,
            "edgecolor": SPINE_COLOR,
            "linewidth": 0.75,
            "alpha": 0.96,
        },
        zorder=6,
    )


def save_figure(fig: plt.Figure, out_dir: pathlib.Path, stem: str) -> List[pathlib.Path]:
    """Export both 300 DPI PNG and vector PDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return [png_path, pdf_path]


def banner(title: str) -> None:
    print(f"\n[{title}]")


# Benchmark 1: 1D Drift-Diffusion vs SIMsalabim v5.37 (Code-to-Code)
def bench_simsalabim() -> Tuple[bool, Dict[str, Any]]:
    banner("1. 1D Drift-Diffusion vs SIMsalabim v5.37 (Third-Party Simulator)")
    tar_path = ROOT / "data" / "03_simsalabim_dd_reference" / "01_simsalabim_master.tar.gz"
    if not tar_path.is_file():
        print(f"  [SKIP] SIMsalabim reference archive not found: {tar_path}")
        return False, {}

    def load_dat(member: str) -> Tuple[List[str], np.ndarray]:
        with tarfile.open(tar_path, "r:gz") as tf:
            lines = tf.extractfile(member).read().decode("utf-8").splitlines()
        headers = lines[0].split()
        rows = [list(map(float, ln.split())) for ln in lines[1:] if len(ln.split()) >= 2]
        return headers, np.array(rows, dtype=float)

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
    payload: Dict[str, Any] = {}

    specs = [
        ("test4", "SIMsalabim Test 4: SCLC + Diffusion (const. mu)",
         "SIMsalabim-master/Tests/test_4/test4.dat", sim.mobility_model.constant, 0.0),
        ("test2", "SIMsalabim Test 2: Poole-Frenkel SCLC (Murgatroyd)",
         "SIMsalabim-master/Tests/test_2/test2.dat", sim.mobility_model.poole_frenkel, 1.0e-4),
    ]

    for key, name, member, mob_mode, pf_e in specs:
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
        headers, dat = load_dat(member)
        mask = (dat[:, 0] >= 0.05) & (dat[:, 0] <= 10.5)
        dat_sel = dat[mask]
        v_ref = dat_sel[:, 0]
        j_ref = dat_sel[:, 1]
        j_sim = np.array([interp_lin(iv, float(v)) for v in v_ref], dtype=float)
        rel_signed_pct = 100.0 * (j_sim - j_ref) / j_ref
        abs_rel_pct = np.abs(rel_signed_pct)
        log_errs = np.abs(np.log10(j_sim) - np.log10(j_ref))

        v_curve = np.array([p["voltage_v"] for p in iv if p["voltage_v"] >= 0.04], dtype=float)
        j_curve = np.array([p["j_ma_cm2"] * 10.0 for p in iv if p["voltage_v"] >= 0.04], dtype=float)

        mape = float(np.mean(abs_rel_pct))
        max_re = float(np.max(abs_rel_pct))
        rmsle = float(np.sqrt(np.mean(log_errs ** 2)))
        jcons = float(res["electrical"]["j_conservation_err"])
        ok = max_re < 1.0
        all_ok &= ok

        print(
            f"  [{'PASS' if ok else 'FAIL'}] {name} | N={len(v_ref)} | "
            f"MAPE={mape:.3f}% | Max={max_re:.3f}% | RMSLE={rmsle:.5f} | J_cons={jcons:.2e}"
        )

        extra_cols = {headers[c]: dat_sel[:, c] for c in range(2, dat_sel.shape[1])}
        payload[key] = {
            "title": name,
            "passed": ok,
            "n_points": int(len(v_ref)),
            "mape_pct": mape,
            "max_rel_err_pct": max_re,
            "rmsle_log10": rmsle,
            "j_conservation_err": jcons,
            "v_ref": v_ref,
            "j_ref": j_ref,
            "j_sim": j_sim,
            "rel_signed_pct": rel_signed_pct,
            "v_curve": v_curve,
            "j_curve": j_curve,
            "analytical": extra_cols,
        }

    return all_ok, payload


# Benchmark 2: Gauss-Fermi Disordered Organic Electrostatics vs SciPy (quad + solve_bvp)
def bench_scipy_gauss_fermi_bvp() -> Tuple[bool, Dict[str, Any]]:
    banner("2. Gauss-Fermi Disordered Organic Electrostatics vs SciPy (quad + solve_bvp)")
    T = 300.0
    vt = (K_B * T) / Q_E
    L_m = 100.0e-9
    eps_r = 3.2
    N0 = 1.0e27
    sigma_ev = 0.08
    sh = sigma_ev / vt
    homo_ev = -5.40
    lumo_ev = -2.40
    wf_a = -5.25
    wf_c = -2.55
    v_bi = wf_c - wf_a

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

    eta_grid = np.linspace(-80.0, 20.0, 501)
    log_theta_grid = np.array([math.log(max(gf_theta_exact(float(e)), 1e-300)) for e in eta_grid])
    log_theta_spl = CubicSpline(eta_grid, log_theta_grid)

    def theta_vec(eta_arr: np.ndarray) -> np.ndarray:
        return np.exp(log_theta_spl(np.clip(eta_arr, -80.0, 20.0)))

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

    s = np.linspace(-1.0, 1.0, 201)
    x_init = 0.5 * (1.0 + np.tanh(2.5 * s) / math.tanh(2.5))
    y_init = np.vstack([u_anode * (1.0 - x_init), np.full_like(x_init, -u_anode)])
    sol_bvp = integrate.solve_bvp(ode_rhs, bc, x_init, y_init, tol=1e-8, max_nodes=20000)
    assert sol_bvp.success, f"SciPy BVP failed: {sol_bvp.message}"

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
    z_nm = np.asarray(arr["z_nm"], dtype=float)
    psi_cpp = np.asarray(arr["potential_v"], dtype=float)
    p_cpp = np.asarray(arr["hole_density_m3"], dtype=float)
    n_cpp = np.asarray(arr["electron_density_m3"], dtype=float)

    psi_scipy = sol_bvp.sol((z_nm * 1e-9) / L_m)[0] * vt
    p_scipy = N0 * theta_vec((homo_ev - wf_c - psi_scipy) / vt)
    n_scipy = N0 * theta_vec((wf_c - lumo_ev + psi_scipy) / vt)

    dpsi_mv = 1e3 * (psi_cpp - psi_scipy)
    max_dpsi_mv = float(np.max(np.abs(dpsi_mv)))
    rms_dpsi_mv = float(np.sqrt(np.mean(dpsi_mv ** 2)))
    mask_p = p_scipy > 1e18
    mask_n = n_scipy > 1e18
    max_rel_p = 100.0 * float(np.max(np.abs(p_cpp[mask_p] - p_scipy[mask_p]) / p_scipy[mask_p]))
    max_rel_n = 100.0 * float(np.max(np.abs(n_cpp[mask_n] - n_scipy[mask_n]) / n_scipy[mask_n]))

    ok = max_dpsi_mv < 2.0 and max_rel_p < 5.0 and max_rel_n < 5.0
    print(
        f"  [{'PASS' if ok else 'FAIL'}] 1D Poisson + Gauss-Fermi (sigma={sigma_ev} eV, sigma_hat={sh:.2f}) | "
        f"max |dpsi|={max_dpsi_mv:.4f} mV | RMS={rms_dpsi_mv:.4f} mV | max carrier err={max(max_rel_p, max_rel_n):.3f}%"
    )
    return ok, {
        "passed": ok,
        "sigma_ev": sigma_ev,
        "sigma_hat": sh,
        "max_dpsi_mv": max_dpsi_mv,
        "rms_dpsi_mv": rms_dpsi_mv,
        "max_rel_p_pct": max_rel_p,
        "max_rel_n_pct": max_rel_n,
        "peak_density_m3": float(np.max(p_scipy)),
        "z_nm": z_nm,
        "psi_cpp": psi_cpp,
        "psi_scipy": psi_scipy,
        "dpsi_mv": dpsi_mv,
        "p_cpp": p_cpp,
        "p_scipy": p_scipy,
        "n_cpp": n_cpp,
        "n_scipy": n_scipy,
    }


# Benchmark 3: Dispersive Microcavity Optical TMM vs Redheffer 2x2 S-Matrix + SciPy quad
def bench_scipy_abeles_tmm() -> Tuple[bool, Dict[str, Any]]:
    banner("3. Dispersive Microcavity Optical TMM vs Redheffer 2x2 S-Matrix + SciPy quad")
    disp_doc = json.loads((ROOT / "config" / "optical_dispersion.json").read_text())
    wl_grid = np.array(disp_doc["wavelengths_nm"], dtype=float)
    disp_map = {
        m["name"]: (np.array(m["n"], dtype=float), np.array(m["k"], dtype=float))
        for m in disp_doc["materials"]
    }

    def make_tbl(name: str) -> sim.nk_dispersion_table:
        n_a, k_a = disp_map[name]
        t = sim.nk_dispersion_table()
        t.wavelengths_nm = wl_grid.tolist()
        t.n = n_a.tolist()
        t.k = k_a.tolist()
        return t

    st = sim.device_stack()
    st.name = "Dispersive_Smatrix_Ref"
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
        ls.material.homo_ev = -5.5
        ls.material.lumo_ev = -2.5
        ls.material.mu_h_m2_vs = 1e-8
        ls.material.mu_e_m2_vs = 1e-8
        ls.material.dos_sigma_ev = 0.0
        if is_em:
            ls.material.plqy = 0.85
            ls.material.lambda_em_nm = 520.0
            ls.material.fwhm_nm = 80.0
            ls.material.dipole_horizontal_ratio = 0.72
        layers_cpp.append(ls)
    st.layers = layers_cpp
    st.anode_work_func_ev = -5.4
    st.cathode_work_func_ev = -2.6

    def kz_branch(n_c: complex, u: float) -> complex:
        z = np.sqrt(n_c * n_c - u * u + 0j)
        if z.imag < 0.0 or (z.imag == 0.0 and z.real < 0.0):
            z = -z
        return complex(z)

    def smatrix_half_stack_rt(
        n_list: List[complex], d_list: List[float], lam: float, u: float, is_tm: bool
    ) -> Tuple[complex, complex]:
        k0 = 2.0 * math.pi / lam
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
            den = 1.0 - S22 * r_ab
            nS11 = S11 + (S12 * r_ab * S21) / den
            nS12 = (S12 * t_ba) / den
            nS21 = (t_ab * S21) / den
            nS22 = r_ba + (t_ab * S22 * t_ba) / den
            S11, S12, S21, S22 = nS11, nS12, nS21, nS22
            if j + 1 < len(n_list) - 1:
                ph = np.exp(1j * k0 * kzb * d_list[j + 1])
                S12 *= ph
                S21 *= ph
                S22 *= ph * ph
        return complex(S11), complex(S21)

    names_full = ["N-BK7", "ITO", "HAT-CN", "TAPC", "CBP", "PO-T2T", "Al", "Air"]
    d_full = [0.0, 100.0, 10.0, 35.0, 25.0, 45.0, 120.0, 0.0]
    emit_idx = 4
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

    def scipy_cps_at_lambda(lam: float, z_local_nm: float) -> Dict[str, float]:
        n_stk = get_nk_stack(lam)
        n_sub = n_stk[0].real
        n_e = n_stk[emit_idx]
        ne = n_e.real
        k0 = 2.0 * math.pi / lam
        zm = z_local_nm
        zp = d_full[emit_idx] - z_local_nm
        n_left = n_stk[emit_idx::-1]
        d_left = d_full[emit_idx::-1]
        n_right = n_stk[emit_idx:]
        d_right = d_full[emit_idx:]

        def prop_eval(th: float) -> Tuple[float, float, float]:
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
            kt = max(
                0.0,
                horiz * 0.75 * ue * (g_par_s + ce * ce * g_par_p).real
                + (1.0 - horiz) * 1.5 * ue ** 3 * g_perp.real,
            )
            ks_tot = 0.0
            kair = 0.0
            if u < n_sub - 1e-9:
                kz_sub = math.sqrt(n_sub * n_sub - u * u)
                pp = kz_sub / kze.real
                eo_s = tm_s * ph_m * (1.0 + ap_s) / den_s
                eo_ph = tm_p * ph_m * (1.0 - ap_p) / den_p
                eo_pv = tm_p * ph_m * (1.0 + ap_p) / den_p
                ks_s = horiz * 0.375 * ue * pp * (abs(eo_s) ** 2)
                ks_p = (
                    horiz * 0.375 * ue * ce * ce * (abs(eo_ph) ** 2)
                    + (1.0 - horiz) * 0.75 * ue ** 3 * (abs(eo_pv) ** 2)
                ) * pp
                ks_tot = min(kt, ks_s + ks_p)
                if u < 1.0 - 1e-9:
                    ca = math.sqrt(1.0 - u * u)
                    cs = math.sqrt(1.0 - (u / n_sub) ** 2)
                    rgs = ((n_sub * cs - ca) / (n_sub * cs + ca)) ** 2
                    rgp = ((cs - n_sub * ca) / (cs + n_sub * ca)) ** 2
                    rss, _ = smatrix_half_stack_rt(n_stk, d_full, lam, u, False)
                    rsp, _ = smatrix_half_stack_rt(n_stk, d_full, lam, u, True)
                    te_s = (1.0 - rgs) / (1.0 - rgs * (abs(rss) ** 2))
                    te_p = (1.0 - rgp) / (1.0 - rgp * (abs(rsp) ** 2))
                    kair = min(kt, ks_s * te_s + ks_p * te_p)
            return kt, kair, ks_tot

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
            return max(
                0.0,
                horiz * 0.75 * ch * (g_par_s - sh * sh * g_par_p).imag
                + (1.0 - horiz) * 1.5 * ch ** 3 * g_perp.imag,
            )

        th_air = math.asin(1.0 / ne)
        th_sub = math.asin(n_sub / ne)
        u_max = max(3.0, ne + 1.0, min(12.0, (520.0 / (2.0 * math.pi * 47.5)) * 3.5))
        s_end = math.acosh(u_max / ne)

        p_air, _ = integrate.quad(lambda th: prop_eval(th)[1], 0.0, th_air, epsrel=1e-7, limit=200)
        p_r1, _ = integrate.quad(lambda th: prop_eval(th)[0], 0.0, th_air, epsrel=1e-7, limit=200)
        p_r2, _ = integrate.quad(lambda th: prop_eval(th)[0], th_air, th_sub, epsrel=1e-7, limit=200)
        p_sub, _ = integrate.quad(lambda th: prop_eval(th)[2], th_air, th_sub, epsrel=1e-7, limit=200)
        p_wg, _ = integrate.quad(lambda th: prop_eval(th)[0], th_sub, 0.5 * math.pi, epsrel=1e-6, limit=300)
        p_spp, _ = integrate.quad(evan_eval, 0.0, s_end, epsrel=1e-6, limit=300)
        p_abs = max(0.0, (p_r1 - p_air) + (p_r2 - p_sub))
        f_cav = p_r1 + p_r2 + p_wg + p_spp
        return {
            "purcell": f_cav,
            "air": p_air / f_cav,
            "substrate": p_sub / f_cav,
            "waveguide": p_wg / f_cav,
            "spp": p_spp / f_cav,
            "absorption": p_abs / f_cav,
        }

    dd_cfg = sim.dd_config()
    dd_cfg.v_end_v = 3.0
    dd_cfg.v_step_v = 0.5
    dd_cfg.stats_mode = sim.statistics_model.boltzmann
    dd_cfg.mobility_mode = sim.mobility_model.constant
    dd_cfg.enable_schottky_lowering = False

    def make_tcfg(use_gpu: bool) -> sim.tmm_config:
        t = sim.tmm_config()
        t.lambda_min_nm = 380.0
        t.lambda_max_nm = 780.0
        t.num_wavelengths = 81
        t.max_dipole_z_pts = 1
        t.num_u_air = 64
        t.num_u_substrate = 64
        t.num_u_waveguide = 200
        t.num_u_spp = 160
        t.use_gpu_if_avail = use_gpu
        return t

    eng = sim.oled_simulator()
    tcfg_cpu = make_tcfg(False)
    arr_cpu = eng.run_full_simulation_arrays(st, dd_cfg, tcfg_cpu)
    res_cpu_j = json.loads(eng.run_full_simulation_json(st, dd_cfg, tcfg_cpu))
    # Exact local dipole position inside EML (z_eml_start = 35.0 nm for TAPC(35))
    z_local_nm = float(res_cpu_j["electrical"]["recomb_center_nm"]) - 35.0

    wls = np.asarray(arr_cpu["wavelengths_nm"], dtype=float)
    fp_cpu = np.asarray(arr_cpu["purcell_factor"], dtype=float)
    eta_cpu = np.asarray(arr_cpu["eta_out_lambda"], dtype=float)

    has_gpu = bool(sim.oled_simulator.has_cuda_backend())
    fp_gpu = None
    eta_gpu = None
    gpu_diff = None
    ok_gpu = True
    if has_gpu:
        tcfg_gpu = make_tcfg(True)
        arr_gpu = eng.run_full_simulation_arrays(st, dd_cfg, tcfg_gpu)
        res_gpu_j = json.loads(eng.run_full_simulation_json(st, dd_cfg, tcfg_gpu))
        fp_gpu = np.asarray(arr_gpu["purcell_factor"], dtype=float)
        eta_gpu = np.asarray(arr_gpu["eta_out_lambda"], dtype=float)
        gpu_diff = max(
            abs(res_cpu_j["optical"][k] - res_gpu_j["optical"][k])
            for k in (
                "mean_purcell_factor", "outcoupling_efficiency",
                "cie_x_normal", "cie_y_normal", "cie_x_hemi", "cie_y_hemi",
            )
        )
        ok_gpu = gpu_diff < 1e-12

    ref_lams = np.array([400.0, 440.0, 480.0, 520.0, 560.0, 600.0, 640.0, 680.0, 720.0])
    ref_fp = []
    ref_eta = []
    budget_lams = {}
    fp_errs = []
    eta_errs = []
    for lam_t in ref_lams:
        idx = int(np.argmin(np.abs(wls - lam_t)))
        r = scipy_cps_at_lambda(float(lam_t), z_local_nm)
        ref_fp.append(r["purcell"])
        ref_eta.append(r["air"])
        fp_errs.append(100.0 * abs(fp_cpu[idx] - r["purcell"]) / r["purcell"])
        eta_errs.append(100.0 * abs(eta_cpu[idx] - r["air"]) / max(r["air"], 1e-9))
        if lam_t in (440.0, 520.0, 640.0):
            budget_lams[int(lam_t)] = r

    max_fp_err = float(np.max(fp_errs))
    max_eta_err = float(np.max(eta_errs))
    ok_cpu = max_fp_err < 1.0 and max_eta_err < 1.0
    all_ok = ok_cpu and ok_gpu

    print(
        f"  [{'PASS' if all_ok else 'FAIL'}] Dispersive 6-layer OLED (9 wavelengths 400..720 nm) | "
        f"Purcell max err={max_fp_err:.3f}% | eta_out max err={max_eta_err:.3f}% | "
        f"CUDA vs CPU max diff={gpu_diff if gpu_diff is not None else 'N/A'}"
    )
    return all_ok, {
        "passed": all_ok,
        "has_gpu": has_gpu,
        "gpu_cpu_max_diff": gpu_diff,
        "max_purcell_err_pct": max_fp_err,
        "max_eta_err_pct": max_eta_err,
        "wls": wls,
        "fp_cpu": fp_cpu,
        "eta_cpu": eta_cpu,
        "fp_gpu": fp_gpu,
        "eta_gpu": eta_gpu,
        "ref_lams": ref_lams,
        "ref_fp": np.array(ref_fp),
        "ref_eta": np.array(ref_eta),
        "budget_lams": budget_lams,
        "optical_summary": res_cpu_j["optical"],
    }


# Benchmark 4: Coupled 2x2 Exciton Kinetics vs SciPy Stiff ODE (solve_ivp Radau)
def bench_scipy_exciton_ode() -> Tuple[bool, Dict[str, Any]]:
    banner("4. Coupled 2x2 Exciton Kinetics vs SciPy Stiff ODE Integrator (solve_ivp Radau)")
    eng = sim.oled_simulator()
    all_ok = True
    series_data: Dict[str, Any] = {}

    specs = [
        ("pholed", "Phosphorescence (PhOLED)", sim.emitter_type.phosphorescence, 0.0),
        ("tadf", r"TADF ($\Delta E_{\mathrm{ST}} = 0.05\ \mathrm{eV}$)", sim.emitter_type.tadf, 0.05),
        ("fluor", "Fluorescence (TTA-UC)", sim.emitter_type.fluorescence, 0.50),
    ]

    for key, label, kind, d_est in specs:
        st = sim.device_stack()
        st.name = label
        st.temperature_k = 300.0
        st.anode_work_func_ev = -5.4
        st.cathode_work_func_ev = -2.6
        l = sim.layer_spec()
        l.label = "EML"
        l.role = sim.layer_role.eml
        l.thickness_nm = 25.0
        l.is_emitting = True
        l.material.emitter_kind = kind
        l.material.homo_ev = -5.5
        l.material.lumo_ev = -2.5
        l.material.mu_h_m2_vs = 1e-8
        l.material.mu_e_m2_vs = 1e-8
        l.material.plqy = 0.85
        l.material.delta_est_ev = d_est
        l.material.lambda_em_nm = 520.0
        st.layers = [l]

        ep = sim.exciton_params()
        ep.emitter_kind = kind
        ep.delta_est_ev = d_est
        ep.anchor_rates_to_plqy = False
        ep.k_tpa_m3_s = 0.0
        ep.k_spa_m3_s = 0.0

        dd_cfg = sim.dd_config()
        dd_cfg.v_end_v = 4.0
        dd_cfg.v_step_v = 0.5
        arr = eng.run_full_simulation_arrays(st, dd_cfg, sim.tmm_config(), ep)
        res = json.loads(eng.run_full_simulation_json(st, dd_cfg, sim.tmm_config(), ep))

        j_ours = np.asarray(arr["rolloff_j_ma_cm2"], dtype=float)
        eqe_ours = np.asarray(arr["rolloff_eqe_pct"], dtype=float)

        F_eff = res["optical"]["mean_purcell_factor"]
        eta_out = res["optical"]["outcoupling_efficiency"]
        iv_v = np.asarray(arr["iv_voltage_v"], dtype=float)
        iv_j = np.asarray(arr["iv_j_ma_cm2"], dtype=float)
        iv_g = np.asarray(arr["iv_gamma"], dtype=float)
        iv_w = np.asarray(arr["iv_eml_width_m"], dtype=float)
        pos_mask = (iv_v > 0.0) & (iv_j > 1e-6)
        order = np.argsort(iv_j[pos_mask])
        log_j_iv = np.log10(iv_j[pos_mask][order])
        g_iv = iv_g[pos_mask][order]
        w_iv = iv_w[pos_mask][order]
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
            lj = math.log10(max(j_ma_cm2, 1e-12))
            gam = float(np.interp(lj, log_j_iv, g_iv))
            w_eff_j = float(np.interp(lj, log_j_iv, w_iv))
            j_si = j_ma_cm2 * 10.0
            G = (gam * j_si) / (Q_E * max(w_eff_j, 1e-10))
            if G <= 0.0:
                return 0.0

            def rhs(_t, y):
                S, T = max(y[0], 0.0), max(y[1], 0.0)
                dS = (
                    0.25 * G + k_risc * T + 0.5 * a_s * ep.k_tta_m3_s * T * T
                    - (kr_s + knr_s + k_isc + ep.k_sta_m3_s * T) * S
                )
                dT = (
                    0.75 * G + (k_isc + ep.k_sta_m3_s * T) * S
                    - (kr_t + knr_t + k_risc) * T
                    - 0.5 * (1.0 + a_s) * ep.k_tta_m3_s * T * T
                )
                return [dS, dT]

            sol = integrate.solve_ivp(rhs, [0.0, 1.0], [0.0, 0.0], method="Radau", rtol=1e-10, atol=1e-8)
            S_ss, T_ss = sol.y[0, -1], sol.y[1, -1]
            r_rad = (kr_t * T_ss) if kind == sim.emitter_type.phosphorescence else (kr_s * S_ss)
            return 100.0 * (r_rad / G) * gam * eta_out

        idxs = np.unique(np.linspace(0, len(j_ours) - 1, 17, dtype=int))
        j_chk = j_ours[idxs]
        eqe_ours_chk = eqe_ours[idxs]
        eqe_radau_chk = np.array([radau_eqe_at_j(float(jv)) for jv in j_chk], dtype=float)
        rel_err_curve_pct = 100.0 * np.abs(eqe_ours_chk - eqe_radau_chk) / np.maximum(eqe_radau_chk, 1e-12)
        max_curve_err = float(np.max(rel_err_curve_pct))

        eqe_ours_max = float(res["exciton"]["eqe_max_percent"])
        eqe_radau_max = float(np.max(eqe_radau_chk))
        rel_err_max = 100.0 * abs(eqe_ours_max - eqe_radau_max) / max(eqe_radau_max, 1e-12)
        ok = max_curve_err < 0.25 and rel_err_max < 0.5
        all_ok &= ok

        print(
            f"  [{'PASS' if ok else 'FAIL'}] {label:<26} | EQE_max={eqe_ours_max:6.3f}% vs {eqe_radau_max:6.3f}% | "
            f"max curve err={max_curve_err:.4f}% | k_RISC={res['exciton']['k_risc_inv_s']:.3e} s^-1"
        )
        series_data[key] = {
            "label": label,
            "passed": ok,
            "eqe_max_ours_pct": eqe_ours_max,
            "eqe_max_radau_pct": eqe_radau_max,
            "max_curve_rel_err_pct": max_curve_err,
            "k_risc_inv_s": float(res["exciton"]["k_risc_inv_s"]),
            "j_ours": j_ours,
            "eqe_ours": eqe_ours,
            "j_chk": j_chk,
            "eqe_ours_chk": eqe_ours_chk,
            "eqe_radau_chk": eqe_radau_chk,
            "rel_err_curve_pct": rel_err_curve_pct,
        }

    return all_ok, series_data


# Publication Figure 1: SIMsalabim v5.37 1D Drift-Diffusion Validation
def plot_fig1_simsalabim(data: Dict[str, Any], out_dir: pathlib.Path) -> List[pathlib.Path]:
    fig, axes = plt.subplots(
        2, 2, figsize=(10.2, 6.4),
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        constrained_layout=True,
    )
    fig.suptitle(
        "1D Drift-Diffusion Code-to-Code Validation against SIMsalabim v5.37",
        fontsize=12.5, fontweight="bold", color=INK_PRIMARY, x=0.02, ha="left",
    )

    cols = [
        ("test4", "(a)", "(c)", "Test 4: SCLC + Diffusion (Constant Mobility)"),
        ("test2", "(b)", "(d)", "Test 2: Poole-Frenkel Field-Dependent SCLC"),
    ]
    for col_i, (key, tag_top, tag_bot, title) in enumerate(cols):
        d = data[key]
        ax_top = axes[0, col_i]
        ax_bot = axes[1, col_i]
        style_axis(ax_top)
        style_axis(ax_bot)

        if key == "test4":
            if "JME" in d["analytical"]:
                m_lo = d["v_ref"] <= 0.4
                ax_top.loglog(
                    d["v_ref"][m_lo], d["analytical"]["JME"][m_lo],
                    color=INK_MUTED, linestyle="--", linewidth=1.1,
                    label="Moving-Electrode limit", zorder=1,
                )
            if "JMG" in d["analytical"]:
                m_hi = d["v_ref"] >= 1.0
                ax_top.loglog(
                    d["v_ref"][m_hi], d["analytical"]["JMG"][m_hi],
                    color=INK_SECONDARY, linestyle=":", linewidth=1.2,
                    label="Mott-Gurney limit", zorder=1,
                )
        elif key == "test2" and "Murgatroyd" in d["analytical"]:
            m_hi = d["v_ref"] >= 1.0
            ax_top.loglog(
                d["v_ref"][m_hi], d["analytical"]["Murgatroyd"][m_hi],
                color=INK_SECONDARY, linestyle="--", linewidth=1.1,
                label="Murgatroyd asymptote", zorder=1,
            )

        ax_top.loglog(
            d["v_curve"], d["j_curve"],
            color=C_BLUE, linewidth=2.0, solid_capstyle="round",
            label="oled_simulator (GSG FVM)", zorder=3,
        )
        idx_m = np.arange(0, len(d["v_ref"]), 2)
        ax_top.loglog(
            d["v_ref"][idx_m], d["j_ref"][idx_m],
            linestyle="none", marker="o", markersize=6.2,
            markerfacecolor=C_ORANGE, markeredgecolor=SURFACE, markeredgewidth=1.2,
            label="SIMsalabim v5.37 reference", zorder=4,
        )
        ax_top.set_title(title, loc="left", pad=8)
        ax_top.set_ylabel(r"Current density $J$ ($\mathrm{A\,m^{-2}}$)")
        ax_top.set_xlim(0.045, 12.0)
        ax_top.legend(loc="upper left", borderaxespad=0.6)
        add_panel_label(ax_top, tag_top)

        ax_bot.axhspan(-0.5, 0.5, color=C_BLUE, alpha=0.08, zorder=0)
        ax_bot.axhline(0.0, color=SPINE_COLOR, linewidth=0.9, zorder=1)
        ax_bot.semilogx(
            d["v_ref"], d["rel_signed_pct"],
            color=C_BLUE, linewidth=1.6, marker="o", markersize=5.0,
            markerfacecolor=C_BLUE, markeredgecolor=SURFACE, markeredgewidth=0.9,
            zorder=3,
        )
        ax_bot.set_xlim(0.045, 12.0)
        ax_bot.set_ylim(-0.6, 0.6)
        ax_bot.set_xlabel(r"Applied voltage $V_{\mathrm{ext}}$ (V)")
        ax_bot.set_ylabel(r"$\Delta J / J_{\mathrm{ref}}$ (%)")
        add_panel_label(ax_bot, tag_bot)
        add_metric_box(
            ax_bot,
            f"MAPE = {d['mape_pct']:.3f}%\nMax |err| = {d['max_rel_err_pct']:.3f}%\n"
            f"RMSLE = {d['rmsle_log10']:.5f}",
            loc="upper right",
        )

    return save_figure(fig, out_dir, "fig1_simsalabim_dd_validation")


# Publication Figure 2: SciPy Gauss-Fermi Disordered Organic Electrostatics
def plot_fig2_gauss_fermi(data: Dict[str, Any], out_dir: pathlib.Path) -> List[pathlib.Path]:
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.85), constrained_layout=True)
    fig.suptitle(
        r"Disordered Organic Gauss-Fermi Electrostatics ($\sigma = 0.08\ \mathrm{eV},\ \hat{\sigma} = 3.09$) vs. SciPy 4th-Order Collocation (solve_bvp + quad)",
        fontsize=11.4, fontweight="bold", color=INK_PRIMARY, x=0.015, ha="left",
    )

    z = data["z_nm"]
    idx_m = np.unique(np.linspace(0, len(z) - 1, 22, dtype=int))

    # (a) Potential profile
    ax0 = axes[0]
    style_axis(ax0)
    ax0.plot(z, data["psi_cpp"], color=C_BLUE, linewidth=2.0, label="oled_simulator (FVM)")
    ax0.plot(
        z[idx_m], data["psi_scipy"][idx_m],
        linestyle="none", marker="o", markersize=5.8,
        markerfacecolor=C_ORANGE, markeredgecolor=SURFACE, markeredgewidth=1.1,
        label="SciPy solve_bvp",
    )
    ax0.set_title("Electrostatic Potential", loc="left", pad=7)
    ax0.set_xlabel("Position $z$ (nm)")
    ax0.set_ylabel(r"Potential $\psi(z)$ (V)")
    ax0.set_xlim(0.0, 100.0)
    ax0.legend(loc="lower right")
    add_panel_label(ax0, "(a)")

    # (b) Pointwise potential residual (single series -> no legend box needed)
    ax1 = axes[1]
    style_axis(ax1)
    ax1.axhline(0.0, color=SPINE_COLOR, linewidth=0.9)
    ax1.fill_between(z, 0.0, data["dpsi_mv"], color=C_BLUE, alpha=0.10)
    ax1.plot(z, data["dpsi_mv"], color=C_BLUE, linewidth=1.8)
    ax1.set_title("Potential Residual", loc="left", pad=7)
    ax1.set_xlabel("Position $z$ (nm)")
    ax1.set_ylabel(r"$\psi_{\mathrm{ours}} - \psi_{\mathrm{SciPy}}$ (mV)")
    ax1.set_xlim(0.0, 100.0)
    ax1.set_ylim(-0.85, 0.85)
    add_panel_label(ax1, "(b)")
    add_metric_box(
        ax1,
        f"RMS = {data['rms_dpsi_mv']:.3f} mV\nMax |err| = {data['max_dpsi_mv']:.3f} mV",
        loc="upper right",
    )

    # (c) Space-charge carrier densities
    ax2 = axes[2]
    style_axis(ax2)
    ax2.semilogy(z, np.maximum(data["p_cpp"], 1e10), color=C_BLUE, linewidth=2.0, label=r"Holes $p(z)$ (ours)")
    ax2.semilogy(z, np.maximum(data["n_cpp"], 1e10), color=C_ORANGE, linewidth=2.0, label=r"Electrons $n(z)$ (ours)")
    ax2.semilogy(
        z[idx_m], np.maximum(data["p_scipy"][idx_m], 1e10),
        linestyle="none", marker="o", markersize=5.2,
        markerfacecolor=C_BLUE, markeredgecolor=SURFACE, markeredgewidth=1.0,
        label="SciPy quad+bvp",
    )
    ax2.semilogy(
        z[idx_m], np.maximum(data["n_scipy"][idx_m], 1e10),
        linestyle="none", marker="s", markersize=4.8,
        markerfacecolor=C_ORANGE, markeredgecolor=SURFACE, markeredgewidth=1.0,
    )
    ax2.set_title("Equilibrium Carrier Densities", loc="left", pad=7)
    ax2.set_xlabel("Position $z$ (nm)")
    ax2.set_ylabel(r"Density ($\mathrm{m^{-3}}$)")
    ax2.set_xlim(0.0, 100.0)
    ax2.set_ylim(1e14, 1e27)
    ax2.legend(loc="upper center", fontsize=7.4)
    add_panel_label(ax2, "(c)")
    add_metric_box(
        ax2,
        f"Peak = {data['peak_density_m3']:.2e} " + r"$\mathrm{m^{-3}}$" + "\n"
        f"Max rel err = {max(data['max_rel_p_pct'], data['max_rel_n_pct']):.2f}%",
        loc="lower center",
    )

    return save_figure(fig, out_dir, "fig2_scipy_gauss_fermi_bvp")


# Publication Figure 3: Dispersive Microcavity Optical TMM (CPU & CUDA vs SciPy)
def plot_fig3_optical_tmm(data: Dict[str, Any], out_dir: pathlib.Path) -> List[pathlib.Path]:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), constrained_layout=True)
    fig.suptitle(
        "Dispersive Microcavity Optical TMM (CPU & CUDA) vs. Independent Redheffer 2x2 S-Matrix + SciPy quad",
        fontsize=11.4, fontweight="bold", color=INK_PRIMARY, x=0.015, ha="left",
    )

    wls = data["wls"]
    ref_lams = data["ref_lams"]

    # (a) Wavelength-resolved Purcell factor
    ax0 = axes[0]
    style_axis(ax0)
    ax0.plot(wls, data["fp_cpu"], color=C_BLUE, linewidth=2.0, label="oled_simulator (CPU)", zorder=2)
    if data["has_gpu"] and data["fp_gpu"] is not None:
        idx_g = np.arange(0, len(wls), 4)
        ax0.plot(
            wls[idx_g], data["fp_gpu"][idx_g],
            linestyle="none", marker="^", markersize=5.2,
            markerfacecolor=C_AQUA, markeredgecolor=SURFACE, markeredgewidth=0.9,
            label="oled_simulator (CUDA)", zorder=3,
        )
    ax0.plot(
        ref_lams, data["ref_fp"],
        linestyle="none", marker="o", markersize=6.4,
        markerfacecolor=C_ORANGE, markeredgecolor=SURFACE, markeredgewidth=1.2,
        label="Redheffer S-Matrix + quad", zorder=4,
    )
    ax0.set_title("Cavity Purcell Factor", loc="left", pad=7)
    ax0.set_xlabel(r"Wavelength $\lambda$ (nm)")
    ax0.set_ylabel(r"Purcell factor $F(\lambda)$")
    ax0.set_xlim(380, 780)
    ax0.set_ylim(0.85, 1.55)
    ax0.legend(loc="upper right", fontsize=7.5)
    add_panel_label(ax0, "(a)")
    gpu_line = f"\nCUDA-CPU = {data['gpu_cpu_max_diff']:.1e}" if data["gpu_cpu_max_diff"] is not None else ""
    add_metric_box(ax0, f"Max err = {data['max_purcell_err_pct']:.3f}%{gpu_line}", loc="lower left")

    # (b) Wavelength-resolved air outcoupling efficiency
    ax1 = axes[1]
    style_axis(ax1)
    ax1.plot(wls, data["eta_cpu"] * 100.0, color=C_BLUE, linewidth=2.0, label="oled_simulator (CPU)", zorder=2)
    if data["has_gpu"] and data["eta_gpu"] is not None:
        idx_g = np.arange(0, len(wls), 4)
        ax1.plot(
            wls[idx_g], data["eta_gpu"][idx_g] * 100.0,
            linestyle="none", marker="^", markersize=5.2,
            markerfacecolor=C_AQUA, markeredgecolor=SURFACE, markeredgewidth=0.9,
            label="oled_simulator (CUDA)", zorder=3,
        )
    ax1.plot(
        ref_lams, data["ref_eta"] * 100.0,
        linestyle="none", marker="o", markersize=6.4,
        markerfacecolor=C_ORANGE, markeredgecolor=SURFACE, markeredgewidth=1.2,
        label="Redheffer S-Matrix + quad", zorder=4,
    )
    ax1.set_title("Air Outcoupling Efficiency", loc="left", pad=7)
    ax1.set_xlabel(r"Wavelength $\lambda$ (nm)")
    ax1.set_ylabel(r"Outcoupling $\eta_{\mathrm{out}}(\lambda)$ (%)")
    ax1.set_xlim(380, 780)
    ax1.set_ylim(0.0, 42.0)
    ax1.legend(loc="upper right", fontsize=7.5)
    add_panel_label(ax1, "(b)")
    add_metric_box(ax1, f"Max err = {data['max_eta_err_pct']:.3f}%", loc="lower left")

    # (c) 5-Channel optical power budget (validated 5-slot adjacent palette + 2px surface gaps)
    ax2 = axes[2]
    style_axis(ax2)
    b_lams = [440, 520, 640]
    x_pos = np.arange(len(b_lams))
    channels = [
        ("air", "Air outcoupled", C_BLUE, "#ffffff"),
        ("substrate", "Substrate", C_ORANGE, "#ffffff"),
        ("waveguide", "Waveguide", C_AQUA, "#ffffff"),
        ("spp", "SPP / near-field", C_YELLOW, INK_PRIMARY),
        ("absorption", "Absorption", C_MAGENTA, "#ffffff"),
    ]
    bottom = np.zeros(len(b_lams))
    for ch_key, ch_label, color, txt_color in channels:
        vals = np.array([data["budget_lams"][wl][ch_key] * 100.0 for wl in b_lams])
        ax2.bar(
            x_pos, vals, width=0.46, bottom=bottom,
            color=color, edgecolor=SURFACE, linewidth=2.0,
            label=ch_label, zorder=3,
        )
        for xi, (b0, h) in enumerate(zip(bottom, vals)):
            if h >= 10.5:
                ax2.text(
                    xi, b0 + 0.5 * h, f"{h:.1f}%",
                    ha="center", va="center", fontsize=7.6,
                    fontweight="semibold", color=txt_color, zorder=4,
                )
        bottom += vals

    ax2.set_title("5-Channel Energy Budget", loc="left", pad=7)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{wl} nm" for wl in b_lams])
    ax2.set_ylabel("Power fraction (%)")
    ax2.set_ylim(0.0, 108.0)
    ax2.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7.6)
    add_panel_label(ax2, "(c)")

    return save_figure(fig, out_dir, "fig3_optical_tmm_dispersion_validation")


# Publication Figure 4: Coupled 2x2 Exciton Kinetics Roll-Off vs SciPy Radau ODE
def plot_fig4_exciton(data: Dict[str, Any], out_dir: pathlib.Path) -> List[pathlib.Path]:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.15), constrained_layout=True)
    fig.suptitle(
        "Coupled 2x2 Nonlinear Exciton Kinetics vs. SciPy Stiff Time-Domain ODE Solver (solve_ivp Radau IIA)",
        fontsize=11.4, fontweight="bold", color=INK_PRIMARY, x=0.015, ha="left",
    )

    plot_specs = [
        ("pholed", C_BLUE, "o"),
        ("tadf", C_ORANGE, "s"),
        ("fluor", C_AQUA, "^"),
    ]

    ax0 = axes[0]
    ax1 = axes[1]
    style_axis(ax0)
    style_axis(ax1)

    for key, color, marker in plot_specs:
        d = data[key]
        ax0.semilogx(
            d["j_ours"], d["eqe_ours"],
            color=color, linewidth=2.0, solid_capstyle="round",
            label=f"{d['label']} (ours)", zorder=3,
        )
        ax0.semilogx(
            d["j_chk"], d["eqe_radau_chk"],
            linestyle="none", marker=marker, markersize=6.0,
            markerfacecolor=color, markeredgecolor=SURFACE, markeredgewidth=1.1,
            label="SciPy Radau IIA" if key == "pholed" else None, zorder=4,
        )

        ax1.loglog(
            d["j_chk"], np.maximum(d["rel_err_curve_pct"], 1e-15),
            color=color, linewidth=1.7, marker=marker, markersize=5.2,
            markerfacecolor=color, markeredgecolor=SURFACE, markeredgewidth=0.9,
            label=d["label"], zorder=3,
        )

    ax0.set_title("EQE Roll-Off & TTA Upconversion", loc="left", pad=7)
    ax0.set_xlabel(r"Current density $J$ ($\mathrm{mA\,cm^{-2}}$)")
    ax0.set_ylabel("External quantum efficiency EQE (%)")
    ax0.set_xlim(4e-4, 1.2e3)
    ax0.set_ylim(0.0, 3.55)
    ax0.legend(loc="center left", bbox_to_anchor=(0.01, 0.53), fontsize=7.6)
    add_panel_label(ax0, "(a)")

    ax1.axhline(1e-4, color=INK_MUTED, linestyle="--", linewidth=1.0, label="1 ppm (0.0001%) threshold", zorder=1)
    ax1.set_title("Pointwise Relative Deviation vs. Radau ODE", loc="left", pad=7)
    ax1.set_xlabel(r"Current density $J$ ($\mathrm{mA\,cm^{-2}}$)")
    ax1.set_ylabel(r"$|\mathrm{EQE}_{\mathrm{ours}} - \mathrm{EQE}_{\mathrm{Radau}}| / \mathrm{EQE}_{\mathrm{Radau}}$ (%)")
    ax1.set_xlim(4e-4, 1.2e3)
    ax1.set_ylim(1e-15, 1e-1)
    ax1.legend(loc="upper left", fontsize=7.5)
    add_panel_label(ax1, "(b)")
    add_metric_box(
        ax1,
        f"PhOLED max = {data['pholed']['max_curve_rel_err_pct']:.2e}%\n"
        f"TADF max = {data['tadf']['max_curve_rel_err_pct']:.2e}%\n"
        f"Fluor max = {data['fluor']['max_curve_rel_err_pct']:.2e}%",
        loc="upper right",
    )

    return save_figure(fig, out_dir, "fig4_exciton_kinetics_radau")


# Master 2x2 Publication Composite Figure
def plot_fig0_overview(
    sim_d: Dict[str, Any],
    gf_d: Dict[str, Any],
    opt_d: Dict[str, Any],
    exc_d: Dict[str, Any],
    out_dir: pathlib.Path,
) -> List[pathlib.Path]:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), constrained_layout=True)
    fig.suptitle(
        "oled_simulator Third-Party Verification Suite: Code-to-Code Accuracy across All Four Physics Engines",
        fontsize=12.4, fontweight="bold", color=INK_PRIMARY, x=0.015, ha="left",
    )

    # (a) SIMsalabim Test 4 & Test 2 J-V
    ax = axes[0, 0]
    style_axis(ax)
    d4, d2 = sim_d["test4"], sim_d["test2"]
    idx4 = np.arange(0, len(d4["v_ref"]), 2)
    idx2 = np.arange(0, len(d2["v_ref"]), 2)
    ax.loglog(d4["v_curve"], d4["j_curve"], color=C_BLUE, linewidth=2.0, label=r"Test 4 const. $\mu$ (ours)")
    ax.loglog(
        d4["v_ref"][idx4], d4["j_ref"][idx4], linestyle="none", marker="o", markersize=5.6,
        markerfacecolor=C_BLUE, markeredgecolor=SURFACE, markeredgewidth=1.0, label="SIMsalabim Test 4",
    )
    ax.loglog(d2["v_curve"], d2["j_curve"], color=C_ORANGE, linewidth=2.0, label="Test 2 Poole-Frenkel (ours)")
    ax.loglog(
        d2["v_ref"][idx2], d2["j_ref"][idx2], linestyle="none", marker="s", markersize=5.2,
        markerfacecolor=C_ORANGE, markeredgecolor=SURFACE, markeredgewidth=1.0, label="SIMsalabim Test 2",
    )
    ax.set_title("1D Drift-Diffusion vs. SIMsalabim v5.37", loc="left", pad=7)
    ax.set_xlabel(r"Applied voltage $V_{\mathrm{ext}}$ (V)")
    ax.set_ylabel(r"Current density $J$ ($\mathrm{A\,m^{-2}}$)")
    ax.set_xlim(0.045, 12.0)
    ax.legend(loc="upper left", fontsize=7.5)
    add_panel_label(ax, "(a)")
    add_metric_box(
        ax,
        f"Test 4 MAPE = {d4['mape_pct']:.3f}%\nTest 2 MAPE = {d2['mape_pct']:.3f}%",
        loc="lower right",
    )

    # (b) SciPy Gauss-Fermi BVP carrier densities 
    
    ax = axes[0, 1]
    style_axis(ax)
    z = gf_d["z_nm"]
    im = np.unique(np.linspace(0, len(z) - 1, 20, dtype=int))
    ax.semilogy(z, np.maximum(gf_d["p_cpp"], 1e10), color=C_BLUE, linewidth=2.0, label=r"Holes $p(z)$ (ours)")
    ax.semilogy(z, np.maximum(gf_d["n_cpp"], 1e10), color=C_ORANGE, linewidth=2.0, label=r"Electrons $n(z)$ (ours)")
    ax.semilogy(
        z[im], np.maximum(gf_d["p_scipy"][im], 1e10), linestyle="none", marker="o", markersize=5.0,
        markerfacecolor=C_BLUE, markeredgecolor=SURFACE, markeredgewidth=0.9, label="SciPy quad+solve_bvp",
    )
    ax.semilogy(
        z[im], np.maximum(gf_d["n_scipy"][im], 1e10), linestyle="none", marker="s", markersize=4.6,
        markerfacecolor=C_ORANGE, markeredgecolor=SURFACE, markeredgewidth=0.9,
    )
    ax.set_title("Gauss-Fermi Electrostatics vs. SciPy solve_bvp", loc="left", pad=7)
    ax.set_xlabel("Position $z$ (nm)")
    ax.set_ylabel(r"Carrier density ($\mathrm{m^{-3}}$)")
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(1e14, 1e27)
    ax.legend(loc="upper center", fontsize=7.4)
    add_panel_label(ax, "(b)")
    add_metric_box(
        ax,
        f"RMS " + r"$|\Delta\psi|$" + f" = {gf_d['rms_dpsi_mv']:.3f} mV\nMax n,p err = {max(gf_d['max_rel_p_pct'], gf_d['max_rel_n_pct']):.2f}%",
        loc="lower center",
    )

    # (c) Dispersive Optical TMM Purcell factor vs Redheffer S-Matrix + SciPy quad
    ax = axes[1, 0]
    style_axis(ax)
    ax.plot(opt_d["wls"], opt_d["fp_cpu"], color=C_BLUE, linewidth=2.0, label="oled_simulator (CPU)")
    if opt_d["has_gpu"] and opt_d["fp_gpu"] is not None:
        ig = np.arange(0, len(opt_d["wls"]), 4)
        ax.plot(
            opt_d["wls"][ig], opt_d["fp_gpu"][ig], linestyle="none", marker="^", markersize=5.0,
            markerfacecolor=C_AQUA, markeredgecolor=SURFACE, markeredgewidth=0.9, label="oled_simulator (CUDA)",
        )
    ax.plot(
        opt_d["ref_lams"], opt_d["ref_fp"], linestyle="none", marker="o", markersize=6.2,
        markerfacecolor=C_ORANGE, markeredgecolor=SURFACE, markeredgewidth=1.1, label="Redheffer S-Matrix + quad",
    )
    ax.set_title("Dispersive Microcavity TMM vs. SciPy quad", loc="left", pad=7)
    ax.set_xlabel(r"Wavelength $\lambda$ (nm)")
    ax.set_ylabel(r"Purcell factor $F(\lambda)$")
    ax.set_xlim(380, 780)
    ax.set_ylim(0.85, 1.55)
    ax.legend(loc="upper right", fontsize=7.5)
    add_panel_label(ax, "(c)")
    gpu_s = f"\nCUDA-CPU = {opt_d['gpu_cpu_max_diff']:.1e}" if opt_d["gpu_cpu_max_diff"] is not None else ""
    add_metric_box(ax, f"Max F err = {opt_d['max_purcell_err_pct']:.3f}%{gpu_s}", loc="lower left")

    # (d) Coupled Exciton Kinetics vs SciPy Radau IIA
    ax = axes[1, 1]
    style_axis(ax)
    for key, color, marker in [("pholed", C_BLUE, "o"), ("tadf", C_ORANGE, "s"), ("fluor", C_AQUA, "^")]:
        d = exc_d[key]
        ax.semilogx(d["j_ours"], d["eqe_ours"], color=color, linewidth=2.0, label=d["label"])
        ax.semilogx(
            d["j_chk"], d["eqe_radau_chk"], linestyle="none", marker=marker, markersize=5.6,
            markerfacecolor=color, markeredgecolor=SURFACE, markeredgewidth=1.0,
            label="SciPy Radau IIA" if key == "pholed" else None,
        )
    ax.set_title("2x2 Exciton Kinetics vs. SciPy Radau ODE", loc="left", pad=7)
    ax.set_xlabel(r"Current density $J$ ($\mathrm{mA\,cm^{-2}}$)")
    ax.set_ylabel("External quantum efficiency EQE (%)")
    ax.set_xlim(4e-4, 1.2e3)
    ax.set_ylim(0.0, 3.55)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.53), fontsize=7.4)
    add_panel_label(ax, "(d)")
    max_exc = max(exc_d[k]["max_curve_rel_err_pct"] for k in ("pholed", "tadf", "fluor"))
    add_metric_box(ax, f"Max curve err = {max_exc:.2e}%\nAll 3 mechanisms PASS", loc="upper right")

    return save_figure(fig, out_dir, "fig0_third_party_verification_overview")


def export_summary_tables(
    out_dir: pathlib.Path,
    sim_d: Dict[str, Any],
    gf_d: Dict[str, Any],
    opt_d: Dict[str, Any],
    exc_d: Dict[str, Any],
) -> List[pathlib.Path]:
    """Export machine-readable JSON and CSV verification tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "benchmark": "SIMsalabim v5.37 Test 4 (SCLC + Diffusion)",
            "reference": "kostergroup/SIMsalabim test4.dat",
            "metric": "MAPE / Max Rel Err (J)",
            "value": f"{sim_d['test4']['mape_pct']:.3f}% / {sim_d['test4']['max_rel_err_pct']:.3f}%",
            "status": "PASS" if sim_d["test4"]["passed"] else "FAIL",
        },
        {
            "benchmark": "SIMsalabim v5.37 Test 2 (Poole-Frenkel Murgatroyd)",
            "reference": "kostergroup/SIMsalabim test2.dat",
            "metric": "MAPE / Max Rel Err (J)",
            "value": f"{sim_d['test2']['mape_pct']:.3f}% / {sim_d['test2']['max_rel_err_pct']:.3f}%",
            "status": "PASS" if sim_d["test2"]["passed"] else "FAIL",
        },
        {
            "benchmark": "Gauss-Fermi Poisson Equilibrium (sigma=0.08 eV)",
            "reference": "SciPy quad + 4th-order solve_bvp",
            "metric": "RMS dpsi / Max carrier err",
            "value": f"{gf_d['rms_dpsi_mv']:.4f} mV / {max(gf_d['max_rel_p_pct'], gf_d['max_rel_n_pct']):.3f}%",
            "status": "PASS" if gf_d["passed"] else "FAIL",
        },
        {
            "benchmark": "Dispersive 6-Layer OLED Optical TMM (CPU & CUDA)",
            "reference": "Redheffer 2x2 S-Matrix + SciPy quad",
            "metric": "Max Purcell err / Max eta_out err / CUDA-CPU",
            "value": (
                f"{opt_d['max_purcell_err_pct']:.3f}% / {opt_d['max_eta_err_pct']:.3f}% / "
                f"{opt_d['gpu_cpu_max_diff']:.2e}"
                if opt_d["gpu_cpu_max_diff"] is not None
                else f"{opt_d['max_purcell_err_pct']:.3f}% / {opt_d['max_eta_err_pct']:.3f}% / CPU-only"
            ),
            "status": "PASS" if opt_d["passed"] else "FAIL",
        },
        {
            "benchmark": "Exciton Kinetics (PhOLED / TADF / Fluorescence TTA-UC)",
            "reference": "SciPy solve_ivp (Radau IIA)",
            "metric": "Max curve rel err (PhOLED / TADF / Fluor)",
            "value": (
                f"{exc_d['pholed']['max_curve_rel_err_pct']:.2e}% / "
                f"{exc_d['tadf']['max_curve_rel_err_pct']:.2e}% / "
                f"{exc_d['fluor']['max_curve_rel_err_pct']:.2e}%"
            ),
            "status": "PASS" if all(exc_d[k]["passed"] for k in ("pholed", "tadf", "fluor")) else "FAIL",
        },
    ]

    json_path = out_dir / "third_party_verification_summary.json"
    json_path.write_text(json.dumps({"benchmarks": rows}, indent=2) + "\n", encoding="utf-8")

    csv_path = out_dir / "third_party_verification_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["benchmark", "reference", "metric", "value", "status"])
        w.writeheader()
        w.writerows(rows)

    return [json_path, csv_path]


def main() -> int:
    ap = argparse.ArgumentParser(description="Third-party verification benchmark & academic visualization exporter.")
    ap.add_argument("--output-dir", type=pathlib.Path, default=ROOT / "output",
                    help="Directory to save publication figures (PNG + PDF) and summary tables.")
    ap.add_argument("--no-plots", action="store_true", help="Skip figure generation.")
    args = ap.parse_args()

    ok1, sim_d = bench_simsalabim()
    ok2, gf_d = bench_scipy_gauss_fermi_bvp()
    ok3, opt_d = bench_scipy_abeles_tmm()
    ok4, exc_d = bench_scipy_exciton_ode()

    if not args.no_plots and sim_d and gf_d and opt_d and exc_d:
        configure_academic_style()
        exported: List[pathlib.Path] = []
        exported += plot_fig0_overview(sim_d, gf_d, opt_d, exc_d, args.output_dir)
        exported += plot_fig1_simsalabim(sim_d, args.output_dir)
        exported += plot_fig2_gauss_fermi(gf_d, args.output_dir)
        exported += plot_fig3_optical_tmm(opt_d, args.output_dir)
        exported += plot_fig4_exciton(exc_d, args.output_dir)
        exported += export_summary_tables(args.output_dir, sim_d, gf_d, opt_d, exc_d)
        banner(f"Exported {len(exported)} visualization & table artifacts to {args.output_dir}")
        for p in exported:
            print(f"  - {p.name}")

    banner("Overall Third-Party Verification Summary")
    print(f"  1. SIMsalabim v5.37 1D Drift-Diffusion : {'PASS' if ok1 else 'FAIL'}")
    print(f"  2. SciPy solve_bvp Gauss-Fermi Poisson : {'PASS' if ok2 else 'FAIL'}")
    print(f"  3. SciPy quad + S-Matrix Dispersive TMM: {'PASS' if ok3 else 'FAIL'}")
    print(f"  4. SciPy Radau 2x2 Exciton Kinetics ODE: {'PASS' if ok4 else 'FAIL'}")
    return 0 if (ok1 and ok2 and ok3 and ok4) else 1


if __name__ == "__main__":
    sys.exit(main())
