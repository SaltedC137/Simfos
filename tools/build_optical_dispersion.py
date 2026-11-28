#!/usr/bin/env python3
"""Standalone preprocessing utility for OLED complex refractive index dispersion.

Reads public optical dispersion datasets from:
  - data/01_oled_organic_nk_dispersion/ (Aulika et al., Zenodo 15051868 & 15211713)
  - data/02_electrode_substrate_nk_dispersion/ (refractiveindex.info CC0 YAML)

Converts ANGSTROMS/E1E2, eV/nk, tabulated nk/n/k, and Sellmeier formula 1/2
datasets onto a unified visible wavelength grid (380-780 nm, 5 nm step, 81 pts)
and writes config/optical_dispersion.json without touching the C++ core library.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Dict, List, Optional, Tuple

# Exact SI 2019 CODATA photon energy conversion: hc / (q * 1e-9 m) [eV * nm]
HC_OVER_Q_NM_EV = (6.62607015e-34 * 2.99792458e8) / (1.602176634e-19 * 1.0e-9)

GRID_MIN_NM = 380.0
GRID_MAX_NM = 780.0
GRID_STEP_NM = 5.0
GRID_WAVELENGTHS_NM = [
    GRID_MIN_NM + i * GRID_STEP_NM
    for i in range(int(round((GRID_MAX_NM - GRID_MIN_NM) / GRID_STEP_NM)) + 1)
]


def eps_to_nk(e1: float, e2: float) -> Tuple[float, float]:
    """Convert complex dielectric function eps = e1 + i*e2 to (n, k) with k >= 0."""
    e2_pos = max(e2, 0.0)
    mod = math.hypot(e1, e2_pos)
    n = math.sqrt(max(0.0, 0.5 * (mod + e1)))
    k = math.sqrt(max(0.0, 0.5 * (mod - e1)))
    return n, k


def interp_linear_clamped(
    xs: List[float], ys: List[float], x_query: float
) -> float:
    """Piecewise-linear interpolation on strictly sorted xs with flat endpoint clamping."""
    if not xs:
        raise ValueError("Empty table for interpolation")
    if x_query <= xs[0]:
        return ys[0]
    if x_query >= xs[-1]:
        return ys[-1]
    lo = 0
    hi = len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x_query:
            lo = mid
        else:
            hi = mid
    dx = xs[hi] - xs[lo]
    if dx <= 0.0:
        return ys[lo]
    t = (x_query - xs[lo]) / dx
    return ys[lo] * (1.0 - t) + ys[hi] * t


def resample_nk(
    lam_nm: List[float],
    n_vals: List[float],
    k_vals: List[float],
    grid_nm: List[float] = GRID_WAVELENGTHS_NM,
) -> Tuple[List[float], List[float]]:
    """Sort by ascending wavelength, deduplicate, and resample onto grid_nm."""
    pairs = sorted(zip(lam_nm, n_vals, k_vals), key=lambda t: t[0])
    xs: List[float] = []
    ns: List[float] = []
    ks: List[float] = []
    for x, nv, kv in pairs:
        if xs and abs(x - xs[-1]) < 1e-9:
            ns[-1] = 0.5 * (ns[-1] + nv)
            ks[-1] = 0.5 * (ks[-1] + kv)
        else:
            xs.append(x)
            ns.append(nv)
            ks.append(kv)
    if xs[0] > grid_nm[0] + 25.0 or xs[-1] < grid_nm[-1] - 25.0:
        raise ValueError(
            f"Wavelength coverage [{xs[0]:.1f}, {xs[-1]:.1f}] nm does not cover "
            f"visible band [{grid_nm[0]:.1f}, {grid_nm[-1]:.1f}] nm"
        )
    out_n = [round(max(interp_linear_clamped(xs, ns, g), 1e-4), 6) for g in grid_nm]
    out_k = [round(max(interp_linear_clamped(xs, ks, g), 0.0), 6) for g in grid_nm]
    return out_n, out_k


def parse_aulika_mat(path: pathlib.Path) -> Tuple[List[float], List[float], List[float], str]:
    """Parse Aulika et al. Woollam .mat files (ANGSTROMS/E1E2, eV/nk, eV/E1E2)."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    if len(lines) < 4:
        raise ValueError(f"Malformed .mat file (too short): {path}")
    unit_line = lines[1].strip().lower()
    kind_line = lines[2].strip().lower()

    if unit_line.startswith("ang"):
        x_mode = "angstrom"
    elif unit_line == "ev":
        x_mode = "ev"
    elif unit_line == "nm":
        x_mode = "nm"
    else:
        raise ValueError(f"Unsupported .mat x-axis unit '{lines[1].strip()}' in {path.name}")

    if kind_line == "e1e2":
        y_mode = "e1e2"
    elif kind_line == "nk":
        y_mode = "nk"
    else:
        raise ValueError(f"Unsupported .mat data kind '{lines[2].strip()}' in {path.name}")

    lam_nm: List[float] = []
    n_vals: List[float] = []
    k_vals: List[float] = []
    for raw in lines[3:]:
        parts = raw.split()
        if len(parts) < 3:
            continue
        try:
            x = float(parts[0])
            c1 = float(parts[1])
            c2 = float(parts[2])
        except ValueError:
            continue
        if x_mode == "angstrom":
            wl = x * 0.1
        elif x_mode == "ev":
            if x <= 0.0:
                continue
            wl = HC_OVER_Q_NM_EV / x
        else:
            wl = x
        if y_mode == "e1e2":
            nv, kv = eps_to_nk(c1, c2)
        else:
            nv, kv = c1, max(c2, 0.0)
        lam_nm.append(wl)
        n_vals.append(nv)
        k_vals.append(kv)

    return lam_nm, n_vals, k_vals, f"{lines[1].strip()}/{lines[2].strip()}"


def parse_aulika_uniaxial_iso(
    path_x: pathlib.Path, path_z: pathlib.Path
) -> Tuple[List[float], List[float], List[float]]:
    """Compute isotropic effective (n, k) from uniaxial (e1x, e2x) and (e1z, e2z):
       eps_iso = (2 * eps_x + eps_z) / 3.
    """
    def read_raw_eps(p: pathlib.Path) -> Tuple[List[float], List[float], List[float]]:
        lines = p.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        ws, e1s, e2s = [], [], []
        for raw in lines[3:]:
            parts = raw.split()
            if len(parts) < 3:
                continue
            try:
                ws.append(float(parts[0]) * 0.1)
                e1s.append(float(parts[1]))
                e2s.append(float(parts[2]))
            except ValueError:
                continue
        return ws, e1s, e2s

    wx, e1x, e2x = read_raw_eps(path_x)
    wz, e1z, e2z = read_raw_eps(path_z)
    lam_nm, n_vals, k_vals = [], [], []
    for w, a1, a2 in zip(wx, e1x, e2x):
        b1 = interp_linear_clamped(wz, e1z, w)
        b2 = interp_linear_clamped(wz, e2z, w)
        iso1 = (2.0 * a1 + b1) / 3.0
        iso2 = (2.0 * a2 + b2) / 3.0
        nv, kv = eps_to_nk(iso1, iso2)
        lam_nm.append(w)
        n_vals.append(nv)
        k_vals.append(kv)
    return lam_nm, n_vals, k_vals


def eval_sellmeier_formula(
    formula_type: str, coeffs: List[float], lam_um: float
) -> float:
    """Evaluate refractiveindex.info formula 1 or formula 2 at wavelength lam_um [um]."""
    l2 = lam_um * lam_um
    n2 = 1.0 + coeffs[0]
    i = 1
    while i + 1 < len(coeffs):
        c_num = coeffs[i]
        c_den = coeffs[i + 1]
        if formula_type == "formula 1":
            n2 += (c_num * l2) / (l2 - c_den * c_den)
        elif formula_type == "formula 2":
            n2 += (c_num * l2) / (l2 - c_den)
        else:
            raise ValueError(f"Unsupported dispersion formula: {formula_type}")
        i += 2
    return math.sqrt(max(n2, 1.0e-8))


def parse_refractiveindex_yml(
    path: pathlib.Path, grid_nm: List[float] = GRID_WAVELENGTHS_NM
) -> Tuple[List[float], List[float], str]:
    """Parse refractiveindex.info YAML (tabulated nk/n/k and Sellmeier formula 1/2)
    using only Python stdlib, returning (n, k) resampled onto grid_nm."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    blocks: List[Dict[str, object]] = []
    in_data = False
    cur: Optional[Dict[str, object]] = None
    in_tab_data = False

    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if raw.startswith("DATA:"):
            in_data = True
            continue
        if in_data and not raw.startswith(" ") and not raw.startswith("\t"):
            in_data = False
            cur = None
            in_tab_data = False
            continue
        if not in_data:
            continue

        if stripped.startswith("- type:"):
            cur = {"type": stripped.split(":", 1)[1].strip(), "rows": []}
            blocks.append(cur)
            in_tab_data = False
            continue
        if cur is None:
            continue
        if stripped.startswith("wavelength_range:"):
            parts = stripped.split(":", 1)[1].split()
            cur["range_um"] = (float(parts[0]), float(parts[1]))
            in_tab_data = False
        elif stripped.startswith("coefficients:"):
            parts = stripped.split(":", 1)[1].split()
            cur["coeffs"] = [float(x) for x in parts]
            in_tab_data = False
        elif stripped.startswith("data:"):
            in_tab_data = True
        elif in_tab_data:
            parts = stripped.split()
            try:
                nums = [float(x) for x in parts]
            except ValueError:
                in_tab_data = False
                continue
            rows = cur["rows"]
            assert isinstance(rows, list)
            rows.append(nums)

    n_tab: Optional[Tuple[List[float], List[float]]] = None
    k_tab: Optional[Tuple[List[float], List[float]]] = None
    formula_block: Optional[Dict[str, object]] = None
    used_types: List[str] = []

    for blk in blocks:
        btype = str(blk["type"]).lower()
        if btype == "tabulated nk":
            rows = blk["rows"]
            assert isinstance(rows, list)
            ws = [r[0] * 1000.0 for r in rows if len(r) >= 3]
            ns = [r[1] for r in rows if len(r) >= 3]
            ks = [r[2] for r in rows if len(r) >= 3]
            n_tab = (ws, ns)
            k_tab = (ws, ks)
            used_types.append("tabulated nk")
        elif btype == "tabulated n":
            rows = blk["rows"]
            assert isinstance(rows, list)
            ws = [r[0] * 1000.0 for r in rows if len(r) >= 2]
            ns = [r[1] for r in rows if len(r) >= 2]
            n_tab = (ws, ns)
            used_types.append("tabulated n")
        elif btype == "tabulated k":
            rows = blk["rows"]
            assert isinstance(rows, list)
            ws = [r[0] * 1000.0 for r in rows if len(r) >= 2]
            ks = [r[1] for r in rows if len(r) >= 2]
            k_tab = (ws, ks)
            used_types.append("tabulated k")
        elif btype in ("formula 1", "formula 2"):
            formula_block = blk
            used_types.append(btype)

    out_n: List[float] = []
    out_k: List[float] = []

    if n_tab is not None:
        ws_n, ns = zip(*sorted(zip(n_tab[0], n_tab[1])))
        ws_n_l, ns_l = list(ws_n), list(ns)
        if ws_n_l[0] > grid_nm[0] + 25.0 or ws_n_l[-1] < grid_nm[-1] - 25.0:
            raise ValueError(
                f"{path.name}: n table [{ws_n_l[0]:.1f}, {ws_n_l[-1]:.1f}] nm "
                f"does not cover visible band"
            )
        out_n = [round(max(interp_linear_clamped(ws_n_l, ns_l, g), 1e-4), 6) for g in grid_nm]
    elif formula_block is not None:
        rng = formula_block.get("range_um")
        if rng is not None:
            rmin, rmax = rng  # type: ignore[misc]
            if rmin * 1000.0 > grid_nm[0] + 1.0 or rmax * 1000.0 < grid_nm[-1] - 1.0:
                raise ValueError(
                    f"{path.name}: formula range [{rmin*1000:.1f}, {rmax*1000:.1f}] nm "
                    f"does not cover visible band"
                )
        ftype = str(formula_block["type"]).lower()
        coeffs = formula_block["coeffs"]
        assert isinstance(coeffs, list)
        out_n = [
            round(eval_sellmeier_formula(ftype, coeffs, g * 1e-3), 6)
            for g in grid_nm
        ]
    else:
        raise ValueError(f"No refractive index n data found in {path.name}")

    if k_tab is not None:
        ws_k, ks = zip(*sorted(zip(k_tab[0], k_tab[1])))
        ws_k_l, ks_l = list(ws_k), list(ks)
        out_k = [round(max(interp_linear_clamped(ws_k_l, ks_l, g), 0.0), 6) for g in grid_nm]
    else:
        out_k = [0.0 for _ in grid_nm]

    return out_n, out_k, "+".join(used_types)


def build_optical_dispersion(data_dir: pathlib.Path, out_path: pathlib.Path) -> None:
    dir01_v1 = data_dir / "01_oled_organic_nk_dispersion" / "v0.1_19_materials"
    dir01_v2 = data_dir / "01_oled_organic_nk_dispersion" / "v0.2_tg_updates"
    dir02 = data_dir / "02_electrode_substrate_nk_dispersion"

    entries: List[Dict[str, object]] = []

    # 1. Cross-validate v0.1 E1E2 vs v0.2 eV/nk on BPhen & TAPC to guarantee unit/math exactness.
    for v1_name, v2_name in [
        ("BPhen_81nm_e1e2_on_ITO.mat", "BPhen_81nm_nk_on_ITO.mat"),
        ("TAPC_100nm_e1e2_on_ITO.mat", "TAPC_100nm_nk_on_ITO.mat"),
    ]:
        p1, p2 = dir01_v1 / v1_name, dir01_v2 / v2_name
        if p1.is_file() and p2.is_file():
            n1, k1 = resample_nk(*parse_aulika_mat(p1)[:3])
            n2, k2 = resample_nk(*parse_aulika_mat(p2)[:3])
            dn = max(abs(a - b) for a, b in zip(n1, n2))
            dk = max(abs(a - b) for a, b in zip(k1, k2))
            if dn > 2e-3 or dk > 2e-3:
                raise RuntimeError(
                    f"E1E2 vs eV/nk mismatch on {v1_name} vs {v2_name}: dn={dn}, dk={dk}"
                )
            print(f"[check] {v1_name} vs {v2_name}: max |dn|={dn:.2e}, max |dk|={dk:.2e}")

    # 2. Organic OLED transport/host/HIL materials (Aulika et al., Zenodo 15051868 & 15211713).
    # Prefer films deposited on ITO (realistic OLED substrate) when available, else Qz;
    # use v0.2 direct eV/nk for BPhen and TAPC where updated.
    organic_specs = [
        ("B3PymPm", [], dir01_v1 / "B3PymPm_44nm_e1e2_mean_on_ITO.mat", "Aulika et al. (Zenodo 15051868, on ITO)"),
        ("Bphen", ["BPhen", "4,7-diphenyl-1,10-phenanthroline"], dir01_v2 / "BPhen_81nm_nk_on_ITO.mat", "Aulika et al. (Zenodo 15211713 v0.2, on ITO)"),
        ("CBP", ["4,4'-bis(N-carbazolyl)-1,1'-biphenyl"], dir01_v1 / "CBP_355nm_e1e2_on_ITO.mat", "Aulika et al. (Zenodo 15051868, on ITO)"),
        ("CzSi", ["9-(4-tert-butylphenyl)-3,6-bis(triphenylsilyl)-9H-carbazole"], dir01_v1 / "CzSi_82nm_e1e2_on_ITO.mat", "Aulika et al. (Zenodo 15051868, on ITO)"),
        ("DPEPO", [], dir01_v1 / "DPEPO_106nm_e1e2_on_ITO.mat", "Aulika et al. (Zenodo 15051868, on ITO)"),
        ("HAT-CN", ["HATCN", "HAT-CN6", "HATCN6"], dir01_v1 / "HAT-CN6_58nm_e1e2_on_ITO.mat", "Aulika et al. (Zenodo 15051868, on ITO)"),
        ("mCBP", [], dir01_v1 / "mCBP_55nm_e1e2_on_Qz.mat", "Aulika et al. (Zenodo 15051868, on Qz)"),
        ("mCP", ["1,3-bis(N-carbazolyl)benzene"], dir01_v1 / "mCP_83nm_e1e2_on_ITO.mat", "Aulika et al. (Zenodo 15051868, on ITO)"),
        ("M-MTDATA", ["m-MTDATA", "MTDATA"], dir01_v1 / "M-MTDATA_128nm_e1e2_on_ITO.mat", "Aulika et al. (Zenodo 15051868, on ITO)"),
        ("NPB", ["NPD", "alpha-NPD", "a-NPD"], dir01_v1 / "NPB_279nm_e1e2_on_ITO.mat", "Aulika et al. (Zenodo 15051868, on ITO)"),
        ("OXD-7", ["OXD7"], dir01_v1 / "OXD-7_212nm_e1e2_on_ITO.mat", "Aulika et al. (Zenodo 15051868, on ITO)"),
        ("PO-T2T", ["POT2T"], dir01_v1 / "PO-T2T_87nm_e1e2_on_ITO.mat", "Aulika et al. (Zenodo 15051868, on ITO)"),
        ("Spiro-OMeTAD", ["spiro-OMeTAD"], dir01_v1 / "Spiro-OMeTAD_132nm_e1e2_mean_on_ITO.mat", "Aulika et al. (Zenodo 15051868, on ITO)"),
        ("TAPC", [], dir01_v2 / "TAPC_100nm_nk_on_ITO.mat", "Aulika et al. (Zenodo 15211713 v0.2, on ITO)"),
        ("TAZ", [], dir01_v1 / "TAZ_42nm_e1e2_on_ITO.mat", "Aulika et al. (Zenodo 15051868, on ITO)"),
        ("TCTA", [], dir01_v1 / "TCTA_52nm_e1e2_on_Qz.mat", "Aulika et al. (Zenodo 15051868, on Qz)"),
        ("TPBi", [], dir01_v1 / "TPBi_280nm_e1e2_on_ITO.mat", "Aulika et al. (Zenodo 15051868, on ITO)"),
        ("TPD", [], dir01_v1 / "TPD_80nm_e1e2_on_ITO.mat", "Aulika et al. (Zenodo 15051868, on ITO)"),
    ]

    for name, aliases, fpath, cite in organic_specs:
        lam, nv, kv, fmt = parse_aulika_mat(fpath)
        n_res, k_res = resample_nk(lam, nv, kv)
        entries.append({
            "name": name,
            "aliases": aliases,
            "category": "organic",
            "source_file": str(fpath.relative_to(data_dir)),
            "format": fmt,
            "citation": cite,
            "n": n_res,
            "k": k_res,
        })

    # NBphen is uniaxial anisotropic (e1x/e2x + e1z/e2z): compute isotropic average eps_iso = (2*eps_x + eps_z)/3.
    nbp_x = dir01_v1 / "NBphen_100nm_e1x_e2x_on_ITO.mat"
    nbp_z = dir01_v1 / "NBphen_100nm_e1z_e2z_on_ITO.mat"
    if nbp_x.is_file() and nbp_z.is_file():
        lam, nv, kv = parse_aulika_uniaxial_iso(nbp_x, nbp_z)
        n_res, k_res = resample_nk(lam, nv, kv)
        entries.append({
            "name": "NBphen",
            "aliases": ["NBPhen"],
            "category": "organic",
            "source_file": f"{nbp_x.relative_to(data_dir)} + {nbp_z.relative_to(data_dir)}",
            "format": "ANGSTROMS/E1E2_uniaxial_iso",
            "citation": "Aulika et al. (Zenodo 15051868, on ITO, isotropic eps=(2*eps_x+eps_z)/3)",
            "n": n_res,
            "k": k_res,
        })

    # 3. Electrodes, inorganic interlayers, and glass substrates (refractiveindex.info CC0 YAML).
    # Note: 04_ITO_Konig.yml covers 252-1000 nm (full visible range, whereas Moerland starts at 401 nm);
    # 08_MoO3_Stelling.yml is isotropic thin-film MoO3 over 301-899 nm;
    # 12_N_BK7_Schott.yml covers 300-2500 nm (whereas 11_BK7_Lane.yml is 5-33 um IR-only).
    inorg_specs = [
        ("Al", ["aluminum", "aluminium", "cathode"], dir02 / "01_Al_Rakic.yml", "electrode", "Rakic (1995), Appl. Opt. 34, 4755"),
        ("Ag", ["silver"], dir02 / "02_Ag_Johnson.yml", "electrode", "Johnson & Christy (1972), Phys. Rev. B 6, 4370"),
        ("Au", ["gold"], dir02 / "03_Au_Johnson.yml", "electrode", "Johnson & Christy (1972), Phys. Rev. B 6, 4370"),
        ("ITO", ["indium tin oxide", "anode"], dir02 / "04_ITO_Konig.yml", "electrode", "Konig et al. (2014), ACS Nano 8, 6182"),
        ("LiF", ["lithium fluoride"], dir02 / "06_LiF_Li.yml", "interlayer", "Li (1976), J. Phys. Chem. Ref. Data 5, 329"),
        ("MoO3", ["MoOx", "molybdenum trioxide"], dir02 / "08_MoO3_Stelling.yml", "interlayer", "Stelling et al. (2017), Sci. Rep. 7, 42530"),
        ("PEDOT:PSS", ["PEDOTPSS"], dir02 / "09_PEDOT_PSS_Chen.yml", "interlayer", "Chen et al. (2015), J. Mater. Chem. A 3, 9152"),
        ("SiO2", ["fused silica", "quartz", "Qz"], dir02 / "10_SiO2_Malitson.yml", "substrate", "Malitson (1965), J. Opt. Soc. Am. 55, 1205"),
        ("N-BK7", ["BK7", "glass", "substrate"], dir02 / "12_N_BK7_Schott.yml", "substrate", "SCHOTT N-BK7 optical glass catalog"),
    ]

    for name, aliases, fpath, cat, cite in inorg_specs:
        n_res, k_res, fmt = parse_refractiveindex_yml(fpath)
        entries.append({
            "name": name,
            "aliases": aliases,
            "category": cat,
            "source_file": str(fpath.relative_to(data_dir)),
            "format": fmt,
            "citation": cite,
            "n": n_res,
            "k": k_res,
        })

    doc = {
        "schema_version": "oled-optical-dispersion/1.0",
        "description": (
            "Unified complex refractive index dispersion tables n(lambda), k(lambda) "
            "resampled to 380-780 nm (5 nm step, 81 points) from Aulika et al. "
            "(Zenodo 15051868 & 15211713) and refractiveindex.info CC0 YAML datasets."
        ),
        "wavelength_unit": "nm",
        "wavelengths_nm": GRID_WAVELENGTHS_NM,
        "materials": entries,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    # Summary audit table
    i380 = 0
    i450 = GRID_WAVELENGTHS_NM.index(450.0)
    i520 = GRID_WAVELENGTHS_NM.index(520.0)
    i620 = GRID_WAVELENGTHS_NM.index(620.0)
    i780 = len(GRID_WAVELENGTHS_NM) - 1
    print(f"\nGenerated {out_path} with {len(entries)} materials ({len(GRID_WAVELENGTHS_NM)} wavelengths: 380..780 nm @ 5 nm):")
    print(f"  {'Material':<14} {'Cat':<10} | {'n@380':>6} {'k@380':>7} | {'n@450':>6} {'k@450':>7} | {'n@520':>6} {'k@520':>7} | {'n@620':>6} {'k@620':>7} | {'n@780':>6} {'k@780':>7}")
    for e in entries:
        n = e["n"]
        k = e["k"]
        assert isinstance(n, list) and isinstance(k, list)
        print(
            f"  {e['name']:<14} {e['category']:<10} | "
            f"{n[i380]:6.3f} {k[i380]:7.4f} | {n[i450]:6.3f} {k[i450]:7.4f} | "
            f"{n[i520]:6.3f} {k[i520]:7.4f} | {n[i620]:6.3f} {k[i620]:7.4f} | "
            f"{n[i780]:6.3f} {k[i780]:7.4f}"
        )


def main() -> int:
    root = pathlib.Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Build config/optical_dispersion.json from public n,k datasets.")
    ap.add_argument("--data-dir", type=pathlib.Path, default=root / "data")
    ap.add_argument("--output", type=pathlib.Path, default=root / "config" / "optical_dispersion.json")
    args = ap.parse_args()
    build_optical_dispersion(args.data_dir, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
