"""Pembangunan dan pemformatan jejak perhitungan langkah demi langkah untuk Location Search."""

from __future__ import annotations

from typing import Any

import numpy as np

import config
from src.grid_generator import Grid2D, NODE_ANCHOR, NODE_OUTSIDE, NODE_UNKNOWN
from src.interpolation import locate_cell
from src.solvers import gauss_seidel, gaussian_elimination, lu_doolittle


def _nearest_valid_grid_index(x: float, y: float, grid: Grid2D) -> tuple[int, int, float]:
    """Mencari indeks simpul grid valid terdekat dan jaraknya dalam meter."""
    valid_mask = (grid.status != NODE_OUTSIDE) & np.isfinite(grid.values)
    coords = np.argwhere(valid_mask)
    if coords.size == 0:
        raise ValueError("Grid tidak memiliki simpul valid.")
    vx = grid.X[valid_mask]
    vy = grid.Y[valid_mask]
    dists = np.hypot(vx - float(x), vy - float(y))
    best = int(np.argmin(dists))
    ri, rj = int(coords[best, 0]), int(coords[best, 1])
    return ri, rj, float(dists[best])


def build_location_calculation_trace(
    x_utm: float,
    y_utm: float,
    bundle: dict[str, Any],
) -> dict[str, Any] | None:
    """Membangun jejak perhitungan runtut untuk tiga solver pada titik lokasi tertentu."""
    A = bundle.get("A")
    b = bundle.get("b")
    unknown_coords = bundle.get("unknown_coords")
    if A is None or b is None or unknown_coords is None or b.size == 0:
        return None

    grids = bundle["solved_grids"]
    g_gauss: Grid2D = grids["gauss"]
    g_lu: Grid2D = grids["lu"]
    g_gs: Grid2D = grids["gauss_seidel"]

    coord_to_u: dict[tuple[int, int], int] = {
        (int(r), int(c)): idx for idx, (r, c) in enumerate(unknown_coords)
    }
    u_to_coord: dict[int, tuple[int, int]] = {
        idx: (int(r), int(c)) for idx, (r, c) in enumerate(unknown_coords)
    }

    cell = locate_cell(x_utm, y_utm, g_gauss)
    interp_detail: dict[str, Any]
    target_u_idx: int | None = None
    target_from_cell = True

    if cell is not None:
        ci, cj, u_frac, v_frac = cell
        corners_spec = [
            ("Q11", (ci, cj), (1.0 - u_frac) * (1.0 - v_frac)),
            ("Q21", (ci, cj + 1), u_frac * (1.0 - v_frac)),
            ("Q12", (ci + 1, cj), (1.0 - u_frac) * v_frac),
            ("Q22", (ci + 1, cj + 1), u_frac * v_frac),
        ]
        all_valid = all(
            g_gauss.status[r, c] != NODE_OUTSIDE and np.isfinite(g_gauss.values[r, c])
            for _, (r, c), _ in corners_spec
        )
    else:
        all_valid = False
        ci, cj, u_frac, v_frac = 0, 0, 0.0, 0.0
        corners_spec = []

    if all_valid:
        corners: list[dict[str, Any]] = []
        best_unknown_weight = -1.0
        for label, (r, c), weight in corners_spec:
            st = str(g_gauss.status[r, c])
            u_idx = coord_to_u.get((r, c)) if st == NODE_UNKNOWN else None
            if u_idx is not None and weight > best_unknown_weight:
                best_unknown_weight = weight
                target_u_idx = u_idx
            corners.append(
                {
                    "label": label,
                    "ij": (r, c),
                    "status": st,
                    "u_idx": u_idx,
                    "weight": float(weight),
                    "val_gauss": float(g_gauss.values[r, c]),
                    "val_lu": float(g_lu.values[r, c]),
                    "val_gs": float(g_gs.values[r, c]),
                }
            )
        interp_detail = {
            "mode": "bilinear",
            "cell": (ci, cj),
            "u": float(u_frac),
            "v": float(v_frac),
            "corners": corners,
        }
    else:
        ni, nj, dist_m = _nearest_valid_grid_index(x_utm, y_utm, g_gauss)
        st = str(g_gauss.status[ni, nj])
        u_idx = coord_to_u.get((ni, nj)) if st == NODE_UNKNOWN else None
        if u_idx is not None:
            target_u_idx = u_idx
        interp_detail = {
            "mode": "nearest",
            "nearest_ij": (ni, nj),
            "status": st,
            "u_idx": u_idx,
            "distance_m": dist_m,
            "val_gauss": float(g_gauss.values[ni, nj]),
            "val_lu": float(g_lu.values[ni, nj]),
            "val_gs": float(g_gs.values[ni, nj]),
        }

    # Jika semua sudut sel berstatus ANCHOR, ambil simpul UNKNOWN terdekat sebagai representasi SPL
    if target_u_idx is None:
        target_from_cell = False
        unk_rows = unknown_coords[:, 0]
        unk_cols = unknown_coords[:, 1]
        ux = g_gauss.X[unk_rows, unk_cols]
        uy = g_gauss.Y[unk_rows, unk_cols]
        target_u_idx = int(np.argmin(np.hypot(ux - float(x_utm), uy - float(y_utm))))

    tr, tc = u_to_coord[target_u_idx]
    neighbors_info: list[dict[str, Any]] = []
    unknown_terms: list[int] = []
    anchor_terms: list[tuple[tuple[int, int], float]] = []

    for dir_name, (nr, nc) in (
        ("Utara", (tr + 1, tc)),
        ("Selatan", (tr - 1, tc)),
        ("Barat", (tr, tc - 1)),
        ("Timur", (tr, tc + 1)),
    ):
        in_bounds = 0 <= nr < g_gauss.n_rows and 0 <= nc < g_gauss.n_cols
        st = str(g_gauss.status[nr, nc]) if in_bounds else NODE_OUTSIDE
        if st == NODE_OUTSIDE:
            neighbors_info.append(
                {"dir": dir_name, "ij": (nr, nc), "status": "OUTSIDE (fluks=0)", "u_idx": None, "temp": None}
            )
        elif st == NODE_ANCHOR:
            a_val = float(g_gauss.values[nr, nc])
            anchor_terms.append(((nr, nc), a_val))
            neighbors_info.append(
                {"dir": dir_name, "ij": (nr, nc), "status": "ANCHOR", "u_idx": None, "temp": a_val}
            )
        else:
            nu = coord_to_u[(nr, nc)]
            unknown_terms.append(nu)
            neighbors_info.append(
                {"dir": dir_name, "ij": (nr, nc), "status": "UNKNOWN", "u_idx": nu, "temp": None}
            )

    local_eq = {
        "u_idx": target_u_idx,
        "ij": (tr, tc),
        "diag": float(A[target_u_idx, target_u_idx]),
        "rhs": float(b[target_u_idx]),
        "neighbors": neighbors_info,
        "unknown_terms": unknown_terms,
        "anchor_terms": anchor_terms,
    }

    tol = float(bundle.get("tol", config.GS_TOLERANCE))
    max_iter = int(bundle.get("max_iter", config.GS_MAX_ITER))

    res_gauss = gaussian_elimination(A, b, trace_target=target_u_idx)
    res_lu = lu_doolittle(A, b, trace_target=target_u_idx)
    res_gs = gauss_seidel(A, b, tol=tol, max_iter=max_iter, trace_target=target_u_idx)

    domain_nodes = int(np.sum(g_gauss.status != NODE_OUTSIDE))
    anchor_nodes = int(np.sum(g_gauss.status == NODE_ANCHOR))
    unknown_nodes = int(b.shape[0])

    return {
        "x_utm": float(x_utm),
        "y_utm": float(y_utm),
        "domain": {
            "n_rows": int(g_gauss.n_rows),
            "n_cols": int(g_gauss.n_cols),
            "h": float(g_gauss.h),
            "domain_nodes": domain_nodes,
            "anchor_nodes": anchor_nodes,
            "unknown_nodes": unknown_nodes,
        },
        "interp_detail": interp_detail,
        "target_u_idx": target_u_idx,
        "target_ij": (tr, tc),
        "target_from_cell": target_from_cell,
        "local_eq": local_eq,
        "traces": {
            "gauss": res_gauss.meta["trace"],
            "lu": res_lu.meta["trace"],
            "gauss_seidel": res_gs.meta["trace"],
        },
        "target_values": {
            "gauss": float(res_gauss.x[target_u_idx]),
            "lu": float(res_lu.x[target_u_idx]),
            "gauss_seidel": float(res_gs.x[target_u_idx]),
        },
        "residuals": {
            "gauss": float(res_gauss.residual_inf),
            "lu": float(res_lu.residual_inf),
            "gauss_seidel": float(res_gs.residual_inf),
        },
        "gs_iterations": res_gs.iterations,
        "gs_converged": bool(res_gs.converged),
    }


def _select_gs_checkpoints(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Memilih titik iterasi representatif Gauss-Seidel agar tabel padat dan jelas."""
    if len(history) <= 14:
        return history
    last_iter = history[-1]["iter"]
    chosen: set[int] = {0, 1, 2, 3, 5, max(0, last_iter - 1), last_iter}
    if last_iter >= 10:
        chosen.add(10)
    # Tambahkan hingga ~6 titik tengah merata di antara 10 dan last_iter-1
    if last_iter > 20:
        span_pts = np.linspace(15, last_iter - 2, num=min(6, max(1, (last_iter - 15) // 10)), dtype=int)
        for p in span_pts:
            chosen.add(int(p))
    return [row for row in history if row["iter"] in chosen]


def _format_eq_string(eq: dict[str, Any]) -> str:
    """Menyusun string persamaan aljabar nyata untuk baris u* pada A·T = b."""
    lhs_parts = [f"{eq['diag']:.0f}*T[{eq['u_idx']}]"]
    for nu in sorted(eq["unknown_terms"]):
        lhs_parts.append(f"- T[{nu}]")
    if eq["anchor_terms"]:
        rhs_str = " + ".join(f"{val:.2f}" for _, val in eq["anchor_terms"])
        rhs_full = f"{rhs_str} (= {eq['rhs']:.4f})" if len(eq["anchor_terms"]) > 1 else f"{eq['rhs']:.4f}"
    else:
        rhs_full = f"{eq['rhs']:.4f}"
    return f"{' '.join(lhs_parts)} = {rhs_full}"


def format_step_by_step_sections(
    calc_trace: dict[str, Any],
    solver_metrics: dict[str, Any] | None,
    width: int = 92,
) -> list[str]:
    """Memformat tahapan perhitungan numerik lengkap sebelum hasil akhir ditampilkan."""
    sep_dash = "-" * width
    dom = calc_trace["domain"]
    interp = calc_trace["interp_detail"]
    eq = calc_trace["local_eq"]
    u_star = calc_trace["target_u_idx"]
    tr, tc = calc_trace["target_ij"]
    traces = calc_trace["traces"]
    metrics = solver_metrics or {}

    lines: list[str] = [
        sep_dash,
        "[TAHAP 1] DISKRITISASI GRID & PEMBENTUKAN MODEL SPL LAPLACE 2D (A*T = b)",
        sep_dash,
        f"  1. Domain Grid Regional : {dom['n_rows']} x {dom['n_cols']} simpul (h = {dom['h']:.0f} m) -> |V| = {dom['domain_nodes']} simpul",
        f"  2. Klasifikasi Simpul   : {dom['anchor_nodes']} anchor BMKG (Dirichlet)  |  {dom['unknown_nodes']} unknown (variabel T)",
        f"  3. Matriks Sistem (SPL) : Matriks A ({dom['unknown_nodes']} x {dom['unknown_nodes']}), vektor b ({dom['unknown_nodes']}), batas luar fluks nol",
    ]

    if interp["mode"] == "bilinear":
        ci, cj = interp["cell"]
        lines.append(
            f"  4. Posisi pada Grid     : Sel ({ci}, {cj}) dengan koordinat lokal u = {interp['u']:.4f}, v = {interp['v']:.4f}"
        )
        lines.append("     Sudut Sel Pengapit   :")
        for c in interp["corners"]:
            r_c, col_c = c["ij"]
            tag = f"UNKNOWN #{c['u_idx']}" if c["u_idx"] is not None else "ANCHOR (BMKG)"
            mark = " <-- target u*" if c["u_idx"] == u_star else ""
            lines.append(
                f"       - {c['label']} ({r_c:>2},{col_c:>2}) [{tag:<13}] | bobot w = {c['weight']:.4f}{mark}"
            )
    else:
        ni, nj = interp["nearest_ij"]
        tag = f"UNKNOWN #{interp['u_idx']}" if interp["u_idx"] is not None else "ANCHOR (BMKG)"
        lines.append(
            f"  4. Posisi pada Grid     : Fallback simpul terdekat ({ni}, {nj}) [{tag}], jarak = {interp['distance_m']:.1f} m"
        )

    src_note = (
        "di sel lokasi"
        if calc_trace["target_from_cell"]
        else "terdekat (karena seluruh 4 sudut sel berstatus ANCHOR)"
    )
    lines.append(f"  5. Persamaan Beda Hingga Simpul Target u* = #{u_star} di grid ({tr}, {tc}) [{src_note}]:")
    lines.append("     Rumus Umum  : d_u * T[u*] - Sum(T_tetangga_unknown) = Sum(T_tetangga_anchor)")
    nbr_texts = []
    for nb in eq["neighbors"]:
        if nb["u_idx"] is not None:
            nbr_texts.append(f"{nb['dir']}={nb['ij']}:UNK#{nb['u_idx']}")
        elif nb["temp"] is not None:
            nbr_texts.append(f"{nb['dir']}={nb['ij']}:ANC({nb['temp']:.2f}C)")
        else:
            nbr_texts.append(f"{nb['dir']}={nb['ij']}:LUAR")
    lines.append(f"     Tetangga    : {' | '.join(nbr_texts)}")
    lines.append(f"     Persamaan   : {_format_eq_string(eq)}")

    # --- TAHAP 2A: GAUSS ---
    tg = traces["gauss"]
    g_init = tg["init"]
    g_time_ms = float(metrics["gauss"]["time_s"]) * 1000.0 if "gauss" in metrics else None
    lines.extend(
        [
            "",
            sep_dash,
            "[TAHAP 2A] PROSES PENYELESAIAN — METODE 1: ELIMINASI GAUSS (PARTIAL PIVOTING)",
            sep_dash,
            "  Langkah 1 — Inisialisasi Matriks Diperbesar [A | b]",
            f"    - Ukuran [A|b]: {g_init['n']} x {g_init['n'] + 1}  |  ||b||_inf = {g_init['b_norm_inf']:.4f} °C",
            f"    - Baris awal target u*=#{u_star}: A[{u_star},{u_star}] = {g_init['target_diag']:.4f}, b[{u_star}] = {g_init['target_rhs']:.4f} ({g_init['target_nnz']} suku)",
            f"  Langkah 2 — Eliminasi Maju + Partial Pivoting (k = 0 s.d. {max(0, g_init['n'] - 2)})",
        ]
    )
    for fs in tg["forward_steps"]:
        swap_note = f"swap baris {fs['k']}<->{fs['p_row']}" if fs["swapped"] else "tanpa swap"
        tag_k = " (kolom u*)" if fs["k"] == u_star else (" (akhir)" if fs["k"] == g_init["n"] - 2 else "")
        lines.append(
            f"    - k = {fs['k']:<4}{tag_k:<11}: pivot = {fs['pivot_val']:>10.6f} ({swap_note}), "
            f"b'[{fs['k']}] = {fs['rhs_k']:>10.4f}, eliminasi {fs['eliminated_count']} baris"
        )
        se = fs.get("sample_elim")
        if se is not None:
            lines.append(
                f"      contoh baris {se['row']}: m = {se['a_rk_before']:.6f} / {fs['pivot_val']:.6f} = {se['factor']:.6f}; "
                f"b'[{se['row']}]: {se['rhs_before']:.4f} -> {se['rhs_after']:.4f}"
            )
    g_up = tg["upper"]
    lines.extend(
        [
            f"    - Ringkasan eliminasi: total {tg['pivot_swaps']} pertukaran baris, {tg['total_eliminations']} reduksi baris",
            "  Langkah 3 — Matriks Segitiga Atas [U | b']",
            f"    - Pivot akhir U[{g_init['n'] - 1},{g_init['n'] - 1}] = {g_up['last_pivot']:.6f}, b'[{g_init['n'] - 1}] = {g_up['last_rhs']:.4f}",
            f"    - Baris target u*=#{u_star} di U: U[{u_star},{u_star}] = {g_up['target_upper_diag']:.6f}, "
            f"b'[{u_star}] = {g_up['target_upper_rhs']:.4f} ({g_up['target_upper_nnz']} suku kanan tak-nol)",
            f"  Langkah 4 — Substitusi Mundur (i = {g_init['n'] - 1} turun ke 0)",
        ]
    )
    for bs in tg["backward_steps"]:
        tag_i = " (u*)" if bs["i"] == u_star else ""
        lines.append(
            f"    - i = {bs['i']:<4}{tag_i:<5}: T[{bs['i']}] = ({bs['rhs_i']:.6f} - ({bs['tail_sum']:.6f})) "
            f"/ {bs['diag']:.6f} = {bs['x_i']:.15f} °C"
        )
    lines.append(
        f"  Langkah 5 — Verifikasi Gauss: Residual = {calc_trace['residuals']['gauss']:.3e}"
        + (f"  |  Waktu = {g_time_ms:.2f} ms" if g_time_ms is not None else "")
    )

    # --- TAHAP 2B: LU DOOLITTLE ---
    tl = traces["lu"]
    l_time_ms = float(metrics["lu"]["time_s"]) * 1000.0 if "lu" in metrics else None
    lines.extend(
        [
            "",
            sep_dash,
            "[TAHAP 2B] PROSES PENYELESAIAN — METODE 2: DEKOMPOSISI LU DOOLITTLE (PA = LU)",
            sep_dash,
            f"  Langkah 1 — Inisialisasi Faktorisasi PA = LU pada Sistem {tl['n']} x {tl['n']} (diag(L) = 1)",
            f"  Langkah 2 — Faktorisasi Doolittle (total pertukaran baris = {tl['pivot_swaps']})",
        ]
    )
    for fk in tl["fact_steps"]:
        tag_k = " (u*)" if fk["k"] == u_star else ""
        swap_note = f"swap->{fk['p_row']}" if fk["swapped"] else "tetap"
        sl = fk.get("sample_l")
        sl_txt = f", contoh L[{sl['row']},{fk['k']}] = {sl['l_rk']:.6f}" if sl is not None else ""
        lines.append(
            f"    - k = {fk['k']:<4}{tag_k:<5}: U[{fk['k']},{fk['k']}] = {fk['u_kk']:>10.6f} ({swap_note}), "
            f"hitung {fk['l_mults_count']} pengali L{sl_txt}"
        )
    lines.append(
        f"    - Verifikasi faktorisasi ||PA - LU||_inf = {tl['pa_minus_lu_inf']:.3e}"
    )
    lines.append(f"  Langkah 3 — Substitusi Maju (L*y = P*b, i = 0 s.d. {tl['n'] - 1})")
    for fs in tl["forward_sub_steps"]:
        tag_i = " (u*)" if fs["i"] == u_star else ""
        lines.append(
            f"    - i = {fs['i']:<4}{tag_i:<5}: y[{fs['i']}] = {fs['pb_i']:.6f} - ({fs['head_sum']:.6f}) "
            f"= {fs['y_i']:.9f} ({fs['head_terms_count']} suku L)"
        )
    lines.append(f"  Langkah 4 — Substitusi Mundur (U*T = y, i = {tl['n'] - 1} turun ke 0)")
    for bs in tl["backward_sub_steps"]:
        tag_i = " (u*)" if bs["i"] == u_star else ""
        lines.append(
            f"    - i = {bs['i']:<4}{tag_i:<5}: T[{bs['i']}] = ({bs['y_i']:.6f} - ({bs['tail_sum']:.6f})) "
            f"/ {bs['u_diag']:.6f} = {bs['x_i']:.15f} °C"
        )
    lines.append(
        f"  Langkah 5 — Verifikasi LU Doolittle: Residual = {calc_trace['residuals']['lu']:.3e}"
        + (f"  |  Waktu = {l_time_ms:.2f} ms" if l_time_ms is not None else "")
    )

    # --- TAHAP 2C: GAUSS-SEIDEL ---
    tgs = traces["gauss_seidel"]
    gs_time_ms = float(metrics["gauss_seidel"]["time_s"]) * 1000.0 if "gauss_seidel" in metrics else None
    gs_conv_txt = "KONVERGEN (SUKSES)" if calc_trace["gs_converged"] else "BELUM KONVERGEN"
    dd_txt = "YA" if tgs["is_weakly_dd"] else "TIDAK"
    nbr_gs_terms = " + ".join(f"({val:.1f}*T[{c}])" for c, val in tgs["target_neighbors"])
    lines.extend(
        [
            "",
            sep_dash,
            "[TAHAP 2C] PROSES PENYELESAIAN — METODE 3: ITERASI GAUSS-SEIDEL",
            sep_dash,
            "  Langkah 1 — Pemeriksaan Syarat Konvergensi",
            f"    - Semua diagonal |a_ii| >= 1e-12: YA  |  Weakly Diagonally Dominant: {dd_txt}",
            "  Langkah 2 — Tebakan Awal & Persamaan Iterasi Simpul Target u*",
            f"    - Tebakan awal T[{u_star}]^(0) = {tgs['x0_target']:.1f} °C  |  "
            f"Stop jika Galat Rel < {tgs['tol']:.1e} & Residual < {tgs['residual_tol']:.1e}",
            f"    - Rumus: T[{u_star}]^(k+1) = ({tgs['rhs_target']:.4f} - [{nbr_gs_terms}]) / {tgs['diag_target']:.1f}",
            f"  Langkah 3 — Jejak Perkembangan Iterasi Nyata (Simpul Target u* = #{u_star})",
            "    " + "-" * (width - 4),
            f"    {'Iter':>4} | {'Nilai T[u*] (°C)':>21} | {'Delta T[u*]':>13} | {'Galat Rel Global':>16} | {'Status'}",
            "    " + "-" * (width - 4),
        ]
    )
    for row in _select_gs_checkpoints(tgs["history"]):
        delta_s = "-" if row["iter"] == 0 else f"{row['delta_target']:.3e}"
        rel_s = "inf" if not np.isfinite(row["rel_error"]) else f"{row['rel_error']:.3e}"
        lines.append(
            f"    {row['iter']:>4} | {row['x_target']:>21.15f} | {delta_s:>13} | {rel_s:>16} | {row['status']}"
        )
    lines.extend(
        [
            "    " + "-" * (width - 4),
            f"  Langkah 4 — Verifikasi Gauss-Seidel: {gs_conv_txt} pada iterasi ke-{calc_trace['gs_iterations']}  |  "
            f"Residual = {calc_trace['residuals']['gauss_seidel']:.3e}"
            + (f"  |  Waktu = {gs_time_ms:.2f} ms" if gs_time_ms is not None else ""),
        ]
    )

    # --- TAHAP 3: PASCAPEMROSESAN INTERPOLASI ---
    lines.extend(["", sep_dash])
    if interp["mode"] == "bilinear":
        c0, c1, c2, c3 = interp["corners"]
        lines.extend(
            [
                "[TAHAP 3] PASCAPEMROSESAN — INTERPOLASI BILINEAR KE KOORDINAT LOKASI",
                sep_dash,
                "  Rumus : T(x,y) = w11*T(Q11) + w21*T(Q21) + w12*T(Q12) + w22*T(Q22)",
                f"  Bobot : w11={c0['weight']:.6f}, w21={c1['weight']:.6f}, w12={c2['weight']:.6f}, w22={c3['weight']:.6f}",
                "  Kontribusi Nilai Simpul per Metode:",
            ]
        )
        for m_label, v_key in (("Gauss", "val_gauss"), ("LU Doolittle", "val_lu"), ("Gauss-Seidel", "val_gs")):
            t_out = (
                c0["weight"] * c0[v_key]
                + c1["weight"] * c1[v_key]
                + c2["weight"] * c2[v_key]
                + c3["weight"] * c3[v_key]
            )
            lines.append(
                f"    - {m_label:<12}: Q11={c0[v_key]:.6f}, Q21={c1[v_key]:.6f}, Q12={c2[v_key]:.6f}, Q22={c3[v_key]:.6f} -> {t_out:.15f} °C"
            )
    else:
        ni, nj = interp["nearest_ij"]
        lines.extend(
            [
                "[TAHAP 3] PASCAPEMROSESAN — INTERPOLASI SIMPUL TERDEKAT (NEAREST)",
                sep_dash,
                f"  Karena ada sudut sel di luar batas Kebumen, digunakan simpul valid terdekat ({ni}, {nj}):",
                f"    - Gauss        : {interp['val_gauss']:.15f} °C",
                f"    - LU Doolittle : {interp['val_lu']:.15f} °C",
                f"    - Gauss-Seidel : {interp['val_gs']:.15f} °C",
            ]
        )

    return lines
