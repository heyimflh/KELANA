"""Pembangunan dan pemformatan jejak perhitungan langkah demi langkah untuk Location Search."""

from __future__ import annotations

from typing import Any

import numpy as np

import config
from src.cli_theme import (
    CliTheme,
    format_human_number,
    format_human_pct,
    wrap_bullet_lines,
)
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
    width: int = 94,
    theme: CliTheme | None = None,
) -> list[str]:
    """Memformat tahapan perhitungan numerik lengkap ke dalam panel CLI modern dan tabel rapi."""
    th = theme or CliTheme(width=width)
    inner_w = width - 4
    dom = calc_trace["domain"]
    interp = calc_trace["interp_detail"]
    eq = calc_trace["local_eq"]
    u_star = calc_trace["target_u_idx"]
    tr, tc = calc_trace["target_ij"]
    traces = calc_trace["traces"]
    metrics = solver_metrics or {}

    lines: list[str] = []

    # --- TAHAP 1: DISKRITISASI & MODEL ---
    t1_body: list[str] = [
        f"  Domain Grid Regional  : {dom['n_rows']} x {dom['n_cols']} simpul (h = {dom['h']:.0f} m) -> |V| = {dom['domain_nodes']} simpul",
        f"  Klasifikasi Simpul    : {dom['anchor_nodes']} anchor BMKG (Dirichlet)  |  {dom['unknown_nodes']} unknown (variabel T)",
        f"  Sistem Persamaan      : Matriks A ({dom['unknown_nodes']} x {dom['unknown_nodes']}), vektor b ({dom['unknown_nodes']}), batas fluks nol",
    ]
    if interp["mode"] == "bilinear":
        ci, cj = interp["cell"]
        t1_body.append(
            f"  Posisi Titik pada Sel : Sel ({ci}, {cj}) dengan koordinat relatif u = {interp['u']:.4f}, v = {interp['v']:.4f}"
        )
        t1_body.append("")
        t1_body.append(th.bold("  Sudut Sel Pengapit Lokasi:"))
        corner_rows: list[list[str]] = []
        for c in interp["corners"]:
            r_c, col_c = c["ij"]
            is_target = c["u_idx"] == u_star
            status_str = f"UNKNOWN #{c['u_idx']}" if c["u_idx"] is not None else "ANCHOR (BMKG)"
            role_str = th.yellow("★ Target u*") if is_target else ("Data BMKG" if c["u_idx"] is None else "Variabel SPL")
            weight_str = f"{c['weight']:.4f} ({c['weight'] * 100.0:5.1f}%)"
            corner_rows.append([c["label"], f"({r_c:>2}, {col_c:>2})", status_str, weight_str, role_str])
        t1_body.extend(
            th.table(
                ["Sudut", "Grid", "Status Simpul", "Bobot Sel", "Peran"],
                corner_rows,
                alignments=["^", "^", "<", ">", "<"],
                indent="  ",
            )
        )
    else:
        ni, nj = interp["nearest_ij"]
        tag = f"UNKNOWN #{interp['u_idx']}" if interp["u_idx"] is not None else "ANCHOR (BMKG)"
        t1_body.append(
            f"  Posisi Titik pada Grid: Fallback simpul terdekat ({ni}, {nj}) [{tag}], jarak = {interp['distance_m']:.1f} m"
        )

    src_note = (
        "di sel lokasi"
        if calc_trace["target_from_cell"]
        else "terdekat (karena seluruh 4 sudut sel berstatus ANCHOR)"
    )
    t1_body.append("")
    t1_body.append(th.bold(f"  Persamaan Beda Hingga Simpul Target u* = #{u_star} di grid ({tr}, {tc}) [{src_note}]:"))
    t1_body.append("    Rumus Umum  : d_u * T[u*] - Sum(T_tetangga_unknown) = Sum(T_tetangga_anchor)")
    nbr_rows: list[list[str]] = []
    for nb in eq["neighbors"]:
        nr, nc = nb["ij"]
        if nb["u_idx"] is not None:
            ket = f"Koefisien -1 pada T[{nb['u_idx']}]"
            st_lbl = f"UNKNOWN #{nb['u_idx']}"
        elif nb["temp"] is not None:
            ket = f"Pindah ke ruas kanan (+{nb['temp']:.2f} °C)"
            st_lbl = "ANCHOR (BMKG)"
        else:
            ket = "Di luar Kebumen (fluks = 0)"
            st_lbl = "OUTSIDE"
        nbr_rows.append([nb["dir"], f"({nr:>2}, {nc:>2})", st_lbl, ket])
    t1_body.extend(
        th.table(
            ["Arah", "Grid", "Status", "Kontribusi pada Persamaan"],
            nbr_rows,
            alignments=["<", "^", "<", "<"],
            indent="    ",
        )
    )
    t1_body.extend(
        wrap_bullet_lines(
            th.cyan(_format_eq_string(eq)),
            "    Persamaan   : ",
            "                  ",
            inner_w,
        )
    )
    lines.extend(
        th.panel(
            "[TAHAP 1] DISKRITISASI GRID & PEMBENTUKAN MODEL SPL LAPLACE 2D (A·T = b)",
            t1_body,
            width=width,
            accent="cyan",
        )
    )

    # --- TAHAP 2A: ELIMINASI GAUSS ---
    tg = traces["gauss"]
    g_init = tg["init"]
    g_time_ms = float(metrics["gauss"]["time_s"]) * 1000.0 if "gauss" in metrics else None
    g_up = tg["upper"]
    t2a_body: list[str] = [
        th.bold("  1. Inisialisasi Matriks Diperbesar [A | b]"),
        f"     Ukuran [A|b]        : {g_init['n']} x {g_init['n'] + 1}  |  Maks ruas kanan ||b||_inf = {g_init['b_norm_inf']:.4f} °C",
        f"     Baris awal target   : A[{u_star},{u_star}] = {g_init['target_diag']:.4f}, b[{u_star}] = {g_init['target_rhs']:.4f} ({g_init['target_nnz']} suku)",
        "",
        th.bold(f"  2. Eliminasi Maju dengan Partial Pivoting (k = 0 s.d. {max(0, g_init['n'] - 2)})"),
    ]
    fwd_rows: list[list[str]] = []
    for fs in tg["forward_steps"]:
        tag_k = " (u*)" if fs["k"] == u_star else (" (akhir)" if fs["k"] == g_init["n"] - 2 else "")
        swap_str = f"b.{fs['p_row']}" if fs["swapped"] else "Tetap"
        se = fs.get("sample_elim")
        sample_str = f"b.{se['row']}: m={se['factor']:+.4f}" if se is not None else "-"
        fwd_rows.append(
            [
                f"k={fs['k']}{tag_k}",
                f"{fs['pivot_val']:.6f}",
                swap_str,
                f"{fs['rhs_k']:.4f}",
                f"{fs['eliminated_count']} brs",
                sample_str,
            ]
        )
    t2a_body.extend(
        th.table(
            ["Langkah", "Pivot", "Swap", "b'[k]", "Reduksi", "Contoh Pengali"],
            fwd_rows,
            alignments=["<", ">", "^", ">", ">", "<"],
            indent="     ",
        )
    )
    t2a_body.extend(
        [
            f"     Total Operasi       : {tg['pivot_swaps']} pertukaran baris, {tg['total_eliminations']} reduksi baris",
            "",
            th.bold("  3. Matriks Segitiga Atas [U | b'] & Substitusi Mundur"),
            f"     Pivot Akhir U[n-1]  : {g_up['last_pivot']:.6f}  |  Target U[{u_star},{u_star}] = {g_up['target_upper_diag']:.6f} ({g_up['target_upper_nnz']} suku kanan)",
        ]
    )
    bwd_rows: list[list[str]] = []
    for bs in tg["backward_steps"]:
        tag_i = " (u*)" if bs["i"] == u_star else ""
        bwd_rows.append(
            [
                f"T[{bs['i']}]{tag_i}",
                f"{bs['rhs_i']:.4f}",
                f"{bs['tail_sum']:.4f}",
                f"{bs['diag']:.6f}",
                f"{bs['x_i']:.15f}",
            ]
        )
    t2a_body.extend(
        th.table(
            ["Variabel", "b'[i]", "Sum(U·T)", "Pivot U[i,i]", "Hasil Suhu (°C)"],
            bwd_rows,
            alignments=["<", ">", ">", ">", ">"],
            indent="     ",
        )
    )
    t2a_body.append(
        "  4. Verifikasi Gauss    : "
        + th.badge_ok(f"Residual = {calc_trace['residuals']['gauss']:.3e}")
        + (f"  |  Waktu Komputasi = {g_time_ms:.2f} ms" if g_time_ms is not None else "")
    )
    lines.append("")
    lines.extend(
        th.panel(
            "[TAHAP 2A] METODE 1 — ELIMINASI GAUSS (PARTIAL PIVOTING)",
            t2a_body,
            badge="Metode Utama",
            width=width,
            accent="blue",
        )
    )

    # --- TAHAP 2B: DEKOMPOSISI LU DOOLITTLE ---
    tl = traces["lu"]
    l_time_ms = float(metrics["lu"]["time_s"]) * 1000.0 if "lu" in metrics else None
    t2b_body: list[str] = [
        th.bold(f"  1. Inisialisasi & Faktorisasi PA = LU pada Sistem {tl['n']} x {tl['n']} (diag(L) = 1)"),
        f"     Total Pertukaran    : {tl['pivot_swaps']} baris  |  Galat Faktorisasi ||PA - LU||_inf = {tl['pa_minus_lu_inf']:.3e}",
    ]
    fact_rows: list[list[str]] = []
    for fk in tl["fact_steps"]:
        tag_k = " (u*)" if fk["k"] == u_star else ""
        swap_str = f"b.{fk['p_row']}" if fk["swapped"] else "Tetap"
        sl = fk.get("sample_l")
        sl_txt = f"L[{sl['row']},{fk['k']}]={sl['l_rk']:+.4f}" if sl is not None else "-"
        fact_rows.append(
            [
                f"k={fk['k']}{tag_k}",
                f"{fk['u_kk']:.6f}",
                swap_str,
                f"{fk['l_mults_count']} suku",
                sl_txt,
            ]
        )
    t2b_body.extend(
        th.table(
            ["Langkah", "Pivot U[k,k]", "Perm", "Pengali L", "Contoh Faktor L"],
            fact_rows,
            alignments=["<", ">", "^", ">", "<"],
            indent="     ",
        )
    )
    t2b_body.extend(["", th.bold(f"  2. Substitusi Maju (L·y = P·b, i = 0 s.d. {tl['n'] - 1})")])
    fwd_lu_rows: list[list[str]] = []
    for fs in tl["forward_sub_steps"]:
        tag_i = " (u*)" if fs["i"] == u_star else ""
        fwd_lu_rows.append(
            [
                f"y[{fs['i']}]{tag_i}",
                f"{fs['pb_i']:.4f}",
                f"{fs['head_sum']:.4f}",
                f"{fs['head_terms_count']} suku",
                f"{fs['y_i']:.9f}",
            ]
        )
    t2b_body.extend(
        th.table(
            ["Variabel", "(Pb)[i]", "Sum(L·y)", "Suku L", "Hasil y[i]"],
            fwd_lu_rows,
            alignments=["<", ">", ">", ">", ">"],
            indent="     ",
        )
    )
    t2b_body.extend(["", th.bold(f"  3. Substitusi Mundur (U·T = y, i = {tl['n'] - 1} turun ke 0)")])
    bwd_lu_rows: list[list[str]] = []
    for bs in tl["backward_sub_steps"]:
        tag_i = " (u*)" if bs["i"] == u_star else ""
        bwd_lu_rows.append(
            [
                f"T[{bs['i']}]{tag_i}",
                f"{bs['y_i']:.4f}",
                f"{bs['tail_sum']:.4f}",
                f"{bs['u_diag']:.6f}",
                f"{bs['x_i']:.15f}",
            ]
        )
    t2b_body.extend(
        th.table(
            ["Variabel", "y[i]", "Sum(U·T)", "Pivot U[i,i]", "Hasil Suhu (°C)"],
            bwd_lu_rows,
            alignments=["<", ">", ">", ">", ">"],
            indent="     ",
        )
    )
    t2b_body.append(
        "  4. Verifikasi LU       : "
        + th.badge_ok(f"Residual = {calc_trace['residuals']['lu']:.3e}")
        + (f"  |  Waktu Komputasi = {l_time_ms:.2f} ms" if l_time_ms is not None else "")
    )
    lines.append("")
    lines.extend(
        th.panel(
            "[TAHAP 2B] METODE 2 — DEKOMPOSISI LU DOOLITTLE (PA = LU)",
            t2b_body,
            width=width,
            accent="blue",
        )
    )

    # --- TAHAP 2C: GAUSS-SEIDEL ---
    tgs = traces["gauss_seidel"]
    gs_time_ms = float(metrics["gauss_seidel"]["time_s"]) * 1000.0 if "gauss_seidel" in metrics else None
    gs_conv_txt = "KONVERGEN (SUKSES)" if calc_trace["gs_converged"] else "BELUM KONVERGEN"
    dd_txt = "YA" if tgs["is_weakly_dd"] else "TIDAK"
    nbr_gs_terms = " + ".join(f"({val:.0f}*T[{c}])" for c, val in tgs["target_neighbors"])
    t2c_body: list[str] = [
        th.bold("  1. Pemeriksaan Syarat Konvergensi & Rumus Iterasi"),
        f"     Diagonal != 0 : YA  |  Dominan Diagonal Lemah : {dd_txt}  |  Tebakan T[{u_star}]^(0) = {tgs['x0_target']:.1f} °C",
        f"     Kriteria Henti: Galat Rel < {format_human_pct(tgs['tol'] * 100.0, max_decimals=6)} DAN Residual < {tgs['residual_tol']:.1e}",
    ]
    t2c_body.extend(
        wrap_bullet_lines(
            f"T[{u_star}]^(k+1) = ({tgs['rhs_target']:.4f} - [{nbr_gs_terms}]) / {tgs['diag_target']:.1f}",
            "     Rumus Iterasi : ",
            "                     ",
            inner_w,
        )
    )
    t2c_body.extend(["", th.bold(f"  2. Jejak Perkembangan Iterasi Nyata (Simpul Target u* = #{u_star})")])

    gs_rows: list[list[str]] = []
    for row in _select_gs_checkpoints(tgs["history"]):
        delta_s = "-" if row["iter"] == 0 else format_human_number(row["delta_target"], min_decimals=6, max_decimals=12)
        if not np.isfinite(row["rel_error"]):
            rel_s = "-"
        else:
            rel_s = format_human_pct(row["rel_error"] * 100.0, max_decimals=10)
        st_raw = row["status"]
        st_disp = th.green("KONVERGEN") if st_raw == "KONVERGEN" else st_raw
        gs_rows.append([str(row["iter"]), f"{row['x_target']:.15f}", delta_s, rel_s, st_disp])
    t2c_body.extend(
        th.table(
            ["Iter", "Nilai T[u*] (°C)", "Delta T", "Galat Rel (%)", "Status"],
            gs_rows,
            alignments=[">", ">", ">", ">", "<"],
            indent="     ",
        )
    )
    badge_gs = (
        th.badge_ok(f"{gs_conv_txt} ({calc_trace['gs_iterations']} iter)")
        if calc_trace["gs_converged"]
        else th.badge_err(f"{gs_conv_txt} ({calc_trace['gs_iterations']} iter)")
    )
    t2c_body.append(
        "  3. Verifikasi        : "
        + badge_gs
        + f" | R = {calc_trace['residuals']['gauss_seidel']:.3e}"
        + (f" | {gs_time_ms:.2f} ms" if gs_time_ms is not None else "")
    )
    lines.append("")
    lines.extend(
        th.panel(
            "[TAHAP 2C] METODE 3 — ITERASI GAUSS-SEIDEL",
            t2c_body,
            width=width,
            accent="blue",
        )
    )

    # --- TAHAP 3: PASCAPEMROSESAN INTERPOLASI ---
    lines.append("")
    if interp["mode"] == "bilinear":
        c0, c1, c2, c3 = interp["corners"]
        t3_body: list[str] = [
            "  Rumus : T(x, y) = w11·T(Q11) + w21·T(Q21) + w12·T(Q12) + w22·T(Q22)",
            f"  Bobot : w11 = {c0['weight']:.6f} | w21 = {c1['weight']:.6f} | w12 = {c2['weight']:.6f} | w22 = {c3['weight']:.6f}",
            "",
        ]
        interp_rows: list[list[str]] = []
        for m_label, v_key in (("Gauss", "val_gauss"), ("LU Doolittle", "val_lu"), ("Gauss-Seidel", "val_gs")):
            t_out = (
                c0["weight"] * c0[v_key]
                + c1["weight"] * c1[v_key]
                + c2["weight"] * c2[v_key]
                + c3["weight"] * c3[v_key]
            )
            interp_rows.append(
                [
                    m_label,
                    f"{c0[v_key]:.5f}",
                    f"{c1[v_key]:.5f}",
                    f"{c2[v_key]:.5f}",
                    f"{c3[v_key]:.5f}",
                    f"{t_out:.15f}",
                ]
            )
        t3_body.extend(
            th.table(
                ["Metode", "Q11 (°C)", "Q21 (°C)", "Q12 (°C)", "Q22 (°C)", "Hasil Akhir (°C)"],
                interp_rows,
                alignments=["<", ">", ">", ">", ">", ">"],
                indent="  ",
            )
        )
        lines.extend(
            th.panel(
                "[TAHAP 3] PASCAPEMROSESAN — INTERPOLASI BILINEAR KE KOORDINAT LOKASI",
                t3_body,
                width=width,
                accent="cyan",
            )
        )
    else:
        ni, nj = interp["nearest_ij"]
        t3_body = [
            f"  Karena ada sudut sel di luar batas Kebumen, digunakan simpul valid terdekat ({ni}, {nj}):",
            f"    - Gauss        : {interp['val_gauss']:.15f} °C",
            f"    - LU Doolittle : {interp['val_lu']:.15f} °C",
            f"    - Gauss-Seidel : {interp['val_gs']:.15f} °C",
        ]
        lines.extend(
            th.panel(
                "[TAHAP 3] PASCAPEMROSESAN — INTERPOLASI SIMPUL TERDEKAT (NEAREST)",
                t3_body,
                width=width,
                accent="cyan",
            )
        )

    return lines
