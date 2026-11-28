"""Sistem desain antarmuka CLI (panel, tabel Unicode, warna ANSI aman, dan pemformat angka awam)."""

from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path
from typing import Iterable, Sequence

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
DEFAULT_WIDTH = 96

_GLOBAL_NO_COLOR = False


def set_global_no_color(disabled: bool) -> None:
    """Mengatur status penonaktifan warna ANSI secara global dari flag --no-color."""
    global _GLOBAL_NO_COLOR
    _GLOBAL_NO_COLOR = bool(disabled)


def should_use_color(force: bool | None = None) -> bool:
    """Menentukan apakah terminal mendukung warna ANSI secara aman."""
    if force is not None:
        return bool(force) and not _GLOBAL_NO_COLOR
    if _GLOBAL_NO_COLOR or os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    try:
        is_tty = bool(sys.stdout.isatty())
    except Exception:
        return False
    if not is_tty:
        return False

    if os.name == "nt":
        _enable_windows_vt()
    return True


def _enable_windows_vt() -> None:
    """Mengaktifkan dukungan ANSI escape pada konsol Windows secara aman."""
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


def strip_ansi(text: str) -> str:
    """Menghapus kode ANSI dari string untuk kalkulasi lebar tampil."""
    return _ANSI_RE.sub("", text)


def visible_len(text: str) -> int:
    """Menghitung lebar karakter yang terlihat di layar (mengabaikan kode ANSI)."""
    return len(strip_ansi(text))


def pad_visible(text: str, width: int, align: str = "<") -> str:
    """Meratakan string yang mengandung kode ANSI tepat sepanjang `width` kolom."""
    vis = visible_len(text)
    if vis >= width:
        return text
    pad = width - vis
    if align == ">":
        return (" " * pad) + text
    if align == "^":
        left = pad // 2
        right = pad - left
        return (" " * left) + text + (" " * right)
    return text + (" " * pad)


class CliTheme:
    """Pembantu styling dan layout komponen CLI yang konsisten di seluruh KELANA."""

    def __init__(self, use_color: bool | None = None, width: int = DEFAULT_WIDTH) -> None:
        self.use_color = should_use_color(use_color)
        self.width = int(width)

    def style(self, text: str, *codes: str) -> str:
        """Membungkus teks dengan kode ANSI bila warna aktif."""
        if not self.use_color or not codes:
            return text
        return f"\x1b[{';'.join(codes)}m{text}\x1b[0m"

    def bold(self, text: str) -> str:
        return self.style(text, "1")

    def dim(self, text: str) -> str:
        return self.style(text, "2", "37")

    def cyan(self, text: str) -> str:
        return self.style(text, "36")

    def bold_cyan(self, text: str) -> str:
        return self.style(text, "1", "36")

    def green(self, text: str) -> str:
        return self.style(text, "1", "32")

    def yellow(self, text: str) -> str:
        return self.style(text, "1", "33")

    def red(self, text: str) -> str:
        return self.style(text, "1", "31")

    def blue(self, text: str) -> str:
        return self.style(text, "1", "34")

    def white_bold(self, text: str) -> str:
        return self.style(text, "1", "97")

    def badge_ok(self, text: str) -> str:
        return self.green(f"[✓] {text}")

    def badge_warn(self, text: str) -> str:
        return self.yellow(f"[!] {text}")

    def badge_err(self, text: str) -> str:
        return self.red(f"[✗] {text}")

    def badge_info(self, text: str) -> str:
        return self.cyan(f"[i] {text}")

    def banner(
        self,
        title: str,
        subtitle: str | None = None,
        meta_lines: Sequence[str] | None = None,
        width: int | None = None,
    ) -> list[str]:
        """Membuat banner header utama dengan bingkai membulat yang elegan."""
        w = width or self.width
        inner = w - 2
        lines = [self.cyan("╭" + ("─" * inner) + "╮")]
        t_styled = self.bold_cyan(title)
        lines.append(self.cyan("│") + pad_visible(t_styled, inner, "^") + self.cyan("│"))
        if subtitle:
            sub_styled = self.dim(subtitle)
            lines.append(self.cyan("│") + pad_visible(sub_styled, inner, "^") + self.cyan("│"))
        if meta_lines:
            lines.append(self.cyan("├" + ("─" * inner) + "┤"))
            for m in meta_lines:
                content = f"  {m}"
                lines.append(self.cyan("│") + pad_visible(content, inner, "<") + self.cyan("│"))
        lines.append(self.cyan("╰" + ("─" * inner) + "╯"))
        return lines

    def panel(
        self,
        title: str,
        body_lines: Sequence[str],
        badge: str | None = None,
        width: int | None = None,
        accent: str = "cyan",
    ) -> list[str]:
        """Membuat kotak panel bagian (section card) yang bersih dan sejajar."""
        w = width or self.width
        inner = w - 2
        border_fn = self.cyan if accent == "cyan" else (self.green if accent == "green" else self.blue)

        header_left = f" {title} "
        if badge:
            header_right = f" [{badge}] "
            dash_count = max(1, inner - 2 - len(header_left) - len(header_right))
            top = (
                border_fn("╭──")
                + self.white_bold(header_left)
                + border_fn("─" * dash_count)
                + self.yellow(header_right)
                + border_fn("╮")
            )
        else:
            dash_count = max(1, inner - 2 - len(header_left))
            top = border_fn("╭──") + self.white_bold(header_left) + border_fn(("─" * dash_count) + "╮")

        lines = [top]
        for raw in body_lines:
            padded = pad_visible(f" {raw}", inner, "<")
            lines.append(border_fn("│") + padded + border_fn("│"))
        lines.append(border_fn("╰" + ("─" * inner) + "╯"))
        return lines

    def table(
        self,
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        alignments: Sequence[str] | None = None,
        col_widths: Sequence[int] | None = None,
        indent: str = "",
    ) -> list[str]:
        """Membuat tabel rapi bergaris Unicode dengan perhitungan lebar ANSI-aware."""
        ncols = len(headers)
        aligns = list(alignments) if alignments else ["<"] * ncols

        widths = [visible_len(h) for h in headers]
        for row in rows:
            for j, cell in enumerate(row):
                widths[j] = max(widths[j], visible_len(str(cell)))
        if col_widths is not None:
            widths = [max(w, cw) for w, cw in zip(widths, col_widths)]

        def _border(left: str, mid: str, right: str) -> str:
            segs = ["─" * (cw + 2) for cw in widths]
            return indent + self.dim(left + mid.join(segs) + right)

        def _row_line(cells: Sequence[str], is_header: bool = False) -> str:
            parts = []
            for j, cell in enumerate(cells):
                txt = pad_visible(str(cell), widths[j], "^" if is_header else aligns[j])
                if is_header:
                    txt = self.white_bold(txt)
                parts.append(f" {txt} ")
            sep = self.dim("│")
            return indent + sep + sep.join(parts) + sep

        out = [_border("┌", "┬", "┐"), _row_line(headers, is_header=True), _border("├", "┼", "┤")]
        for row in rows:
            out.append(_row_line(row, is_header=False))
        out.append(_border("└", "┴", "┘"))
        return out

    def hr(self, width: int | None = None) -> str:
        """Membuat garis pemisah horizontal halus."""
        return self.dim("─" * (width or self.width))


def format_human_pct(pct: float, max_decimals: int = 16) -> str:
    """Memformat persentase galat dengan notasi desimal biasa tanpa notasi ilmiah (e-).

    Contoh:
    - 0.0 -> "0.0000 %"
    - 1.25 -> "1.2500 %"
    - 9.435e-08 -> "0.000000094 %"
    - 9.211e-14 -> "0.000000000000092 %"
    """
    val = abs(float(pct))
    if not math.isfinite(val):
        return "-"
    if val == 0.0:
        return "0.0000 %"
    if val >= 0.01:
        return f"{val:.4f} %"
    first_sig = -math.floor(math.log10(val))
    decimals = min(max_decimals, max(4, first_sig + 1))
    formatted = f"{val:.{decimals}f}"
    if float(formatted) == 0.0:
        return f"< 0.{'0' * (max_decimals - 1)}1 %"
    return f"{formatted} %"


def format_human_number(val: float, min_decimals: int = 6, max_decimals: int = 12) -> str:
    """Memformat bilangan positif kecil dengan desimal adaptif agar perubahan kecil tetap terlihat."""
    v = abs(float(val))
    if not math.isfinite(v):
        return "-"
    if v == 0.0:
        return f"{0.0:.{min_decimals}f}"
    if v >= 1e-4:
        return f"{v:.{min_decimals}f}"
    first_sig = -math.floor(math.log10(v))
    decimals = min(max_decimals, max(min_decimals, first_sig + 1))
    return f"{v:.{decimals}f}"


def format_human_delta(
    delta: float,
    decimals: int = 15,
    unit: str = "°C",
) -> str:
    """Memformat selisih suhu dalam desimal tetap penuh agar langsung cocok dengan hasil 15 desimal."""
    val = float(delta)
    if not math.isfinite(val):
        return "-"
    sign = "+" if val >= 0 else "-"
    abs_val = abs(val)
    return f"{sign}{abs_val:.{decimals}f} {unit}"


def format_short_path(path: Path | str) -> str:
    """Memendekkan path panjang menjadi bentuk relatif dari proyek bila memungkinkan."""
    p = Path(path)
    try:
        import config

        rel = p.resolve().relative_to(config.BASE_DIR.resolve())
        return str(rel)
    except Exception:
        parts = p.parts
        if len(parts) > 3:
            return os.path.join("...", *parts[-3:])
        return str(p)


def format_multi_column_items(
    items: Sequence[str],
    num_cols: int = 3,
    col_width: int = 28,
    indent: str = "  ",
) -> list[str]:
    """Menata daftar panjang bernomor ke dalam beberapa kolom yang rapi."""
    total = len(items)
    if total == 0:
        return []
    cols = max(1, min(num_cols, total))
    rows = math.ceil(total / cols)
    lines: list[str] = []
    for r in range(rows):
        row_cells: list[str] = []
        for c in range(cols):
            idx = r + c * rows
            if idx < total:
                row_cells.append(pad_visible(items[idx], col_width, "<"))
        lines.append(indent + "  ".join(row_cells).rstrip())
    return lines


def wrap_bullet_lines(text: str, prefix: str, cont_prefix: str, width: int) -> list[str]:
    """Membungkus paragraf panjang dengan indentasi lanjutan yang rapi."""
    avail = max(20, width - len(cont_prefix))
    words = text.split()
    if not words:
        return [prefix.rstrip()]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        if len(cur) + 1 + len(w) <= avail:
            cur += " " + w
        else:
            lines.append((prefix if not lines else cont_prefix) + cur)
            cur = w
    lines.append((prefix if not lines else cont_prefix) + cur)
    return lines


def format_line_list(items: Iterable[str]) -> str:
    """Menggabungkan daftar baris menjadi string siap cetak."""
    return "\n".join(items)
