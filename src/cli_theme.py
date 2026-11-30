"""Sistem desain antarmuka CLI (panel, tabel Unicode, warna ANSI aman, dan pemformat angka awam)."""

from __future__ import annotations

import math
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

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


def _supports_unicode_output(stream: Any = None) -> bool:
    """Memeriksa apakah encoding stream mendukung karakter Unicode box/braille."""
    target = stream or sys.stdout
    enc = getattr(target, "encoding", None) or ""
    return "utf" in enc.lower()


def truncate_visible(text: str, max_width: int) -> str:
    """Memotong string (beserta kode ANSI) hingga paling banyak `max_width` kolom tampak."""
    if max_width <= 0:
        return ""
    if visible_len(text) <= max_width:
        return text

    limit = max(1, max_width - 3) if max_width >= 4 else max_width
    out: list[str] = []
    vis = 0
    pos = 0
    has_ansi = False

    for match in _ANSI_RE.finditer(text):
        start, end = match.span()
        plain = text[pos:start]
        for ch in plain:
            if vis >= limit:
                break
            out.append(ch)
            vis += 1
        if vis >= limit:
            break
        out.append(match.group(0))
        has_ansi = True
        pos = end

    if vis < limit and pos < len(text):
        for ch in text[pos:]:
            if vis >= limit:
                break
            out.append(ch)
            vis += 1

    suffix = "..." if max_width >= 4 else ""
    reset = "\x1b[0m" if has_ansi else ""
    return "".join(out) + suffix + reset


def format_duration_clock(seconds: float) -> str:
    """Memformat durasi detik menjadi MM:SS atau HH:MM:SS yang mudah dibaca."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def render_shimmer_bar(
    fraction: float,
    width: int,
    tick: int,
    theme: CliTheme,
    unicode_ok: bool = True,
) -> str:
    """Merender progress bar halus dengan efek shimmer bergerak saat proses berjalan."""
    w = max(8, int(width))
    frac = max(0.0, min(1.0, float(fraction)))
    exact = frac * w
    full = int(exact)
    rem = exact - full

    if unicode_ok:
        partials = ["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"]
        full_ch = "█"
        empty_ch = "░"
        pulse_ch = "▒"
        part_idx = min(len(partials) - 1, int(rem * len(partials)))
    else:
        partials = ["", ">"]
        full_ch = "#"
        empty_ch = "-"
        pulse_ch = "="
        part_idx = 1 if (rem >= 0.5 and full < w) else 0

    head = partials[part_idx] if (full < w and part_idx > 0) else ""
    empty_count = max(0, w - full - (1 if head else 0))

    if 0.0 < frac < 1.0 and empty_count > 0:
        pulse_pos = tick % max(1, empty_count)
        empty_chars = [pulse_ch if idx == pulse_pos else empty_ch for idx in range(empty_count)]
        empty_str = "".join(empty_chars)
    else:
        empty_str = empty_ch * empty_count

    filled_str = (full_ch * full) + head
    if not theme.use_color:
        return f"[{filled_str}{empty_str}]"

    filled_styled = theme.green(filled_str) if frac >= 1.0 else theme.bold_cyan(filled_str)
    empty_styled = theme.dim(empty_str)
    return theme.dim("[") + filled_styled + empty_styled + theme.dim("]")


class LiveFetchProgress:
    """Tampilan animasi progress live untuk akuisisi data BMKG API di terminal."""

    _SPINNERS_UNI = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
    _SPINNERS_ASC = ("|", "/", "-", "\\")
    _WAVES_UNI = ("▁▂▃▄", "▂▃▄▅", "▃▄▅▆", "▄▅▆▇", "▅▆▇▆", "▆▇▆▅", "▇▆▅▄", "▆▅▄▃", "▅▄▃▂", "▄▃▂▁")
    _WAVES_ASC = (".   ", "..  ", "... ", "....", " ...", "  ..", "   .", "    ")

    def __init__(
        self,
        theme: CliTheme,
        print_fn: Callable[[str], None] = print,
        stream: Any = None,
        refresh_interval_s: float = 0.1,
    ) -> None:
        self.theme = theme
        self.print_fn = print_fn
        self.stream = stream or sys.stdout
        self.refresh_interval_s = max(0.05, float(refresh_interval_s))
        self.interactive_tty = (
            print_fn is print
            and hasattr(self.stream, "isatty")
            and bool(self.stream.isatty())
        )
        self.unicode_ok = _supports_unicode_output(self.stream)
        if self.interactive_tty and os.name == "nt":
            _enable_windows_vt()

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._rendered_lines = 0
        self._tick = 0
        self._start_ts = time.monotonic()
        self._last_fallback_pct = -10

        self._state: dict[str, Any] = {
            "phase": "init",
            "total": 0,
            "completed": 0,
            "ok": 0,
            "unavailable": 0,
            "failed": 0,
            "delay_s": 1.1,
            "adm4": "-",
            "desa": "Menyiapkan daftar wilayah...",
            "kecamatan": "-",
            "status_text": "Menginisialisasi sesi koneksi BMKG API...",
            "note_text": "Menghormati jeda rate limit aman antar-permintaan.",
            "note_level": "info",
            "retry_info": None,
        }

    def __enter__(self) -> LiveFetchProgress:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        cancelled = exc_type is KeyboardInterrupt
        failed = exc_type is not None and not cancelled
        self.stop(cancelled=cancelled, failed=failed)

    def start(self) -> None:
        """Memulai thread animasi apabila berjalan pada terminal TTY interaktif."""
        self._start_ts = time.monotonic()
        if not self.interactive_tty:
            return
        try:
            self.stream.write("\x1b[?25l")
            self.stream.flush()
        except Exception:
            pass
        self._stop_event.clear()
        self._render_tty_frame()
        self._thread = threading.Thread(
            target=self._animation_loop,
            name="kelana-fetch-ui",
            daemon=True,
        )
        self._thread.start()

    def stop(self, cancelled: bool = False, failed: bool = False) -> None:
        """Menghentikan animasi dengan rapi dan memulihkan kursor terminal."""
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=0.6)
            self._thread = None

        with self._lock:
            if cancelled:
                self._state["phase"] = "cancelled"
                self._state["status_text"] = "Pengambilan data dibatalkan oleh pengguna."
                self._state["note_text"] = "Membersihkan sesi koneksi BMKG..."
                self._state["note_level"] = "warn"
            elif failed:
                self._state["phase"] = "error"
                self._state["status_text"] = "Pengambilan data terhenti karena kendala koneksi."
                self._state["note_level"] = "err"

        if self.interactive_tty:
            self._render_tty_frame()
            try:
                self.stream.write("\x1b[?25h")
                self.stream.flush()
            except Exception:
                pass

    def _animation_loop(self) -> None:
        while not self._stop_event.wait(self.refresh_interval_s):
            with self._lock:
                self._tick += 1
            self._render_tty_frame()

    def handle_event(self, event: dict[str, Any]) -> None:
        """Menerima pembaruan status sekuensial dari `fetch_bmkg_snapshot`."""
        phase = str(event.get("phase", ""))
        fallback_msg: str | None = None

        with self._lock:
            st = self._state
            if phase == "start":
                total = int(event.get("total", 0))
                delay_s = float(event.get("delay_s", 1.1))
                st["phase"] = "running"
                st["total"] = total
                st["delay_s"] = delay_s
                st["status_text"] = f"Mengunduh prakiraan {total} desa/kelurahan dari BMKG API"
                st["note_text"] = f"Jeda aman {delay_s:.1f} dtk/permintaan • Tekan Ctrl+C untuk batal"
                st["note_level"] = "info"
                if not self.interactive_tty:
                    fallback_msg = self.theme.badge_info(
                        f"Memulai unduhan live BMKG API ({total} titik ADM4, jeda aman {delay_s:.1f} dtk)..."
                    )

            elif phase == "fetching":
                st["phase"] = "running"
                st["adm4"] = str(event.get("adm4", "-"))
                st["desa"] = str(event.get("desa", "-"))
                st["kecamatan"] = str(event.get("kecamatan", "-"))
                st["retry_info"] = None
                st["status_text"] = "Menghubungi endpoint prakiraan cuaca BMKG..."

            elif phase == "waiting_retry":
                attempt = int(event.get("attempt", 1))
                max_retries = int(event.get("max_retries", 3))
                wait_s = float(event.get("wait_s", 1.0))
                st["retry_info"] = f"Retry {attempt}/{max_retries}"
                st["status_text"] = f"Koneksi/server sibuk — mencoba ulang ({attempt}/{max_retries}) dalam {wait_s:.1f} dtk..."
                st["note_text"] = f"Retry {st['adm4']} ({st['desa']}): {event.get('reason', 'gangguan sementara')}"
                st["note_level"] = "warn"

            elif phase == "item_done":
                status = str(event.get("status", "ok"))
                st["completed"] = int(event.get("index", st["completed"] + 1))
                st["retry_info"] = None
                if status == "ok":
                    st["ok"] += 1
                    st["status_text"] = "Menunggu jeda rate limit aman menuju titik berikutnya..."
                elif status == "unavailable":
                    st["unavailable"] += 1
                    adm4 = str(event.get("adm4", st["adm4"]))
                    desa = str(event.get("desa", st["desa"]))
                    st["note_text"] = f"{adm4} ({desa}) dilewati — tidak tersedia di API BMKG (404)"
                    st["note_level"] = "warn"
                    st["status_text"] = "Melanjutkan ke titik wilayah berikutnya..."
                    if not self.interactive_tty:
                        fallback_msg = self.theme.badge_warn(
                            f"[{st['completed']}/{st['total']}] {adm4} ({desa}) tidak tersedia di BMKG (404), dilewati."
                        )
                else:
                    st["failed"] += 1
                    adm4 = str(event.get("adm4", st["adm4"]))
                    desa = str(event.get("desa", st["desa"]))
                    st["note_text"] = f"Gagal mengambil {adm4} ({desa}): {event.get('detail', 'error')}"
                    st["note_level"] = "err"
                    if not self.interactive_tty:
                        fallback_msg = self.theme.badge_err(
                            f"[{st['completed']}/{st['total']}] Gagal {adm4} ({desa}): {event.get('detail', 'error')}"
                        )

                if not self.interactive_tty and st["total"] > 0:
                    pct = int((st["completed"] / st["total"]) * 100)
                    if pct >= self._last_fallback_pct + 20 or st["completed"] == st["total"]:
                        self._last_fallback_pct = pct
                        elapsed_s = time.monotonic() - self._start_ts
                        eta_s = self._estimate_eta_locked(elapsed_s)
                        eta_txt = format_duration_clock(eta_s) if eta_s is not None else "--:--"
                        milestone = self.theme.dim(
                            f"  Progres BMKG: {pct:>3}% ({st['completed']}/{st['total']}) • "
                            f"Sukses {st['ok']} • Lewati {st['unavailable']} • ETA ~{eta_txt}"
                        )
                        fallback_msg = f"{fallback_msg}\n{milestone}" if fallback_msg else milestone

            elif phase == "complete":
                st["phase"] = "complete"
                st["completed"] = st["total"]
                st["retry_info"] = None
                st["status_text"] = "Akuisisi data BMKG selesai dan tersimpan!"
                pruned = int(event.get("pruned_count", 0))
                if pruned > 0:
                    st["note_text"] = f"Snapshot tersimpan • {pruned} berkas JSON lama dibersihkan otomatis"
                    st["note_level"] = "ok"
                else:
                    st["note_text"] = "Manifest & berkas cuaca BMKG siap diproses."
                    st["note_level"] = "ok"

        if fallback_msg:
            self.print_fn(fallback_msg)
        elif self.interactive_tty and phase in ("start", "complete"):
            self._render_tty_frame()

    def _estimate_eta_locked(self, elapsed_s: float) -> float | None:
        st = self._state
        total = st["total"]
        done = st["completed"]
        if total <= 0:
            return None
        remaining = max(0, total - done)
        if remaining == 0:
            return 0.0
        delay_floor = max(1.1, float(st.get("delay_s", 1.1))) + 0.15
        if done < 3 or elapsed_s <= 0.5:
            return remaining * delay_floor
        observed_per_item = elapsed_s / done
        # Gabungkan laju aktual dan batas dasar rate limit agar ETA awal stabil
        weight = min(1.0, done / 15.0)
        est_per_item = (weight * observed_per_item) + ((1.0 - weight) * delay_floor)
        return remaining * est_per_item

    def _build_panel_lines(self) -> list[str]:
        cols = shutil.get_terminal_size(fallback=(self.theme.width, 24)).columns
        panel_w = min(self.theme.width, max(62, cols - 2))
        inner = panel_w - 2

        with self._lock:
            st = dict(self._state)
            tick = self._tick

        elapsed_s = max(0.0, time.monotonic() - self._start_ts)
        total = max(0, int(st["total"]))
        done = max(0, min(total, int(st["completed"]))) if total > 0 else 0
        frac = (done / total) if total > 0 else 0.0
        pct = frac * 100.0
        eta_s = self._estimate_eta_locked(elapsed_s)
        rate = (done / elapsed_s) if elapsed_s > 0.5 and done > 0 else 0.0

        spinners = self._SPINNERS_UNI if self.unicode_ok else self._SPINNERS_ASC
        waves = self._WAVES_UNI if self.unicode_ok else self._WAVES_ASC
        spin = spinners[tick % len(spinners)]
        wave = waves[tick % len(waves)]

        phase = st["phase"]
        if phase == "complete":
            badge_txt = "✓ SELESAI" if self.unicode_ok else "OK SELESAI"
            accent = "green"
            badge_styled = self.theme.green(f" [{badge_txt}] ")
            wave_show = self.theme.green("✓" if self.unicode_ok else "OK")
        elif phase == "cancelled":
            badge_txt = "! DIBATALKAN"
            accent = "cyan"
            badge_styled = self.theme.yellow(f" [{badge_txt}] ")
            wave_show = self.theme.yellow("!")
        elif phase == "error":
            badge_txt = "✗ TERHENTI"
            accent = "cyan"
            badge_styled = self.theme.red(f" [{badge_txt}] ")
            wave_show = self.theme.red("✗" if self.unicode_ok else "X")
        elif st.get("retry_info"):
            badge_txt = f"{spin} {st['retry_info']}"
            accent = "blue"
            badge_styled = self.theme.yellow(f" [{badge_txt}] ")
            wave_show = self.theme.yellow(wave)
        else:
            badge_txt = f"{spin} LIVE API"
            accent = "cyan"
            badge_styled = self.theme.bold_cyan(f" [{badge_txt}] ")
            wave_show = self.theme.cyan(wave)

        border_fn = self.theme.green if accent == "green" else (self.theme.blue if accent == "blue" else self.theme.cyan)
        title_str = " AKUISISI DATA LIVE BMKG "
        dash_count = max(1, inner - 2 - len(title_str) - len(f" [{badge_txt}] "))
        top = (
            border_fn("╭──" if self.unicode_ok else "+--")
            + self.theme.white_bold(title_str)
            + border_fn(("─" if self.unicode_ok else "-") * dash_count)
            + badge_styled
            + border_fn("╮" if self.unicode_ok else "+")
        )

        bar_width = max(14, min(36, inner - 42))
        bar_str = render_shimmer_bar(frac, bar_width, tick, self.theme, unicode_ok=self.unicode_ok)
        eta_str = format_duration_clock(eta_s) if eta_s is not None else "--:--"
        elapsed_str = format_duration_clock(elapsed_s)
        rate_str = f"{rate:.2f}/dtk" if rate > 0 else "--/dtk"

        bullet = "•" if self.unicode_ok else "|"
        ok_sym = "✓" if self.unicode_ok else "OK"
        skip_sym = "⊘" if self.unicode_ok else "-"
        err_sym = "✗" if self.unicode_ok else "X"

        loc_line = f"{st['adm4']} — {st['desa']}"
        if st["kecamatan"] and st["kecamatan"] != "-":
            loc_line += f" (Kec. {st['kecamatan']})"

        note_txt = str(st["note_text"])
        note_lvl = st["note_level"]
        if note_lvl == "ok":
            note_styled = self.theme.green(note_txt)
        elif note_lvl == "warn":
            note_styled = self.theme.yellow(note_txt)
        elif note_lvl == "err":
            note_styled = self.theme.red(note_txt)
        else:
            note_styled = self.theme.dim(note_txt)

        ok_cnt = int(st["ok"])
        unavail_cnt = int(st["unavailable"])
        fail_cnt = int(st["failed"])
        stat_ok = self.theme.green(f"{ok_sym} {ok_cnt} Sukses")
        stat_skip = self.theme.yellow(f"{skip_sym} {unavail_cnt} Tidak di BMKG (404)")
        stat_fail = self.theme.red(f"{err_sym} {fail_cnt} Gagal")

        raw_rows = [
            f" Status   : {wave_show} {st['status_text']}",
            f" Progres  : {bar_str} {self.theme.white_bold(f'{pct:5.1f}%')}  {self.theme.dim(f'({done}/{total} desa)')}",
            f" Waktu    : Berlalu {self.theme.bold(elapsed_str)}  {bullet}  Sisa ~{self.theme.bold_cyan(eta_str)}  {bullet}  Laju {rate_str}",
            f" Lokasi   : {self.theme.bold(loc_line)}",
            f" Statistik: {stat_ok}  │  {stat_skip}  │  {stat_fail}",
            f" Info     : {note_styled}",
        ]

        v_bar = border_fn("│" if self.unicode_ok else "|")
        lines = [top]
        for row in raw_rows:
            clipped = truncate_visible(f" {row}", inner)
            padded = pad_visible(clipped, inner, "<")
            lines.append(v_bar + padded + v_bar)

        bottom_line = ("╰" + ("─" * inner) + "╯") if self.unicode_ok else ("+" + ("-" * inner) + "+")
        lines.append(border_fn(bottom_line))
        return lines

    def _render_tty_frame(self) -> None:
        lines = self._build_panel_lines()
        buf: list[str] = []
        if self._rendered_lines > 0:
            buf.append(f"\x1b[{self._rendered_lines}A\r")
        for line in lines:
            buf.append(f"\x1b[2K{line}\n")
        payload = "".join(buf)
        try:
            self.stream.write(payload)
            self.stream.flush()
            self._rendered_lines = len(lines)
        except Exception:
            pass


def format_fetch_summary_panel(
    manifest: dict[str, Any],
    elapsed_s: float,
    theme: CliTheme,
    mode_label: str = "Live BMKG API",
) -> list[str]:
    """Menyusun panel ringkasan hasil akuisisi BMKG yang informatif dan rapi."""
    total = int(manifest.get("total_requested", 0))
    ok_cnt = int(manifest.get("success_count", 0))
    unavail_cnt = int(manifest.get("unavailable_count", 0))
    fail_cnt = int(manifest.get("failure_count", 0))
    pruned_cnt = int(manifest.get("pruned_count", 0))

    coverage_pct = (ok_cnt / total * 100.0) if total > 0 else 0.0
    body = [
        f"  Mode         : {mode_label}",
        f"  Waktu Ambil  : {manifest.get('fetched_at', '-')}",
        f"  Durasi Total : {format_duration_clock(elapsed_s)}",
        f"  Cakupan ADM4 : {ok_cnt}/{total} desa tersedia ({coverage_pct:.1f}%)  •  {unavail_cnt} tidak di BMKG (404)  •  {fail_cnt} gagal koneksi",
        f"  Atribusi     : {manifest.get('attribution', 'Sumber data: BMKG (Data Prakiraan Cuaca Terbuka)')}",
    ]
    if pruned_cnt > 0:
        body.append("  " + theme.badge_info(f"Optimasi penyimpanan: {pruned_cnt} berkas snapshot lama dibersihkan."))

    unavail_list = manifest.get("unavailable_adm4") or []
    if unavail_list:
        names = ", ".join(f"{it.get('desa')} ({it.get('adm4')})" for it in unavail_list[:4])
        if len(unavail_list) > 4:
            names += f", +{len(unavail_list) - 4} lainnya"
        body.append(
            "  "
            + theme.badge_warn(
                f"Tidak tersedia di API BMKG (404): {names} — area tetap terestimasi oleh model Laplace."
            )
        )

    failed_list = manifest.get("failed_adm4") or []
    if failed_list:
        names = ", ".join(f"{it.get('desa')} ({it.get('adm4')})" for it in failed_list[:4])
        if len(failed_list) > 4:
            names += f", +{len(failed_list) - 4} lainnya"
        body.append("  " + theme.badge_err(f"Gagal koneksi/server: {names}"))

    accent = "green" if fail_cnt == 0 else "cyan"
    badge = "Selesai" if fail_cnt == 0 else f"{fail_cnt} Gagal"
    return theme.panel("KELANA — AKUISISI DATA BMKG", body, badge=badge, accent=accent)
