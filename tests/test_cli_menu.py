"""Pengujian menu interaktif CLI dengan mocking input() untuk alur 01, 02, dan 04."""

from pathlib import Path

from src.cli_menu import run_interactive_menu
from src.history import list_history

FIXTURE_GEOJSON = Path(__file__).parent / "fixtures" / "synthetic_kebumen_kecamatan.geojson"


def test_menu_invalid_input_back_and_end_to_end_01_02_04(tmp_path):
    # Urutan input simulasi:
    # - "99" (tidak valid -> diulang)
    # - "01" (Regional Mapping) -> "2" (snapshot) -> "1" (fixture snapshot) -> "1" (now) -> "y"
    # - "02" (Location Search) -> "1" (nama desa) -> "y" (reuse sumber+waktu) -> "1" (kecamatan 1) -> "1" (desa 1) -> "y" -> "0" (kembali)
    # - "04" (Riwayat) -> "1" (lihat detail run terbaru) -> "0" (kembali)
    # - "00" (Keluar)
    inputs = iter(
        [
            "99",
            "01",
            "2",
            "1",
            "1",
            "y",
            "02",
            "1",
            "y",
            "1",
            "1",
            "y",
            "0",
            "04",
            "1",
            "0",
            "00",
        ]
    )
    outputs: list[str] = []

    exit_code = run_interactive_menu(
        out_dir=tmp_path,
        cell_size_m=2000.0,
        repeats=2,
        geojson_override=FIXTURE_GEOJSON,
        input_fn=lambda prompt: next(inputs),
        print_fn=outputs.append,
    )

    assert exit_code == 0
    full_text = "\n".join(outputs)
    assert "tidak valid" in full_text
    assert "RINGKASAN HASIL PEMETAAN" in full_text
    assert "KELANA - LOCATION RESULT" in full_text
    assert "Detail Run ID" in full_text
    assert "Terima kasih" in full_text

    df_hist = list_history(out_dir=tmp_path)
    assert len(df_hist) == 2
    assert set(df_hist["jenis"]) == {"map", "locate"}


def test_menu_zero_returns_from_submenus(tmp_path):
    inputs = iter(["1", "0", "2", "0", "3", "0", "0"])
    outputs: list[str] = []
    exit_code = run_interactive_menu(
        out_dir=tmp_path,
        input_fn=lambda prompt: next(inputs),
        print_fn=outputs.append,
    )
    assert exit_code == 0


def test_live_fetch_progress_tty_and_fallback(tmp_path):
    import io
    from src.cli_theme import CliTheme, LiveFetchProgress, visible_len

    class FakeTty(io.StringIO):
        encoding = "utf-8"

        def isatty(self) -> bool:
            return True

    fake_tty = FakeTty()
    th_tty = CliTheme(use_color=True, width=84)
    with LiveFetchProgress(theme=th_tty, print_fn=print, stream=fake_tty, refresh_interval_s=0.05) as ui:
        ui.handle_event({"phase": "start", "total": 2, "delay_s": 1.1})
        ui.handle_event({"phase": "fetching", "index": 1, "total": 2, "adm4": "33.05.11.2001", "desa": "Bojongsari", "kecamatan": "Alian"})
        ui.handle_event({"phase": "item_done", "index": 1, "total": 2, "adm4": "33.05.11.2001", "desa": "Bojongsari", "kecamatan": "Alian", "status": "unavailable", "detail": "HTTP 404"})
        ui.handle_event({"phase": "fetching", "index": 2, "total": 2, "adm4": "33.05.01.2001", "desa": "Argopeni", "kecamatan": "Ayah"})
        ui.handle_event({"phase": "item_done", "index": 2, "total": 2, "adm4": "33.05.01.2001", "desa": "Argopeni", "kecamatan": "Ayah", "status": "ok"})
        lines = ui._build_panel_lines()
        assert len(lines) >= 8
        widths = {visible_len(line) for line in lines}
        assert len(widths) == 1
        ui.handle_event({"phase": "complete", "total": 2, "pruned_count": 3, "manifest": {}})

    raw_tty = fake_tty.getvalue()
    assert "\x1b[?25l" in raw_tty
    assert "\x1b[?25h" in raw_tty
    assert "AKUISISI DATA LIVE BMKG" in raw_tty
    assert "100.0%" in raw_tty

    # Non-TTY fallback: tidak memakai escape cursor-up
    fallback_logs: list[str] = []
    th_plain = CliTheme(use_color=False, width=84)
    with LiveFetchProgress(theme=th_plain, print_fn=fallback_logs.append) as ui2:
        ui2.handle_event({"phase": "start", "total": 2, "delay_s": 1.1})
        ui2.handle_event({"phase": "item_done", "index": 1, "total": 2, "adm4": "33.05.11.2001", "desa": "Bojongsari", "kecamatan": "Alian", "status": "unavailable", "detail": "HTTP 404"})
        ui2.handle_event({"phase": "item_done", "index": 2, "total": 2, "adm4": "33.05.01.2001", "desa": "Argopeni", "kecamatan": "Ayah", "status": "ok"})
        ui2.handle_event({"phase": "complete", "total": 2, "pruned_count": 0, "manifest": {}})

    joined = "\n".join(fallback_logs)
    assert "Memulai unduhan live BMKG API" in joined
    assert "33.05.11.2001 (Bojongsari)" in joined
    assert "\x1b[" not in joined


def test_menu_01_live_option_uses_progress_and_handles_cancel(monkeypatch, tmp_path):
    from src import cli_menu

    def fake_fetch(**kwargs):
        cb = kwargs.get("progress_cb")
        if cb:
            cb({"phase": "start", "total": 1, "delay_s": 1.1})
            cb({"phase": "item_done", "index": 1, "total": 1, "adm4": "33.05.01.2001", "desa": "Argopeni", "kecamatan": "Ayah", "status": "ok"})
            cb({"phase": "complete", "total": 1, "pruned_count": 0, "manifest": {}})
        raise KeyboardInterrupt()

    monkeypatch.setattr(cli_menu, "fetch_bmkg_snapshot", fake_fetch)
    inputs = iter(["01", "1", "00"])
    outputs: list[str] = []
    exit_code = run_interactive_menu(
        base_dir=tmp_path,
        out_dir=tmp_path / "results",
        input_fn=lambda prompt: next(inputs),
        print_fn=outputs.append,
    )
    assert exit_code == 0
    full = "\n".join(outputs)
    assert "dibatalkan oleh pengguna" in full
