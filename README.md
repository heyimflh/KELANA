# KELANA — Kebumen Estimation across Locations: Analysis of Numerical Air-temperature

*Exploring Every Coordinate of Kebumen.*

**KELANA** adalah program Python CLI (*offline-first*, tanpa GUI/web) untuk mengestimasi sebaran suhu udara di Kabupaten Kebumen dari **Data Prakiraan Cuaca Terbuka BMKG** menggunakan **persamaan Laplace 2D** (metode beda hingga) dan menyelesaikan sistem persamaan linear `A·T = b` dengan tiga *solver* buatan sendiri: **Eliminasi Gauss** (metode utama/resmi), **LU Doolittle**, dan **Gauss-Seidel**.

> **Atribusi Sumber Data Wajib:** Sumber data: BMKG (Data Prakiraan Cuaca Terbuka).

---

## 1. Fitur Utama
1. **Pemetaan Regional (`Regional Mapping` / Menu `[01]`):** Memproyeksikan titik desa BMKG ke UTM 49S (`EPSG:32749`), membentuk grid persegi seragam bermasking poligon Kabupaten Kebumen, menyematkan *anchor* Dirichlet dan kondisi fluks nol di tepi domain, menyelesaikan SPL dengan tiga *solver*, serta menghasilkan `temperature_results.csv` dan peta kontur 300 dpi (`kelana_contour.png`).
2. **Pencarian Lokasi (`Location Search` / Menu `[02]`):** Estimasi suhu berdasarkan **nama desa/kelurahan**, **koordinat geografis** (dengan uji *point-in-polygon* Kebumen), atau **kecamatan** (titik representatif maupun distribusi seluruh kecamatan) memakai interpolasi bilinear dengan *fallback* simpul valid terdekat (`interp=nearest`).
3. **Analisis Metode & Validasi (`Method Analysis` / Menu `[03]`):** Perbandingan akurasi (`Ea`, `Er`, residual `R`), waktu komputasi median/min/maks (`perf_counter`), jumlah iterasi, eksperimen kekokohan (*pivoting*, tebakan awal, toleransi), pemakaian ulang faktor LU lintas waktu prakiraan, serta validasi *leave-one-out* (MAE, RMSE, *baseline* IDW).
4. **Riwayat Analisis (`Result History` / Menu `[04]`):** Pelacakan setiap eksekusi dengan `run_id` (`YYYYMMDD-HHMMSS-<jenis>`), `results/history.csv`, `run_meta.json`, dan `run_report.md`.

---

## 2. Instalasi

Persyaratan minimum: **Python 3.10+** (diuji pada Python 3.13.5).

### Windows (PowerShell / CMD)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Opsional)* Jika memakai cadangan OpenWeatherMap API (P2) saat BMKG gagal total, atur API key melalui variabel lingkungan `OPENWEATHER_API_KEY` (jangan menuliskan API key di dalam repositori).

---

## 3. Cara Penggunaan

### Mode Menu Interaktif (Default)
```bash
python main.py
```
Menu utama menampilkan pilihan `[01]` Pemetaan Suhu Seluruh Kebumen, `[02]` Estimasi Suhu Lokasi Tertentu, `[03]` Perbandingan Metode Numerik dan Validasi, `[04]` Riwayat dan Hasil Analisis, dan `[00]` Keluar. Setiap sublayar memiliki `[0]` untuk kembali, dan `Ctrl+C` keluar bersih tanpa *traceback*.

### Subperintah Non-Interaktif
```bash
python main.py --help
python main.py demo1d
python main.py fetch --validate-only
python main.py fetch --offline --snapshot <path_snapshot>
python main.py process --snapshot <path_snapshot>
python main.py map --cell-size 1000 --step now
python main.py locate --village <adm4_atau_nama>
python main.py locate --coord "-7.6685, 109.6540"
python main.py locate --district "<nama_kecamatan>" --distribution
python main.py compare --config canonical --grid 5 --bc synthetic
python main.py benchmark
python main.py validate
python main.py history [--show <RUN_ID>]
python main.py all
```

### Opsi Umum & Kode Keluar
- **Opsi umum:** `--time "YYYY-MM-DD HH:MM"`, `--step {now,+3h,+6h,+12h}`, `--source {live,snapshot}`, `--snapshot PATH`, `--cell-size M` (default `1000`), `--grid N` (default `10`), `--method {gauss,lu,seidel,all}`, `--bc {synthetic,idw}`, `--tol` (`1e-6`), `--max-iter` (`100000`), `--repeats` (`10`), `--out DIR`, `--no-plot`, `--no-color`, `--verbose`.
- **Kode keluar:** `0` sukses · `1` argumen/konfigurasi salah · `2` data kosong/tidak valid · `3` kegagalan numerik (singular/tidak konvergen) · `4` kesalahan jaringan · `5` koordinat di luar wilayah studi Kebumen.

---

## 4. Struktur Repositori & Keluaran
```
KELANA/
├── main.py                  # Entry point CLI dan orkestrasi subperintah
├── config.py                # Parameter global, konstanta, dan atribusi
├── requirements.txt         # Versi dependensi terkunci
├── data/
│   ├── raw/                 # Snapshot JSON BMKG & bmkg_snapshot.json
│   ├── processed/           # temperature_data.csv & kebumen_villages.csv
│   └── geographic/          # kebumen_kecamatan.geojson, kebumen_adm4.csv (+ template)
├── src/
│   ├── solvers/             # base.py, gaussian.py, lu_doolittle.py, gauss_seidel.py
│   ├── cli_menu.py          # Menu interaktif berbasis terminal
│   ├── data_fetcher.py      # Akuisisi BMKG (rate limit >= 1.1s, retry, manifest)
│   ├── data_processor.py    # Parsing nested JSON, validasi kualitas, filter waktu
│   ├── coordinate_converter.py  # WGS84 <-> UTM 49S (EPSG:32749)
│   ├── grid_generator.py    # Grid seragam, masking poligon dissolve, index_map
│   ├── anchors.py           # Snap desa BMKG ke simpul domain V
│   ├── boundary_conditions.py   # Tepi kanonik (sintetis & IDW)
│   ├── laplace_model.py     # Pembentukan SPL 1D, 2D kanonik, dan 2D regional
│   ├── interpolation.py     # Bilinear, nearest fallback, dan IDW
│   ├── location_service.py  # Resolusi desa/koordinat/kecamatan & caching
│   ├── evaluation.py        # Metrik Ea, Er, R, waktu solve, benchmark & kekokohan
│   ├── validation.py        # Leave-one-out MAE/RMSE dan baseline IDW
│   ├── visualization.py     # Peta kontur 300 dpi dan grafik performa
│   └── history.py           # Manajemen run_id, history.csv, run_meta.json, run_report.md
├── results/
│   ├── history.csv
│   ├── runs/<run_id>/{csv,plots,reports}/
│   └── locations/<slug>_result.csv
├── docs/                    # IMPLEMENTATION_NOTES.md, DATA_TODO.md, PAPER_SUMMARY.md
└── tests/                   # Unit test, regresi, & tests/fixtures/ (SYNTHETIC)
```

---

## 5. Pengujian Otomatis
```bash
pytest -v
```

---

## 6. Pernyataan Ilmiah & Keterbatasan Wajib (PRD Bagian 2.4)
1. **Prakiraan vs Pengukuran:** Data BMKG adalah **prakiraan**, bukan pengukuran termometer lapangan. Klaim penelitian adalah *estimasi spasial berdasarkan nilai prakiraan BMKG*.
2. **Model Tunak per Snapshot:** Persamaan Laplace memodelkan keadaan **tunak (*steady state*)**. Setiap waktu prakiraan diselesaikan sebagai skenario snapshot terpisah; KELANA bukan sistem prediksi waktu.
3. **Makna Validasi Leave-One-Out:** Karena acuan dan pembanding sama-sama berasal dari prakiraan BMKG, validasi *leave-one-out* menguji kemampuan model merekonstruksi nilai prakiraan yang disembunyikan, **bukan** kesesuaian terhadap suhu aktual lapangan.
4. **Faktor Fisik Tidak Dimodelkan:** Model belum memperhitungkan elevasi/ketinggian, tutupan lahan, vegetasi, kedekatan laut, maupun topografi.
5. **Variabel Lain:** Parameter BMKG selain suhu (kelembapan, angin, curah hujan, awan) hanya ditampilkan apa adanya dengan label *"Data BMKG, bukan hasil estimasi Laplace"*.

---

## 7. Sumber Data & Catatan Lisensi Geografis
- **Data Cuaca:** Data Prakiraan Cuaca Terbuka BMKG (`https://api.bmkg.go.id/publik/prakiraan-cuaca`) — wajib mencantumkan atribusi *"Sumber data: BMKG (Data Prakiraan Cuaca Terbuka)"* serta mematuhi batas akses ≤ 60 request/menit/IP (jeda sekuensial ≥ 1,1 detik). *Snapshot* tersimpan di `data/raw/bmkg_snapshot.json` (`fetched_at: 2026-11-26T13:40:58+07:00`, cakupan `459/460` desa/kelurahan Kebumen).
- **Data Geografis (`kebumen_adm4.csv` & `kebumen_kecamatan.geojson`):**
  - `data/geographic/kebumen_adm4.csv`: `460` desa/kelurahan (`449` desa, `11` kelurahan) pada `26` kecamatan (`33.05.01`–`33.05.26`).
  - `data/geographic/kebumen_kecamatan.geojson`: `26` poligon batas kecamatan Kabupaten Kebumen (`EPSG:4326`). Sumber geometri batas kecamatan: **Badan Informasi Geospasial (BIG), `BATAS_KECAMATAN_AR_2026`, Edisi Juni 2026, diakses 26 November 2026** (via layanan ArcGIS REST resmi BIG; tercantum berstatus *Terbuka* pada `data.go.id` tanpa nomor lisensi CC eksplisit — lihat [README_sumber_kebumen_kecamatan.txt](README_sumber_kebumen_kecamatan.txt) dan [docs/DATA_TODO.md](docs/DATA_TODO.md)). Batas wilayah merupakan representasi administratif terbuka (dalam pemenuhan Satu Data Indonesia) dan tidak diklaim sempurna secara kadastral.
- **Fixture Uji Offline:** Pengujian unit otomatis tetap menyimpan *fixture* bertanda `SYNTHETIC` di `tests/fixtures/` agar regresi dapat dijalankan terisolasi dari data produksi.
