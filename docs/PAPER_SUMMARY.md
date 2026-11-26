# Ringkasan Bahan Paper & Presentasi KELANA (`PAPER_SUMMARY.md`)

> **Catatan Penting:** Angka tabel benchmark dan validasi regional di bawah ini berasal dari eksekusi aktual kode KELANA pada **fixture uji `SYNTHETIC`** (`tests/fixtures/`). Setelah data nyata `kebumen_adm4.csv`, `kebumen_kecamatan.geojson`, dan snapshot BMKG nyata tersedia (lihat `docs/DATA_TODO.md`), jalankan ulang `python main.py all` untuk memperbarui angka tabel dengan data Kebumen sesungguhnya.

## 1. Hasil Kasus Dasar 1D (`demo1d`)
- Batas `T0 = 30.0 °C`, `T4 = 26.0 °C`, `m = 3` titik interior.
- Solusi analitik: `[29, 28, 27]`.
- Eliminasi Gauss (`Ea = 0.00e+00`), LU Doolittle (`Ea = 0.00e+00`), Gauss-Seidel (`Ea = 9.55e-09`, `32` iterasi, `R = 9.55e-09`).

## 2. Benchmark Skala Ukuran `n` (Model Kanonik Harmonik `x² - y² + 28`, 10 Pengulangan)
*(Diambil dari `method_comparison.csv` pada run `20261126-130158-all`)*

| Grid `N×N` | Unknown `n` | Gauss Median (ms) | LU Median (ms) | GS Median (ms) | Iterasi GS | `Ea` Gauss/LU | `Ea` GS |
|---|---|---|---|---|---|---|---|
| 3×3 | 1 | 0.014 | 0.052 | 0.047 | 2 | 0.00e+00 | 0.00e+00 |
| 5×5 | 9 | 0.436 | 0.382 | 0.233 | 34 | 1.07e-14 / 3.55e-15 | 3.06e-09 |
| 7×7 | 25 | 0.672 | 0.769 | 0.987 | 77 | 7.11e-15 | 1.18e-08 |
| 10×10 | 64 | 2.658 | 2.058 | 4.578 | 169 | 2.13e-14 | 3.61e-08 |
| 15×15 | 169 | 5.257 | 6.409 | 53.684 | 394 | 3.91e-14 | 9.45e-08 |
| 20×20 | 324 | 23.360 | 25.155 | 117.151 | 705 | 5.68e-14 | 1.80e-07 |
| 30×30 | 784 | 42.953 | 108.492 | 1174.335 | 1573 | 2.06e-13 | 4.24e-07 |

## 3. Model Regional & Pemakaian Ulang Faktor LU (Fixture `SYNTHETIC`, 20 Desa)
- **Resolusi `h = 4000 / 2000 / 1000 m`:** Unknown `34 / 205 / 886`; Gauss-Seidel konvergen 100% dalam `29 / 161 / 772` iterasi (`h=1000 m`: Gauss `64.30 ms`, LU `90.02 ms`, GS `597.03 ms`).
- **Pemakaian ulang LU (`h = 2000 m`, `n = 205`):** Faktorisasi awal + substitusi `09:00` = `18.91 ms`; substitusi ulang `12:00` = `1.41 ms`; substitusi ulang `15:00` = `0.89 ms`.
- **Kekokohan:**
  - *Pivoting*: matriks dengan `a11 = 0` sukses dengan `pivot=True` dan gagal terdeteksi dengan `ValueError` saat `pivot=False`.
  - Tebakan awal `x0 = 28` memangkas iterasi GS dari `169` (`x0 = 0`) menjadi `57` iterasi pada `N=10`.
  - Toleransi `1e-4 / 1e-6 / 1e-8`: `132 / 169 / 206` iterasi dengan `Ea = 3.60e-06 / 3.61e-08 / 3.62e-10`.

## 4. Validasi Leave-One-Out (Fixture `SYNTHETIC`, `h = 1000 m`, 20 Titik)
- **Laplace 2D Regional (Gauss):** `MAE = 0.2183 °C`, `RMSE = 0.2672 °C`, `MaxErr = 0.5006 °C`, `Bias = -0.0021 °C`.
- **Baseline IDW (`power=2, k=4`):** `MAE = 0.1680 °C`, `RMSE = 0.2030 °C`, `MaxErr = 0.4484 °C`, `Bias = -0.0063 °C`.
- **Keterbatasan wajib dicantumkan:** Validasi *leave-one-out* hanya menguji rekonstruksi nilai prakiraan BMKG, bukan suhu aktual lapangan; model tunak per snapshot dan mengabaikan elevasi, tutupan lahan, serta topografi.

## 5. Urutan Demo Presentasi (PRD Bagian 21)
1. `python main.py demo1d` (menunjukkan `[29, 28, 27]` pada ketiga solver).
2. `python main.py compare --config canonical --grid 5 --bc synthetic` (menunjukkan matriks `9×9` dan kesesuaian solusi).
3. `python main.py` -> Menu `[01]` Pemetaan Suhu Seluruh Kebumen -> lihat peta kontur `kelana_contour.png`.
4. Menu `[02]` Estimasi Suhu Lokasi Tertentu (desa, koordinat valid/ditolak di luar wilayah, kecamatan).
5. Menu `[03]` Grafik `performance_plots.png` (`waktu vs n`, `iterasi vs n`, `galat vs n`) dan Leave-One-Out.
6. Menu `[04]` Riwayat untuk membuka kembali detail hasil tanpa komputasi ulang.
