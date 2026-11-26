# Ringkasan Bahan Paper & Presentasi KELANA (`PAPER_SUMMARY.md`)

Seluruh angka di bawah ini berasal dari eksekusi nyata **Run ID `20261126-135552-all`** menggunakan **Data Prakiraan Cuaca Terbuka BMKG Kabupaten Kebumen** (`fetched_at: 2026-11-26T13:40:58+07:00`, skenario `2026-11-26 14:00:00 WIB`) dan **Batas Kecamatan BIG (`BATAS_KECAMATAN_AR` edisi Juni 2026)**, dengan 10 pengulangan pengukuran waktu (`repeats=10`) setelah 1 *warm-up*.

## 1. Hasil Kasus Dasar 1D (`demo1d`)
- Batas `T0 = 30.0 °C`, `T4 = 26.0 °C`, `m = 3` titik interior; solusi analitik `[29, 28, 27]`.
- Eliminasi Gauss: `[29, 28, 27]`, `Ea = 0.00e+00`, `R = 7.11e-15`, median `0.075 ms`.
- LU Doolittle: `[29, 28, 27]`, `Ea = 0.00e+00`, `R = 7.11e-15`, median `0.113 ms`.
- Gauss-Seidel: `[29, 28, 27]`, `Ea = 9.55e-09`, `R = 9.55e-09`, `32` iterasi, median `0.141 ms`.

## 2. Benchmark Skala Ukuran `n` — Model Kanonik Harmonik (`x² - y² + 28`)

| Grid `N×N` | Unknown `n` | Gauss Median (ms) | LU Median (ms) | GS Median (ms) | Iterasi GS | `Ea` Gauss/LU | `Ea` GS |
|---|---|---|---|---|---|---|---|
| 3×3 | 1 | 0.016 | 0.063 | 0.050 | 2 | 0.00e+00 | 0.00e+00 |
| 5×5 | 9 | 0.240 | 0.290 | 0.299 | 34 | 1.07e-14 / 3.55e-15 | 3.06e-09 |
| 7×7 | 25 | 1.632 | 1.844 | 1.855 | 77 | 7.11e-15 | 1.18e-08 |
| 10×10 | 64 | 2.012 | 4.428 | 7.684 | 169 | 2.13e-14 | 3.61e-08 |
| 15×15 | 169 | 13.279 | 6.939 | 56.030 | 394 | 3.91e-14 | 9.45e-08 |
| 20×20 | 324 | 15.951 | 21.637 | 129.219 | 705 | 5.68e-14 | 1.80e-07 |
| 30×30 | 784 | 43.719 | 78.225 | 1174.087 | 1573 | 2.06e-13 | 4.24e-07 |

## 3. Benchmark Regional Kebumen & Pemakaian Ulang Faktor LU (Data Nyata BMKG)
- **Cakupan data:** `459/460` desa berhasil di-*fetch*; pada skenario `2026-11-26 14:00:00 WIB` terdapat `452` titik valid yang di-*snap* ke `435` simpul *anchor* pada `h = 1000 m` (`1332` simpul domain, `897` *unknown*, rasio anchor/unknown `0.485`, jarak snap maks `686.0 m`, `0` titik dibuang).
- **Distribusi suhu estimasi wilayah (`h = 1000 m`):** `min = 23.00 °C`, `rata-rata = 25.93 °C`, `maks = 27.00 °C` (pesisir selatan lebih hangat, pegunungan timur laut lebih sejuk).
- **Skala resolusi regional (`h = 4000, 2000, 1000 m`):**
  - `h = 4000 m`: `82` simpul domain terisi penuh oleh `82` *anchor* (`0` *unknown* — demonstrasi langsung Risiko `R4`).
  - `h = 2000 m` (`n = 63`): Gauss `2.383 ms`, LU `6.415 ms`, GS `1.506 ms` (`31` iterasi, `Ea = 3.25e-09`).
  - `h = 1000 m` (`n = 897`): Gauss `77.231 ms`, LU `113.445 ms`, GS `132.951 ms` (`110` iterasi, `Ea = 2.22e-08`).
- **Pemakaian ulang LU (`h = 1000 m`, `n = 897`):**
  - Langkah awal `14:00` (faktorisasi + substitusi): `107.45 ms` (`fact = 91.11 ms, sub = 16.34 ms`).
  - Langkah `17:00` (substitusi ulang): `16.87 ms` (~6,4× lebih cepat).
  - Langkah `20:00` (substitusi ulang): `17.31 ms` (~6,2× lebih cepat).
- **Uji kekokohan:**
  - *Pivoting*: matriks dengan `a11 = 0` berhasil dengan `pivot=True` dan terdeteksi `ValueError("Matriks singular")` saat `pivot=False`.
  - Tebakan awal `x0 = 28` memangkas iterasi GS dari `169` (`x0 = 0`) menjadi `57` iterasi pada `N=10`.
  - Toleransi `1e-4 / 1e-6 / 1e-8`: `132 / 169 / 206` iterasi dengan `Ea = 3.60e-06 / 3.61e-08 / 3.62e-10`.

## 4. Validasi Leave-One-Out (452 Desa Nyata Kebumen, `h = 1000 m`)
- **Laplace 2D Regional (Eliminasi Gauss):** `MAE = 0.1301 °C`, `RMSE = 0.2328 °C`, `MaxErr = 1.0001 °C`, `Bias = +0.0056 °C`.
- **Baseline IDW (`power=2, k=4`):** `MAE = 0.1152 °C`, `RMSE = 0.2392 °C`, `MaxErr = 1.0000 °C`, `Bias = +0.0111 °C`.
- **Temuan:** Model Laplace 2D mencapai **RMSE lebih rendah** (`0.2328 °C` vs `0.2392 °C`) dan bias lebih kecil (`+0.0056 °C` vs `+0.0111 °C`) dibanding *baseline* IDW, menunjukkan stabilitas yang lebih baik terhadap galat ekstrem.
- **Keterbatasan wajib (PRD 2.4 & 12.3):** Data BMKG adalah prakiraan (bukan pengukuran termometer), model tunak per snapshot, validasi LOO hanya menguji rekonstruksi nilai prakiraan BMKG, serta efek elevasi, tutupan lahan, dan topografi belum dimodelkan.

## 5. Urutan Demo Presentasi (PRD Bagian 21)
1. `python main.py demo1d`
2. `python main.py compare --config canonical --grid 5 --bc synthetic`
3. `python main.py` → `[01]` Pemetaan Kebumen → tampilkan peta kontur `kelana_contour.png`
4. `[02]` Estimasi lokasi (`Semanding`, koordinat Kebumen vs luar Kebumen, distribusi `Gombong`)
5. `[03]` Grafik `performance_plots.png` dan hasil validasi LOO 452 desa
6. `[04]` Riwayat untuk membuka kembali `20261126-135552-all`
