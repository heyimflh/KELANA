<div align="center">

# 🌡️ K E L A N A

### **Kebumen Estimation across Locations: Analysis of Numerical Air-temperature**
*Exploring Every Coordinate of Kebumen.*

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B%20(tested%203.13.5)-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Numerical%20Method-2D%20Laplace%20FDM-0D9488?style=for-the-badge" alt="2D Laplace FDM">
  <img src="https://img.shields.io/badge/Solvers-100%25%20From%20Scratch-7C3AED?style=for-the-badge" alt="Scratch Solvers">
  <img src="https://img.shields.io/badge/Tests-69%20Passed%20(pytest)-16A34A?style=for-the-badge&logo=pytest&logoColor=white" alt="69 Passed">
  <img src="https://img.shields.io/badge/Interface-CLI%20(Offline--First)-1F2937?style=for-the-badge" alt="CLI">
</p>

<p>
  <a href="#-tentang-program">Tentang Program</a> •
  <a href="#-alur-lengkap-program">Alur Program</a> •
  <a href="#-cara-kerja-di-balik-layar">Cara Kerja</a> •
  <a href="#-metode-numerik">Metode</a> •
  <a href="#-hasil--output-program">Hasil & Output</a> •
  <a href="#-instalasi--cara-menjalankan">Instalasi & Pakai</a> •
  <a href="#-pernyataan-ilmiah--sumber-data">Keterbatasan Ilmiah</a>
</p>

</div>

> **Atribusi Sumber Data Wajib:** **Sumber data: BMKG (Data Prakiraan Cuaca Terbuka)** — `https://api.bmkg.go.id/publik/prakiraan-cuaca` dan batas administratif **Badan Informasi Geospasial (BIG)** `BATAS_KECAMATAN_AR_2026`.

---

## 📌 Tentang Program

**KELANA** adalah sistem estimasi suhu udara spasial berbasis **Python CLI** (*offline-first*, tanpa GUI/web) untuk wilayah **Kabupaten Kebumen, Jawa Tengah**. Data prakiraan cuaca terbuka BMKG hanya tersedia pada titik-titik desa/kelurahan tertentu, sehingga area di antara titik-titik tersebut (seperti kawasan pegunungan utara, pedalaman, persawahan, hingga pesisir) belum memiliki angka suhu langsung.

KELANA mengisi kekosongan spasial tersebut secara matematis menggunakan **Persamaan Diferensial Parsial Laplace 2D** dalam keadaan tunak (*steady-state*) yang didiskretisasi dengan **Metode Beda Hingga (*Finite Difference Method*)**, membentuk Sistem Persamaan Linear (SPL) jarang berukuran besar:

$$A \cdot T = b$$

Seluruh SPL diselesaikan oleh **tiga *solver* numerik buatan sendiri (*from scratch*)** di dalam `src/solvers/` tanpa memanggil fungsi pemecah matriks eksternal (`numpy.linalg.solve` hanya digunakan di modul evaluasi/validasi sebagai solusi acuan pembanding):
1. **Eliminasi Gauss dengan *Partial Pivoting*** — metode resmi utama yang dilaporkan.
2. **Dekomposisi LU Doolittle (`PA = LU`)** — pembanding langsung dengan dukungan pemakaian ulang faktor $L, U$ lintas waktu prakiraan.
3. **Iterasi Gauss-Seidel** — pembanding iteratif berbasis kriteria konvergensi ganda.

### 🎓 Konteks Akademik

| Atribut | Keterangan |
| :--- | :--- |
| **Mata Kuliah** | Metode Numerik — Materi Sistem Persamaan Linear (SPL) |
| **Kelas / Kelompok** | **3B / Kelompok 3** |
| **Anggota Kelompok** | • Dwi Agus Maulana (`L0325022`)<br>• M. Fakhri Abdullah (`L0325030`)<br>• Nisa Rahmawati (`L0325032`)<br>• Alldita Putri Amelia (`L0325037`) |
| **Dosen Pengampu** | Tara Afri Melandari, S.Mat., M.Mat. |
| **Institusi** | S-1 Informatika PSDKU Kebumen, FATISDA, Universitas Sebelas Maret (UNS) |

---

## 🔄 Alur Lengkap Program

Diagram berikut menggambarkan alur utuh KELANA dari akuisisi data mentah hingga visualisasi, pencatatan riwayat, dan pencarian koordinat interaktif:

```mermaid
flowchart TD
    A["Data Prakiraan BMKG (Live API >=1.1s/req atau Snapshot Lokal JSON)"] --> B["Data Processor (Parsing 459 Desa Valid & Filter Waktu Skenario)"]
    G["GeoJSON 26 Kecamatan Kebumen (BIG 2026)"] --> C["Proyeksi UTM Zona 49S (EPSG:32749 via PyProj)"]
    B --> C
    C --> D["Grid Persegi h=1000m (44x52 Simpul) & Masking Poligon Kebumen (1.332 Simpul V)"]
    D --> E["Snapping Anchor BMKG (435 Anchor) vs Variabel Unknown (897 Unknown)"]
    E --> F["Pembentukan SPL Sparse A*T = b (Fluks Nol di Tepi Poligon)"]
    F --> S1["Solver 1: Eliminasi Gauss (Metode Utama)"]
    F --> S2["Solver 2: LU Doolittle (PA = LU)"]
    F --> S3["Solver 3: Iterasi Gauss-Seidel"]
    S1 --> P["Pascapemrosesan & Evaluasi"]
    S2 --> P
    S3 --> P
    P --> O1["Peta Kontur 300 DPI & CSV Grid Regional (map)"]
    P --> O2["Estimasi Lokasi & Jejak Langkah Runtut (locate)"]
    P --> O3["Benchmark, Kekokohan & Validasi LOO vs IDW (compare / validate)"]
    P --> O4["Arsip Riwayat per run_id (results/runs/ & history.csv)"]
```

### Fitur Utama Berdasarkan Menu Interaktif
1. **`[01]` Pemetaan Suhu Seluruh Kebumen (`map`):** Memetakan grid seluruh Kebumen ($h = 1000\text{ m}$), menyelesaikan SPL regional, lalu menghasilkan `temperature_results.csv` dan peta kontur 300 DPI (`kelana_contour.png`).
2. **`[02]` Estimasi Suhu Lokasi Tertentu (`locate`):** Estimasi berdasarkan **Nama Desa/Kode ADM4**, **Koordinat GPS Sembarang** (dengan uji *point-in-polygon* batas Kebumen), atau **Kecamatan** (titik representatif maupun distribusi kontur), lengkap dengan **tampilan langkah perhitungan numerik tahap demi tahap** sebelum hasil akhir.
3. **`[03]` Perbandingan Metode Numerik & Validasi (`compare` / `benchmark` / `validate`):** Membandingkan galat absolut (`Ea`), galat relatif (`Er`), residual aljabar (`R`), waktu komputasi median/min/maks (`perf_counter`), uji kekokohan, efisiensi *LU reuse*, serta validasi *Leave-One-Out* (MAE & RMSE vs *baseline* IDW).
4. **`[04]` Riwayat dan Hasil Analisis (`history`):** Mencatat setiap eksekusi dengan ID unik `YYYYMMDD-HHMMSS-<jenis>` beserta laporan Markdown (`run_report.md`) dan log eksekusi (`run.log`).

---

## ⚙️ Cara Kerja di Balik Layar

Bagaimana KELANA benar-benar mengestimasi suhu di titik koordinat yang tidak memiliki stasiun cuaca?

1. **Konversi Proyeksi Metrik (`UTM 49S`):** Seluruh koordinat lintang–bujur (`EPSG:4326`) diproyeksikan terlebih dahulu ke satuan meter pada **UTM Zona 49S (`EPSG:32749`)** agar jarak antar-simpul grid seragam ($h_x = h_y = 1000\text{ m}$).
2. **Masking Wilayah Studi:** Grid berukuran $44 \times 52$ ditumpangkan ke atas poligon tergabung (*dissolved polygon*) Kabupaten Kebumen. Sebanyak **1.332 simpul** di dalam daratan dipertahankan sebagai domain $V$, sedangkan titik di luar batas (termasuk laut selatan) ditandai `OUTSIDE`.
3. **Penyematan *Anchor* & Identifikasi *Unknown*:** Titik prakiraan BMKG di-snap ke simpul $V$ terdekat (jika bertumpuk dirata-ratakan; dibuang bila jarak $> 2h$). Pada skenario utama (`2026-11-26 14:00 WIB`), terbentuk **435 simpul *Anchor*** (nilai tetap Dirichlet dari BMKG) dan **897 simpul *Unknown*** (daerah kosong di alam bebas yang akan dihitung suhunya).
4. **Persamaan Beda Hingga Laplace 2D:** Setiap simpul *unknown* $u \in U$ memenuhi persamaan kesetimbangan difusi termal terhadap maksimal 4 tetangga kardinalnya di dalam domain $V$:
   $$d_u \cdot T_u - \sum_{v \in N(u) \cap U} T_v = \sum_{k \in N(u) \cap K} T_k$$
   dengan $d_u = |N(u) \cap V|$ sehingga tepi poligon Kebumen otomatis berkondisi batas Neumann (fluks nol $\partial T / \partial n = 0$). Sistem juga memeriksa konektivitas graf (BFS) dan langsung menolak model bila ada komponen *unknown* terisolasi tanpa satu pun *anchor*.
5. **Interpolasi Bilinear & *Caching* Cerdas:** Saat pengguna menanyakan koordinat GPS acak (misal kawasan perbukitan Karanggayam `-7.5500, 109.6200`), titik tersebut diinterpolasi secara **bilinear** dari 4 simpul grid pengapit hasil solver (atau jatuh ke simpul valid terdekat `interp=nearest` di tepi batas). Solusi regional serta matriks $A, b$ di-*cache* ke `regional_solution_cache.npz` agar pencarian lokasi berulang berlangsung cepat.

---

## 🧮 Metode Numerik yang Digunakan

Aturan mutlak di `src/solvers/`: **100% ditulis sendiri**, ketiga solver menerima salinan matriks `A` dan vektor `b` yang identik (*pure input preservation*), serta hanya memakai operasi array/vektor dasar NumPy.

| Solver | Jenis | Strategi & Kriteria | Karakteristik Utama |
| :--- | :--- | :--- | :--- |
| **Eliminasi Gauss** (`gaussian.py`) | Langsung (*Direct*) | Eliminasi maju dengan *partial pivoting* baris + substitusi mundur; pivot $< 10^{-12} \to$ `ValueError("Matriks singular")` | **Metode utama/resmi** KELANA; tercepat pada sekali solve tunggal ($52\text{–}77\text{ ms}$ untuk $n=897$) dengan galat orde $10^{-14}$ |
| **LU Doolittle** (`lu_doolittle.py`) | Langsung (*Direct*) | Faktorisasi $PA = LU$ ($\text{diag}(L) = 1$) + substitusi maju $Ly = Pb$ & mundur $UT = y$; mencatat waktu faktorisasi & substitusi terpisah | Sangat efisien untuk banyak *snapshot* waktu dengan grid $A$ sama: pemakaian ulang faktor $L, U$ memangkas waktu solve hingga **~6,4× lebih cepat** |
| **Gauss-Seidel** (`gauss_seidel.py`) | Iteratif | Tebakan awal default nol; berhenti **hanya jika** galat relatif $< 10^{-6}$ **DAN** residual $\|Ax-b\|_\infty < 10^{-8}$; `max_iter = 100000` | Tidak pernah dipaksa konvergen (`converged=False` jika batas iterasi terlampaui); menonjolkan evolusi konvergensi iterasi pada grid *sparse* |

### Dua Konfigurasi Model
- **Model Kanonik ($N \times N$):** Domain persegi satuan dengan kondisi batas Dirichlet sintetis (mis. fungsi harmonik $T(x,y) = x^2 - y^2 + 28$) atau IDW pada seluruh tepi grid; dipakai untuk verifikasi ketelitian analitik dan analisis tren skala ($N = 3, 5, 7, 10, 15, 20, 30$).
- **Model Regional (Kebumen):** Domain poligon Kabupaten Kebumen pada UTM 49S dengan default sel $h = 1000\text{ m}$ dan uji sensitivitas pada $h = 4000, 2000, 1000\text{ m}$.

---

## 📊 Hasil & Output Program

Seluruh hasil di bawah ini bersumber langsung dari eksekusi nyata pada data **BMKG Kebumen (`459/460` desa)** dan batas **BIG (`26` kecamatan)** (`Run ID: 20261126-135552-all` & uji CLI lokasi terkini).

### 1. Visualisasi Peta Kontur Suhu & Grafik Performa Solver

| Peta Kontur Sebaran Suhu Regional (`h = 1000 m`) | Perbandingan Waktu, Galat & Kompleksitas Solver |
| :---: | :---: |
| ![Peta Kontur Suhu Kebumen](results/runs/20261126-135552-all/plots/kelana_contour.png) | ![Grafik Performa Solver](results/runs/20261126-135552-all/plots/performance_plots.png) |
| *Gradasi suhu dari pesisir selatan (~27 °C) ke perbukitan utara (~23 °C) pada 1.332 simpul domain.* | *Waktu eksekusi median (10× ulang setelah 1 warm-up), tren konvergensi, dan kompleksitas $O(n^3)$.* |

### 2. Ringkasan Output CLI Interaktif & Penelusuran Langkah Numerik

Saat menjalankan estimasi lokasi (misalnya titik tanpa stasiun di Kec. Karanggayam `--coord -7.5500,109.6200`), CLI KELANA menampilkan panel berbingkai rapi dari **`[TAHAP 1]`** hingga **`[TAHAP 4]`**:

```text
╭──────────────────────────────────────────────────────────────────────────────────────────────╮
│                   KELANA - LOCATION RESULT & LANGKAH PENYELESAIAN NUMERIK                    │
│            Kebumen Temperature Estimation System — 2D Steady-State Laplace Solver            │
├──────────────────────────────────────────────────────────────────────────────────────────────┤
│  Desa / Kecamatan     : Koordinat (-7.55000, 109.62000) / Karanggayam                        │
│  Wilayah Studi        : Kabupaten Kebumen, Jawa Tengah                                       │
│  Koordinat (Lat, Lon) : -7.550000, 109.620000  (UTM 49S: 347748.7 m, 9165208.9 m)            │
│  Waktu Prakiraan BMKG : 2026-11-28 14:00:00 WIB  |  Status: NON-STASIUN (ESTIMASI SPASIAL)   │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
  [TAHAP 1]  Diskritisasi Grid 44x52, Tabel Sudut Q11..Q22, Tetangga & Persamaan Lokal T[u*]
  [TAHAP 2A] Eliminasi Gauss     -> Langkah Eliminasi Maju, Matriks Segitiga U & Substitusi Mundur
  [TAHAP 2B] LU Doolittle        -> Faktorisasi PA=LU, Substitusi Maju L·y=P·b & Mundur U·T=y
  [TAHAP 2C] Iterasi Gauss-Seidel-> Tabel Perkembangan Iterasi Nyata dari Iter 0 s.d. KONVERGEN
  [TAHAP 3]  Pascapemrosesan     -> Interpolasi Bilinear 4 Sudut ke Koordinat Lokasi

╭── [TAHAP 4] HASIL AKHIR, GALAT, WAKTU & SELISIH ANTAR-METODE ───────────── [Ringkasan Final] ╮
│   Ringkasan Estimasi                                                                         │
│     Suhu Estimasi Resmi   : 25.01 °C  (Metode Utama: Eliminasi Gauss)                        │
│     Model & Interpolasi   : 2D Laplace Equation (regional) | bilinear                        │
│     Status Konvergensi    : [✓] SUCCESS (124 iterasi)                                        │
│                                                                                              │
│   Tabel Hasil Akhir Tiap Metode (Presisi Penuh 15 Desimal & Galat Persen Biasa)              │
│   ┌───────────────┬────────────────────┬─────────────────────┬───────────┬──────────┐        │
│   │    Metode     │  Hasil Akhir (°C)  │    Galat Rel (%)    │   Waktu   │   Ket.   │        │
│   ├───────────────┼────────────────────┼─────────────────────┼───────────┼──────────┤        │
│   │ Gauss (Utama) │ 25.007143538018486 │ 0.000000000000092 % │  52.98 ms │ Langsung │        │
│   │ LU Doolittle  │ 25.007143538018482 │  0.00000000000012 % │ 110.48 ms │ Langsung │        │
│   │ Gauss-Seidel  │ 25.007143537700877 │       0.000000094 % │ 111.51 ms │ 124 iter │        │
│   └───────────────┴────────────────────┴─────────────────────┴───────────┴──────────┘        │
│   PERBANDINGAN SELISIH HASIL AKHIR ANTAR-METODE                                              │
│   ┌─────────────────────────────────┬────────────────────────┬─────────────────────┐         │
│   │         Pasangan Metode         │ Selisih Suhu (Delta T) │ Selisih Relatif (%) │         │
│   ├─────────────────────────────────┼────────────────────────┼─────────────────────┤         │
│   │ 1. Gauss vs LU Doolittle        │  +0.000000000000004 °C │ 0.000000000000014 % │         │
│   │ 2. Gauss vs Gauss-Seidel        │  +0.000000000317609 °C │      0.0000000013 % │         │
│   │ 3. LU Doolittle vs Gauss-Seidel │  +0.000000000317605 °C │      0.0000000013 % │         │
│   └─────────────────────────────────┴────────────────────────┴─────────────────────┘         │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

> **Keunggulan UX:** Output hasil menggunakan **15 angka desimal penuh** agar perbedaan numerik riil hingga digit terakhir terlihat transparan, serta **notasi persen desimal biasa** (`0.000000094 %` alih-alih `9.4e-08 %`) agar mudah dibaca semua pengguna.

### 3. Metrik Benchmark & Validasi Nyata (`Run ID: 20261126-135552-all`)

<details>
<summary><b>Klik untuk melihat Tabel Benchmark Kanonik, Regional, LU Reuse & Validasi Leave-One-Out (452 Desa)</b></summary>

#### A. Kasus Dasar 1D (`demo1d`: $T_0=30^\circ\text{C}, T_4=26^\circ\text{C}, m=3 \to [29, 28, 27]$)
- **Eliminasi Gauss:** `Ea = 0.00e+00`, `R = 7.11e-15`, median `0.075 ms`.
- **LU Doolittle:** `Ea = 0.00e+00`, `R = 7.11e-15`, median `0.113 ms`.
- **Gauss-Seidel:** `Ea = 9.55e-09`, `R = 9.55e-09`, `32` iterasi, median `0.141 ms`.

#### B. Benchmark Skala Model Kanonik ($x^2 - y^2 + 28$)
| Grid $N \times N$ | Unknown $n$ | Gauss Median (ms) | LU Median (ms) | GS Median (ms) | Iterasi GS | $E_a$ Gauss / LU | $E_a$ GS |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3×3` | `1` | `0.016` | `0.063` | `0.050` | `2` | `0.00e+00` | `0.00e+00` |
| `5×5` | `9` | `0.240` | `0.290` | `0.299` | `34` | `1.07e-14 / 3.55e-15` | `3.06e-09` |
| `10×10` | `64` | `2.012` | `4.428` | `7.684` | `169` | `2.13e-14` | `3.61e-08` |
| `20×20` | `324` | `15.951` | `21.637` | `129.219` | `705` | `5.68e-14` | `1.80e-07` |
| `30×30` | `784` | `43.719` | `78.225` | `1174.087` | `1573` | `2.06e-13` | `4.24e-07` |

#### C. Model Regional Kebumen & Pemakaian Ulang LU (`2026-11-26 14:00 WIB`)
- **Cakupan Spasial (`h = 1000 m`):** `452` desa valid di-*snap* ke `435` simpul *anchor* (jarak snap maks `686.0 m`, `0` dibuang), menghasilkan `897` variabel *unknown*.
- **Distribusi Suhu Regional:** `Min = 23.00 °C` · `Rata-rata = 25.93 °C` · `Maks = 27.00 °C`.
- **Waktu Solve (`h = 1000 m`, `n = 897`):** Gauss **`77.23 ms`** · LU Doolittle **`113.45 ms`** · Gauss-Seidel **`132.95 ms`** (`110` iterasi, `Ea = 2.22e-08`).
- **Pemakaian Ulang Faktor LU:** Langkah `14:00` (faktorisasi + substitusi) **`107.45 ms`**, langkah `17:00` **`16.87 ms`** (**6,4×** lebih cepat), langkah `20:00` **`17.31 ms`** (**6,2×** lebih cepat).

#### D. Validasi *Leave-One-Out* pada 452 Desa Nyata Kebumen (`h = 1000 m`)
| Pendekatan Spasial | MAE | RMSE | Maks Galat | Bias |
| :--- | :---: | :---: | :---: | :---: |
| **Model Laplace 2D Regional (Gauss)** | `0.1301 °C` | **`0.2328 °C`** | `1.0001 °C` | **`+0.0056 °C`** |
| **Baseline IDW (`power=2, k=4`)** | `0.1152 °C` | `0.2392 °C` | `1.0000 °C` | `+0.0111 °C` |

</details>

---

## 💻 Instalasi & Cara Menjalankan

**Prasyarat:** **Python 3.10+** (diuji pada **Python 3.13.5**).

### 1. Kloning & Buat Virtual Environment

#### Windows (PowerShell)
```powershell
git clone <url-repositori> KELANA
cd KELANA
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
> *Tips PowerShell:* Jika muncul peringatan kebijakan eksekusi skrip (`ExecutionPolicy`), jalankan dulu perintah `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` lalu aktifkan kembali `.venv\Scripts\Activate.ps1` (atau gunakan Command Prompt dengan `.venv\Scripts\activate.bat`).

#### Linux / macOS
```bash
git clone <url-repositori> KELANA
cd KELANA
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Mode Menu Interaktif (Direkomendasikan)
Jalankan tanpa argumen untuk masuk ke dashboard interaktif:
```bash
python main.py
```
- Pilih **`[01]`–`[04]`** untuk menavigasi fitur, **`[0]`** kapan saja untuk kembali ke layar sebelumnya, **`[00]`** untuk keluar, atau tekan `Ctrl+C` untuk keluar bersih tanpa *traceback*.
- Saat memilih sumber data, tersedia pilihan **`[1]` Live BMKG API** (~8–10 menit karena kepatuhan *rate limit*) atau **`[2]` Snapshot Lokal** (instan & bekerja 100% *offline*).

### 3. Mode Subperintah CLI Langsung (Non-Interaktif)
```bash
python main.py --help                                       # Lihat seluruh opsi CLI
python main.py demo1d                                       # Kasus uji 1D [29, 28, 27]
python main.py fetch --offline --snapshot data/raw/bmkg_snapshot.json
python main.py process                                      # Olah JSON mentah ke CSV
python main.py map --cell-size 1000 --step now              # Peta kontur seluruh Kebumen
python main.py locate --village Semanding                   # Estimasi per nama desa / ADM4
python main.py locate --coord -7.5500,109.6200              # Estimasi koordinat GPS bebas
python main.py locate --district Gombong --distribution     # Sebaran & kontur kecamatan
python main.py compare --config regional --cell-size 1000   # Bandingkan 3 metode pada grid
python main.py benchmark                                    # Benchmark skala N, h & kekokohan
python main.py validate                                     # Validasi Leave-One-Out 452 desa
python main.py history [--show RUN_ID]                      # Lihat riwayat & detail arsip
python main.py all                                          # Pipeline lengkap end-to-end
```

### Opsi Umum & Kode Keluar (`Exit Codes`)
- **Opsi Umum:** `--time "YYYY-MM-DD HH:MM"`, `--step {now,+3h,+6h,+12h}`, `--source {live,snapshot}`, `--snapshot PATH`, `--cell-size M` (default `1000`), `--grid N` (`10`), `--method {gauss,lu,seidel,all}`, `--bc {synthetic,idw}`, `--tol` (`1e-6`), `--max-iter` (`100000`), `--repeats` (`10`), `--out DIR`, `--no-plot`, `--no-color`, `--verbose`.
- **Kode Keluar:** `0` Sukses · `1` Argumen/parameter salah · `2` Data kosong/tidak valid · `3` Kegagalan numerik (singular/tidak konvergen) · `4` Kesalahan jaringan BMKG · `5` Koordinat di luar batas poligon Kabupaten Kebumen.

---

## 📁 Struktur Repositori

```text
KELANA/
├── main.py                      # Entry point CLI, preprocessing argumen & subperintah
├── config.py                    # Konstanta global, proyeksi EPSG, solver & atribusi
├── requirements.txt             # Versi pustaka terkunci (NumPy, Pandas, GeoPandas, dll.)
├── PRD.md                       # Spesifikasi desain acuan versi 2.0 FINAL
├── data/
│   ├── raw/                     # Snapshot JSON BMKG (bmkg_snapshot.json)
│   ├── processed/               # temperature_data.csv & kebumen_villages.csv
│   └── geographic/              # kebumen_kecamatan.geojson (BIG) & kebumen_adm4.csv
├── src/
│   ├── solvers/                 # Implementasi 100% mandiri (base, gaussian, lu_doolittle, gauss_seidel)
│   ├── cli_theme.py             # Sistem desain panel, tabel Unicode, warna ANSI & format % awam
│   ├── cli_menu.py              # Antarmuka menu interaktif [01]-[04] & grid 3 kolom
│   ├── data_fetcher.py          # Akuisisi API BMKG (jeda >= 1.1s, retry backoff, manifest)
│   ├── data_processor.py        # Parsing JSON bertingkat, filter waktu & cek kualitas data
│   ├── coordinate_converter.py  # Transformasi WGS84 (EPSG:4326) <-> UTM 49S (EPSG:32749)
│   ├── grid_generator.py        # Grid seragam, masking poligon Kebumen, & index_map
│   ├── anchors.py               # Snapping desa BMKG ke simpul domain V & deteksi drop > 2h
│   ├── boundary_conditions.py   # Syarat batas kanonik (sintetis & IDW)
│   ├── laplace_model.py         # Pembentukan SPL 1D, 2D kanonik, 2D regional & cache sistem
│   ├── interpolation.py         # Interpolasi bilinear, fallback nearest, & IDW
│   ├── location_trace.py        # Pelacakan langkah nyata tiap solver untuk lokasi tertentu
│   ├── location_service.py      # Pencarian desa/koordinat/kecamatan & pemformatan hasil
│   ├── evaluation.py            # Metrik Ea, Er, R, timing median, benchmark & kekokohan
│   ├── validation.py            # Validasi Leave-One-Out (MAE/RMSE) vs baseline IDW
│   ├── visualization.py         # Rendering peta kontur 300 DPI & grafik performa
│   └── history.py               # Pencatatan run_id, history.csv, run_meta.json, & run_report.md
├── results/
│   ├── history.csv              # Log indeks seluruh eksekusi
│   ├── locations/               # Hasil CSV & peta kontur per pencarian lokasi
│   └── runs/<run_id>/           # Direktori terisolasi {csv, plots, reports}/ tiap run
├── docs/                        # IMPLEMENTATION_NOTES.md, DATA_TODO.md, PAPER_SUMMARY.md
└── tests/                       # 69 unit & regression tests + fixture offline SYNTHETIC
```

---

## 🧪 Pengujian Otomatis

Seluruh modul inti, tiga solver buatan sendiri, konversi koordinat, validasi *Leave-One-Out*, menu interaktif, dan kode keluar CLI diuji menggunakan `pytest`:

```bash
pytest -v
```
- **Status Terakhir:** `69 passed` (mencakup audit otomatis di `tests/test_regression.py` bahwa berkas di `src/solvers/` tidak menggunakan `numpy.linalg` ataupun `scipy.linalg`).
- Pengujian unit memanfaatkan fixture offline bertanda eksplisit `SYNTHETIC` di `tests/fixtures/` sehingga aman dijalankan tanpa jaringan.

---

## ⚠️ Pernyataan Ilmiah, Keterbatasan & Sumber Data (PRD Bagian 2.4)

1. **Prakiraan vs Pengukuran Langsung:** Data BMKG merupakan **data prakiraan cuaca**, bukan hasil pengukuran termometer aktual di lapangan; klaim penelitian ini adalah *estimasi spasial berdasarkan nilai prakiraan BMKG*.
2. **Model Tunak per Snapshot:** Persamaan Laplace memodelkan kondisi **tunak (*steady state*)**. Setiap waktu prakiraan diselesaikan sebagai skenario *snapshot* terpisah; KELANA bukan sistem prediksi waktu (*forecasting time-series*).
3. **Makna Validasi *Leave-One-Out*:** Karena nilai uji dan nilai acuan sama-sama berasal dari prakiraan BMKG, validasi *leave-one-out* menguji kemampuan model merekonstruksi nilai prakiraan yang disembunyikan, **bukan** kesesuaian terhadap suhu lapangan sebenarnya.
4. **Faktor Fisik Tidak Dimodelkan:** Model difusi termal 2D belum memperhitungkan elevasi/ketinggian topografi (*lapse rate*), tutupan lahan, vegetasi, maupun pengaruh angin laut secara dinamis.
5. **Parameter Cuaca Selain Suhu:** Informasi kelembapan, kecepatan/arah angin, curah hujan, dan tutupan awan ditampilkan apa adanya sebagai informasi pendukung dengan label *"Data BMKG, bukan hasil estimasi Laplace"*.

### Sumber Data & Atribusi
- **Data Cuaca:** Data Prakiraan Cuaca Terbuka BMKG (`https://api.bmkg.go.id/publik/prakiraan-cuaca`) — wajib mencantumkan *"Sumber data: BMKG (Data Prakiraan Cuaca Terbuka)"* serta mematuhi batas akses $\le 60$ permintaan/menit/IP. *Snapshot* lokal: `data/raw/bmkg_snapshot.json` (`fetched_at: 2026-11-26T13:40:58+07:00`, cakupan `459/460` desa/kelurahan Kebumen).
- **Data Geografis (`kebumen_adm4.csv` & `kebumen_kecamatan.geojson`):**
  - `kebumen_adm4.csv`: `460` desa/kelurahan (`449` desa, `11` kelurahan) pada `26` kecamatan (`33.05.01`–`33.05.26`).
  - `kebumen_kecamatan.geojson`: **Badan Informasi Geospasial (BIG), `BATAS_KECAMATAN_AR_2026`, Edisi Juni 2026, diakses 26 November 2026** melalui layanan ArcGIS REST resmi BIG (`data.go.id`, status: *Terbuka*; lihat [README_sumber_kebumen_kecamatan.txt](README_sumber_kebumen_kecamatan.txt) dan [docs/DATA_TODO.md](docs/DATA_TODO.md)).

---

<div align="center">
  <sub>Dikembangkan oleh <b>Kelompok 3 — S-1 Informatika 3B PSDKU Kebumen, Universitas Sebelas Maret</b> · Disusun sesuai spesifikasi <b>PRD v2.0 FINAL</b></sub>
</div>
