# KELANA — Kebumen Estimation across Locations: Analysis of Numerical Air-temperature

*Exploring Every Coordinate of Kebumen.*

Sistem Python CLI untuk mengestimasi sebaran suhu udara di Kabupaten Kebumen dari Data Prakiraan Cuaca Terbuka BMKG menggunakan persamaan Laplace 2D (metode beda hingga) yang diselesaikan oleh tiga solver numerik buatan sendiri: **Eliminasi Gauss** (utama), **LU Doolittle**, dan **Gauss-Seidel**.

> Sumber data: BMKG (Data Prakiraan Cuaca Terbuka).

## Instalasi Awal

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

## Pengujian
```bash
pytest
```

## Pernyataan Ilmiah & Keterbatasan (PRD Bagian 2.4)
1. **Prakiraan vs Pengukuran:** Data BMKG adalah data **prakiraan**, bukan pengukuran termometer lapangan. Klaim penelitian adalah *estimasi spasial berdasarkan nilai prakiraan BMKG*.
2. **Model Tunak per Snapshot:** Persamaan Laplace memodelkan keadaan tunak (*steady state*). Setiap waktu prakiraan diselesaikan sebagai skenario snapshot terpisah; KELANA bukan sistem prediksi deret waktu.
3. **Makna Validasi Leave-One-Out:** Karena nilai acuan dan pembanding sama-sama berasal dari prakiraan BMKG, validasi LOO mengukur kemampuan model merekonstruksi nilai prakiraan yang disembunyikan, **bukan** kesesuaian dengan suhu aktual lapangan.
4. **Faktor Fisik Tidak Dimodelkan:** Model tidak memperhitungkan ketinggian/elevasi, tutupan lahan, vegetasi, kedekatan laut, maupun topografi.

*Dokumentasi lengkap penggunaan menu interaktif, subperintah CLI, keluaran, dan lisensi data geografis akan dilengkapi pada tahap finalisasi (F10).*
