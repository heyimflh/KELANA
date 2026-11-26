# PRD — KELANA
## Kebumen Estimation across Locations: Analysis of Numerical Air-temperature

| Atribut | Isi |
|---|---|
| Nama produk | KELANA — Numerical Temperature Estimation System (Python CLI) |
| Slogan | *Exploring Every Coordinate of Kebumen.* |
| Mata kuliah | Metode Numerik — materi Sistem Persamaan Linear (SPL) |
| Kelas / Kelompok | 3B / Kelompok 3 |
| Berkas proposal | `B_3_SPL_1.pdf` (Tahap 1, Alternatif 1) |
| Anggota | Dwi Agus Maulana (L0325022), M. Fakhri Abdullah (L0325030), Nisa Rahmawati (L0325032), Alldita Putri Amelia (L0325037) |
| Dosen pengampu | Tara Afri Melandari, S.Mat., M.Mat. |
| Institusi | S-1 Informatika PSDKU Kebumen, FTIS, Universitas Sebelas Maret |
| **Versi dokumen** | **2.0 — FINAL (FIX)** |
| **Status** | **FINAL. Seluruh keputusan desain telah ditetapkan (Bagian 18). Dokumen ini adalah baseline implementasi; perubahan hanya melalui revisi bernomor versi.** |
| Tanggal | 26 November 2026 |

> **Konvensi.** **HARUS** = wajib (P0). **SEBAIKNYA** = diutamakan (P1). **DAPAT** = nilai tambah (P2). Label **[Proposal]** menandai butir yang bersumber dari `B_3_SPL_1.pdf`. Seluruh butir tanpa label adalah keputusan desain final.

---

## Daftar Isi

1. Ringkasan Eksekutif
2. Latar Belakang dan Masalah
3. Tujuan, Non-Tujuan, dan Indikator Keberhasilan
4. Pengguna dan Skenario Penggunaan
5. Ruang Lingkup dan Fase Pengembangan
6. Konsep Sistem dan Alur Kerja
7. Model Matematika
8. Kebutuhan Data
9. Kebutuhan Fungsional
10. Spesifikasi Solver
11. Evaluasi dan Pembandingan Metode
12. Validasi Estimasi Suhu
13. Spesifikasi CLI dan Pengalaman Pengguna
14. Spesifikasi Keluaran dan Riwayat
15. Arsitektur dan Struktur Proyek
16. Kebutuhan Non-Fungsional
17. Rencana Pengujian
18. Keputusan Final, Asumsi, dan Risiko
19. Rencana Kerja dan Milestone
20. Kriteria Penerimaan (Definition of Done)
21. Pemetaan ke Paper dan Presentasi
22. Lampiran

---

## 1. Ringkasan Eksekutif

KELANA adalah program **Python CLI** yang mengestimasi suhu udara pada titik-titik koordinat geografis di Kabupaten Kebumen yang tidak memiliki data suhu langsung. Data masukan berasal dari **Data Prakiraan Cuaca Terbuka BMKG** (suhu per desa/kelurahan, JSON). Sebaran suhu keadaan tunak (*steady state*) dimodelkan dengan **persamaan Laplace 2D** yang didiskretisasi dengan **metode beda hingga**, sehingga setiap titik yang belum diketahui menghasilkan satu persamaan linear dan seluruh titik membentuk SPL jarang (*sparse*):

```
A · T = b
```

SPL yang sama (matriks A dan vektor b identik) diselesaikan oleh tiga solver **yang ditulis sendiri**:

1. **Eliminasi Gauss** — metode utama (nilai resmi yang dilaporkan), dengan partial pivoting.
2. **LU Doolittle** — pembanding 1 (faktorisasi `PA = LU`).
3. **Gauss-Seidel** — pembanding 2 (iteratif, toleransi `1e-6`).

Hasilnya dievaluasi dari sisi **akurasi, galat relatif, residual, waktu komputasi, dan jumlah iterasi**, lalu divalidasi dengan **leave-one-out**.

KELANA menyediakan **dua fitur utama** untuk pengguna, dijalankan melalui **menu interaktif di terminal** (tanpa GUI):

| Fitur | Fungsi |
|---|---|
| **Regional Mapping** | Memetakan distribusi suhu seluruh Kabupaten Kebumen → tabel dan peta kontur. |
| **Location Search** | Mengestimasi suhu pada satu desa, koordinat, atau kecamatan tertentu. |

Dua fitur pendukung: **Method Analysis** (perbandingan tiga metode dan validasi) dan **Result History** (riwayat analisis). Pengguna tidak perlu memahami Eliminasi Gauss atau LU untuk melihat estimasi suhu; proses numerik berjalan di belakang layar.

**Penegasan.** KELANA bukan sekadar program yang menghitung suhu dengan tiga metode. KELANA adalah sistem estimasi suhu berbasis koordinat geografis yang memakai SPL sebagai mesin komputasi intinya. Nilai akademisnya terletak pada perjalanan **data geografis → model matematis → tiga solver → evaluasi kuantitatif**.

---

## 2. Latar Belakang dan Masalah

### 2.1 Latar belakang **[Proposal]**
- Stasiun pengamatan cuaca terbatas, sedangkan informasi suhu di titik lain dibutuhkan (pertanian, kesehatan masyarakat, energi).
- BMKG menyediakan data prakiraan cuaca terbuka untuk seluruh kelurahan/desa dalam format JSON, termasuk suhu udara (°C).
- Persamaan Laplace yang didiskretisasi dengan beda hingga adalah pendekatan baku di buku teks metode numerik (Chapra & Canale, 2015), termasuk penyelesaian dengan iterasi Gauss-Seidel.
- Ukuran SPL dapat diperbesar (grid 3×3 sampai 10×10 atau lebih) untuk menguji kapan metode iteratif lebih unggul daripada metode langsung.

### 2.2 Pernyataan masalah
Tidak semua titik geografis di Kabupaten Kebumen memiliki data suhu. Diperlukan cara sistematis, transparan secara matematis, dan dapat digunakan langsung oleh pengguna untuk memperkirakan suhu di titik-titik tersebut dari titik-titik BMKG yang tersedia.

### 2.3 Pertanyaan penelitian
1. Berapa estimasi suhu pada titik grid dan lokasi tertentu yang tidak memiliki data?
2. Bagaimana distribusi suhu antar-wilayah Kebumen?
3. Apakah ketiga metode SPL menghasilkan solusi yang konsisten?
4. Metode mana yang lebih efisien dan akurat untuk ukuran SPL yang berbeda, dan kapan eliminasi langsung, faktorisasi, atau iterasi lebih tepat?
5. Seberapa baik estimasi model pada validasi leave-one-out (MAE, RMSE)?

### 2.4 Pernyataan ilmiah yang wajib dimuat di paper
- Data BMKG adalah **prakiraan**, bukan pengukuran termometer. Klaim penelitian adalah *estimasi spasial berdasarkan nilai prakiraan BMKG*.
- Persamaan Laplace adalah model **tunak**. Setiap waktu prakiraan diselesaikan sebagai **skenario snapshot terpisah**; KELANA bukan sistem prediksi waktu.
- Karena acuan dan nilai pembanding sama-sama berasal dari prakiraan BMKG, validasi leave-one-out menguji kemampuan model merekonstruksi nilai prakiraan yang disembunyikan, **bukan** kesesuaian dengan suhu aktual lapangan.
- Model tidak memperhitungkan ketinggian, tutupan lahan, vegetasi, kedekatan laut, dan topografi.

---

## 3. Tujuan, Non-Tujuan, dan Indikator Keberhasilan

### 3.1 Tujuan
| ID | Tujuan |
|---|---|
| G1 | Pipeline end-to-end: ambil data BMKG → olah → grid → SPL → solve → evaluasi → validasi → keluaran. |
| G2 | Tiga solver ditulis sendiri; `numpy.linalg.solve` hanya sebagai acuan evaluasi. |
| G3 | Solver dan model terbukti benar lewat kasus uji bersolusi analitik (1D dan 2D harmonik). |
| G4 | Pembandingan tiga metode pada ukuran n yang membesar. |
| G5 | Peta suhu seluruh Kebumen dan estimasi suhu lokasi tertentu dari data BMKG nyata. |
| G6 | Validasi leave-one-out (MAE, RMSE) beserta pelaporan keterbatasan yang jujur. |
| G7 | Pengalaman penggunaan CLI yang terstruktur dengan menu interaktif dan riwayat hasil. |
| G8 | Repositori yang reproduksibel (snapshot data, parameter, versi library). |

### 3.2 Non-tujuan
- Bukan sistem prakiraan/prediksi cuaca; tidak ada ekstrapolasi waktu.
- Tidak ada GUI/web; tidak memakai React, Flask, Django, atau Streamlit.
- Tidak memodelkan ketinggian, tutupan lahan, vegetasi, jarak ke laut, atau topografi.
- Tidak ada geocoding alamat lengkap (nama jalan, nomor rumah, nama gedung) pada versi 2.0.
- Alternatif 2 (Leontief/BPS) tidak termasuk dalam dokumen ini.
- Tidak mengklaim hasil sebagai representasi sempurna suhu aktual.

### 3.3 Indikator keberhasilan
| ID | Indikator | Target |
|---|---|---|
| M1 | Selisih solusi solver terhadap `numpy.linalg.solve` | Gauss/LU: `‖x−x_ref‖∞ < 1e-9`; Gauss-Seidel: `< 1e-5` |
| M2 | Residual `‖Ax−b‖∞` | Gauss/LU `< 1e-9`; Gauss-Seidel `< 1e-8` |
| M3 | Kasus 1D (T₀=30, T₄=26, 3 interior) | `[29, 28, 27]` oleh ketiga solver |
| M4 | Kasus 2D harmonik (batas dari fungsi linear dan `x²−y²`) | Sama dengan solusi analitik hingga galat pembulatan |
| M5 | Ukuran grid kanonik yang dieksperimenkan | 3×3, 5×5, 7×7, 10×10 (wajib) + 15, 20, 30 (tren) |
| M6 | Gauss-Seidel konvergen pada seluruh grid uji | 100% sebelum `max_iterations` |
| M7 | Leave-one-out | MAE dan RMSE terhitung untuk seluruh titik BMKG valid |
| M8 | Reproduksibilitas | Menjalankan ulang dari snapshot yang sama menghasilkan CSV identik |
| M9 | Pengujian otomatis | Seluruh solver, model, interpolasi, dan layanan lokasi punya unit test lulus |
| M10 | Demo | Menu interaktif Regional Mapping dan Location Search berjalan end-to-end dari snapshot tanpa internet |

---

## 4. Pengguna dan Skenario Penggunaan

### 4.1 Pemangku kepentingan
| Peran | Kebutuhan |
|---|---|
| Mahasiswa pengembang (Kelompok 3) | Kode modular, mudah diuji dan dijelaskan di paper/presentasi. |
| Dosen pengampu | Bukti bahwa tiga metode benar-benar diimplementasikan, dibandingkan kuantitatif, dengan asumsi jelas. |
| Pengguna akhir (peneliti, mahasiswa, audiens demo) | Mengetahui suhu estimasi di Kebumen tanpa memahami detail numerik. |
| Penyedia data (BMKG) | Atribusi sumber dan kepatuhan batas akses 60 request/menit/IP. |

### 4.2 Tiga mode penggunaan
| Mode | Pengguna | Menu |
|---|---|---|
| Pengguna umum | Ingin melihat peta atau suhu lokasi tertentu | 01 dan 02 |
| Peneliti numerik | Ingin membandingkan metode dan validasi | 03 |
| Peninjau | Ingin melihat hasil sebelumnya | 04 |

### 4.3 Skenario 1 — Pemetaan seluruh Kebumen (fitur utama)
Pengguna memilih menu 01, sumber data (BMKG terbaru atau snapshot tersimpan), dan waktu prakiraan. KELANA otomatis: mengambil/membaca data → membersihkan dan memvalidasi → konversi koordinat ke meter → membentuk grid dan masking Kebumen → menyusun anchor dan matriks SPL → menjalankan tiga solver → mengevaluasi → membuat peta kontur dan CSV. Pengguna tidak memasukkan koordinat satu per satu karena seluruh data lokasi sudah disiapkan sistem.

### 4.4 Skenario 2 — Estimasi suhu lokasi tertentu
Tiga cara menentukan lokasi:

| Cara | Alur | Keterangan |
|---|---|---|
| Nama wilayah | Pilih kecamatan → pilih desa/kelurahan | Koordinat diambil dari basis data desa internal. |
| Koordinat | Masukkan latitude dan longitude | Divalidasi terhadap poligon batas Kebumen. |
| Kecamatan | Pilih kecamatan → pilih hasil | (1) suhu pada titik representatif, atau (2) distribusi suhu seluruh kecamatan. |

### 4.5 Skenario 3 — Perbandingan metode dan validasi
Pengguna menjalankan perbandingan Gauss, LU Doolittle, dan Gauss-Seidel pada ukuran grid tertentu, benchmark ukuran n, serta leave-one-out.

### 4.6 Skenario 4 — Riwayat
Pengguna melihat daftar analisis sebelumnya, membuka ringkasan dan lokasi berkas hasilnya tanpa menjalankan ulang seluruh proses.

### 4.7 Kebutuhan input lokasi
| Input | Contoh | Status |
|---|---|---|
| Nama desa/kecamatan | Semanding, Gombong | **Wajib** (prioritas utama) |
| Koordinat | `-7.6065, 109.5142` | **Wajib** (prioritas utama) |
| Alamat lengkap | Jalan, nomor, gedung | **Di luar lingkup v2.0** (membutuhkan geocoding eksternal, mis. OSM Nominatim, dan penanganan alamat ambigu) |

---

## 5. Ruang Lingkup dan Fase Pengembangan

### 5.1 Dalam lingkup
- Pengambilan dan snapshot data BMKG desa/kelurahan Kebumen.
- Pembersihan data, konversi WGS84 → UTM 49S.
- Grid persegi seragam dengan masking poligon Kebumen.
- Model Laplace 1D dan 2D (model kanonik dan model regional dengan anchor).
- Tiga solver buatan sendiri + acuan NumPy.
- Estimasi lokasi (nama, koordinat, kecamatan) dengan interpolasi bilinear.
- Evaluasi, benchmark, leave-one-out.
- Menu interaktif, subperintah non-interaktif, riwayat hasil.
- Keluaran CSV, PNG, JSON snapshot, laporan.
- Unit test dan dokumentasi.

### 5.2 Di luar lingkup
GUI/web, geocoding alamat, prediksi waktu, penanganan topografi, basis data server, Alternatif 2 (BPS).

### 5.3 Fase
| Fase | Nama | Isi | Target |
|---|---|---|---|
| F1 | Fondasi solver | Gauss, LU Doolittle, Gauss-Seidel + uji matriks contoh | 3 solver benar |
| F2 | Laplace 1D | Tridiagonal otomatis (Gombong → Purworejo sebagai ilustrasi) | Estimasi 1D benar |
| F3 | Laplace 2D kanonik | Index mapping, titik batas/unknown, A dan b untuk grid 3–10 | SPL 2D terbentuk |
| F4 | Data BMKG | ADM4 Kebumen, fetch, parse, snapshot, basis data desa | Data nyata masuk |
| F5 | Geografis dan model regional | UTM, grid, masking, anchor, graph-Laplacian | Peta Kebumen |
| F6 | Eksperimen metode | Perbandingan lengkap + benchmark | Tabel dan grafik |
| F7 | Validasi | Leave-one-out, baseline IDW | MAE dan RMSE |
| F8 | Location Search | Nama/koordinat/kecamatan, interpolasi bilinear | Estimasi lokasi |
| F9 | CLI interaktif dan riwayat | Menu, subperintah, history | UX lengkap |
| F10 | Finalisasi | Kontur, laporan, README, demo, paper | Siap kumpul |

Prinsip urutan: F1–F3 tidak bergantung data BMKG dan dikerjakan lebih dahulu; pengolahan data geografis dan penyelesaian matematis tidak dikerjakan serentak dari awal.

---

## 6. Konsep Sistem dan Alur Kerja

### 6.1 Alur komputasi
```
[01 DATA ACQUISITION]  Ambil JSON prakiraan BMKG per ADM4 → data/raw/
        ↓
[02 DATA PROCESSING]   Ekstrak desa, lat, lon, waktu, suhu → CSV bersih
        ↓
[03 SPATIAL GRID]      Proyeksi UTM 49S → grid seragam → masking poligon Kebumen
        ↓
[04 ANCHORS & SYSTEM]  Titik BMKG → anchor (nilai diketahui) → bentuk A dan b
        ↓
[05 NUMERICAL SOLVE]   Gauss (utama) | LU Doolittle | Gauss-Seidel  ← A,b identik
        ↓
[06 EVALUATION]        Galat, residual, waktu, iterasi, leave-one-out
        ↓
[07 POST-PROCESSING]   Interpolasi bilinear untuk lokasi; agregasi per kecamatan
        ↓
[08 OUTPUT]            Tabel, kontur PNG, CSV, laporan, riwayat
```

### 6.2 Alur pengguna
```
python main.py
   └─ MAIN MENU
        ├─ 01 Regional Mapping ──► sumber data ► waktu ► proses otomatis ► peta + tabel
        ├─ 02 Location Search  ──► nama | koordinat | kecamatan ► estimasi + 3 metode
        ├─ 03 Method Analysis  ──► perbandingan | benchmark | validasi
        ├─ 04 Result History   ──► daftar ► detail ► lokasi berkas
        └─ 00 Keluar
```

### 6.3 Prinsip desain
1. **A dan b yang sama** diberikan (sebagai salinan) ke ketiga solver.
2. **Pemisahan tanggung jawab**: pengambilan data, SPL, solver, evaluasi, layanan lokasi, tampilan menu, dan visualisasi berada di modul terpisah; `main.py` dan menu tanpa logika numerik.
3. **Offline-first**: setelah `fetch`, seluruh perhitungan memakai snapshot lokal.
4. **Satu skenario = satu waktu prakiraan**; waktu berbeda tidak dicampur.
5. **Interpolasi bilinear adalah pascapemrosesan**; distribusi suhu tetap dibentuk oleh model Laplace dan tiga solver.
6. **Reproduksibel**: snapshot, parameter, dan versi library tercatat di setiap hasil.

---

## 7. Model Matematika

### 7.1 Persamaan Laplace (keadaan tunak) **[Proposal]**
```
∂²T/∂x² + ∂²T/∂y² = 0
```
`T` = suhu udara (°C); `x, y` = koordinat dalam **meter** (UTM 49S), bukan derajat. Latitude dan longitude bukan satuan jarak seragam, sehingga konversi ke meter wajib sebelum grid dibuat.

### 7.2 Diskretisasi beda hingga **[Proposal]**
Untuk jarak grid seragam `h` (hx = hy = h):
```
4·T(i,j) − T(i+1,j) − T(i-1,j) − T(i,j+1) − T(i,j-1) = 0
⇔  T(i,j) = ( T(i+1,j) + T(i-1,j) + T(i,j+1) + T(i,j-1) ) / 4
```
Suhu titik unknown = rata-rata suhu empat tetangganya. Contoh: U=30, S=28, T=29, B=31 → `29,5 °C`.

Keputusan final: grid memakai `hx = hy = h`. Bentuk berbobot untuk `hx ≠ hy`: `(2/hx² + 2/hy²)T − (T(i±1,j))/hx² − (T(i,j±1))/hy² = 0` dicatat sebagai pengembangan di luar baseline.

### 7.3 Dua konfigurasi model (keputusan final)

KELANA memakai **satu persamaan Laplace** dengan **dua konfigurasi kondisi batas**:

| Konfigurasi | Penggunaan | Kondisi batas |
|---|---|---|
| **Kanonik** (`canonical`) | Verifikasi solver, uji 1D/2D, benchmark ukuran n, perbandingan dengan proposal | Seluruh tepi grid persegi `N×N` = Dirichlet. Nilai tepi: sintetis (konstan/linear/harmonik) atau hasil IDW dari titik BMKG. Interior = unknown. |
| **Regional** (`regional`) | **Peta Kebumen, Location Search, validasi** | Titik BMKG yang tersebar (termasuk di interior) menjadi **anchor Dirichlet**. Tepi domain poligon memakai kondisi **fluks nol** (Neumann). |

**Mengapa dua konfigurasi.** Data BMKG tersebar di seluruh desa, bukan hanya di tepi grid, sehingga semua titik desa tidak boleh diperlakukan sebagai batas luar. Konfigurasi regional memperlakukan titik-titik itu sebagai kendala Dirichlet interior dan menyelesaikan nilai di titik lainnya. Konfigurasi kanonik tetap setia pada bentuk proposal (tepi diketahui, diagonal 4) sehingga solver dapat diuji dan dibandingkan secara bersih.

### 7.4 Model regional — rumusan lengkap
1. **Domain** `V` = simpul grid yang pusatnya berada di dalam poligon Kebumen (uji *point-in-polygon*).
2. **Anchor** `K ⊂ V` = simpul yang menerima nilai BMKG:
   - Setiap desa BMKG di-*snap* ke simpul `V` terdekat; jarak snap dicatat.
   - Desa dengan jarak snap > `2h` dibuang dan dilaporkan.
   - Beberapa desa pada simpul yang sama → nilai anchor = **rata-rata aritmetika** suhu desa-desa tersebut.
3. **Unknown** `U = V \ K`.
4. Untuk tiap `u ∈ U` dengan `d_u` = jumlah tetangga 4-arah yang berada di `V`:
```
d_u · T_u − Σ_{v ∈ U, v~u} T_v = Σ_{k ∈ K, k~u} T_k
```
   Tetangga di luar `V` tidak muncul (fluks nol di tepi domain). Untuk simpul interior yang seluruh empat tetangganya ada, persamaan identik dengan bentuk proposal (`d_u = 4`).
5. Matriks `A` adalah submatriks Laplacian graf pada himpunan `U`. Diagonal `a_uu = d_u ∈ {1,…,4}`, luar diagonal `−1` untuk pasangan tetangga unknown, `b` berisi kontribusi anchor.
6. **Syarat keterbacaan model:** setiap komponen terhubung dari `U` HARUS bersebelahan dengan minimal satu anchor. Bila tidak, model ditolak dengan pesan galat yang menyebut simpul bermasalah (FR-BC-04).

**Sifat matriks (dasar konvergensi Gauss-Seidel):** `A` simetris, diagonal positif, luar diagonal ≤ 0, **dominan diagonal lemah** (strict pada baris yang bersebelahan dengan anchor) dan *irreducible* per komponen, sehingga `A` **simetris positif definit** dan Gauss-Seidel konvergen. Catatan untuk paper: proposal menyebut matriks "dominan diagonal"; secara tepat, baris dengan empat tetangga unknown hanya dominan diagonal lemah, sehingga argumen konvergensi dilandaskan pada sifat irreducibly diagonally dominant dan SPD.

### 7.5 Model kanonik 2D
Grid `N × N` dengan seluruh tepi diketahui menghasilkan `n = (N−2)²` unknown:

| Grid | Titik total | Unknown (n) | Ukuran A |
|---|---|---|---|
| 3 × 3 | 9 | 1 | 1×1 |
| 5 × 5 | 25 | 9 | 9×9 |
| 7 × 7 | 49 | 25 | 25×25 |
| 10 × 10 | 100 | 64 | 64×64 |
| 15 × 15 | 225 | 169 | 169×169 |
| 20 × 20 | 400 | 324 | 324×324 |
| 30 × 30 | 900 | 784 | 784×784 |

Untuk analisis kompleksitas, **n = jumlah unknown**, bukan jumlah titik grid. Contoh pola A untuk 5×5 (9 unknown): diagonal `4`, luar diagonal `−1` untuk tetangga unknown, selainnya `0`, penomoran *row-major*.

### 7.6 Kasus 1D (fondasi dan uji) **[Proposal]**
Dua titik batas dan `m` titik interior. Untuk `m = 3`, `T₀ = 30`, `T₄ = 26`:
```
[ 2 -1  0 ] [T1]   [30]
[-1  2 -1 ] [T2] = [ 0]     →  T = [29, 28, 27]
[ 0 -1  2 ] [T3]   [26]
```
Ilustrasi geografis: garis Gombong → Purworejo (titik final ditetapkan setelah kode ADM4 dan koordinat dipastikan di BMKG).

### 7.7 Index mapping
Setiap unknown mendapat indeks unik `k`. Sistem menyimpan pemetaan dua arah:
```
index_map[(i, j)] → k       inverse_map[k] → (i, j)
```
Dipakai untuk mengembalikan vektor solusi ke grid, ke koordinat meter, dan ke lat/lon.

### 7.8 Interpolasi bilinear (pascapemrosesan)
Untuk titik `(x, y)` di dalam sel grid dengan sudut `T00` (kiri bawah), `T10` (kanan bawah), `T01` (kiri atas), `T11` (kanan atas), posisi relatif `u, v ∈ [0,1]`:
```
T(u,v) = (1−u)(1−v)·T00 + u(1−v)·T10 + (1−u)v·T01 + u·v·T11
u = (x − x_i)/h ,   v = (y − y_j)/h
```
Aturan:
- Dipakai bila keempat sudut berada di domain `V` dan bernilai (anchor atau hasil solve).
- Bila ada sudut di luar domain (dekat tepi), jatuh ke **simpul valid terdekat** dan hasil ditandai `interp=nearest`.
- Interpolasi bilinear **bukan** pengganti model: nilai simpul tetap berasal dari penyelesaian SPL.

### 7.9 Asumsi dan batasan
1. Model tunak; setiap waktu prakiraan = satu skenario.
2. Hasil bergantung pada anchor/kondisi batas.
3. Efek ketinggian, lahan, vegetasi, laut, dan topografi tidak dimodelkan.
4. Peta kontur adalah visualisasi model, bukan pengukuran atmosfer.
5. KELANA hanya mengestimasi **temperatur udara** dengan SPL; parameter cuaca lain (kelembapan, angin, curah hujan, awan) hanya ditampilkan apa adanya dari BMKG dan **tidak** diberi label hasil estimasi Laplace.

---

## 8. Kebutuhan Data

### 8.1 Sumber data
| Sumber | Peran | Format | Catatan |
|---|---|---|---|
| Data Prakiraan Cuaca Terbuka BMKG (`https://api.bmkg.go.id/publik/prakiraan-cuaca?adm4={kode}`) **[Proposal]** | Utama | JSON | Suhu °C, 3 hari, interval 3 jam, per desa/kelurahan, diperbarui 2×/hari; batas 60 request/menit/IP; BMKG wajib dicantumkan. |
| OpenWeatherMap API **[Proposal]** | Cadangan | JSON | API key gratis via variabel lingkungan; dipakai hanya bila BMKG tidak dapat diakses saat `fetch`. |
| Batas kecamatan Kebumen | Masking, kecamatan, poligon kabupaten | GeoJSON | `kebumen_kecamatan.geojson`; **batas kabupaten diperoleh dengan men-*dissolve* seluruh kecamatan**. Sumber resmi (BIG/Kemendagri atau setara) dan lisensinya dicatat di README. |
| Daftar ADM4 | Input fetch | CSV | `kebumen_adm4.csv`, kode berawalan `33.05` (diverifikasi terhadap sumber resmi pada F4). |

### 8.2 Struktur JSON BMKG
```json
{
  "lokasi": { "adm4": "...", "provinsi": "...", "kotkab": "...", "kecamatan": "...",
              "desa": "...", "lon": 109.xxx, "lat": -7.xxx, "timezone": "Asia/Jakarta" },
  "data": [ { "lokasi": {}, "cuaca": [ [ { "local_datetime": "...", "t": 30, "analysis_date": "..." } ] ] } ]
}
```
| Key | Kegunaan |
|---|---|
| `lokasi.desa`, `lokasi.kecamatan`, `lokasi.kotkab` | Identitas wilayah |
| `lokasi.lat`, `lokasi.lon` | Koordinat titik |
| `local_datetime` | Waktu prakiraan lokal (kunci skenario) |
| `t` | Suhu udara (°C) — **satu-satunya variabel yang dimodelkan** |
| `analysis_date` | Waktu produksi prakiraan |

Parameter tambahan yang disediakan BMKG (kelembapan, kecepatan/arah angin, curah hujan, tutupan awan, deskripsi cuaca) diambil bila ada, disimpan pada kolom terpisah berawalan `bmkg_`, dan hanya ditampilkan sebagai informasi tambahan. Nama field dikonfirmasi dari respons nyata pada F4; struktur bersarang `data → cuaca → list → item` HARUS diverifikasi pada respons nyata.

### 8.3 Basis data internal
| Berkas | Isi | Dibuat oleh |
|---|---|---|
| `data/geographic/kebumen_adm4.csv` | `adm4, desa, kecamatan, tipe` (daftar masukan) | Anggota (F4) |
| `data/processed/kebumen_villages.csv` | `adm4, desa, kecamatan, tipe, latitude, longitude, easting_m, northing_m` | `process` (koordinat berasal dari `lokasi.lat/lon` BMKG) |
| `data/geographic/kebumen_kecamatan.geojson` | Poligon kecamatan | Anggota (F5) |
| `data/processed/temperature_data.csv` | Data suhu per desa per waktu | `process` |

Menu Location Search membaca `kebumen_villages.csv`; pengguna tidak perlu mengetahui latitude/longitude.

### 8.4 Skema `temperature_data.csv`
| Kolom | Tipe | Keterangan |
|---|---|---|
| `adm4`, `desa`, `kecamatan` | string | Identitas |
| `latitude`, `longitude` | float | WGS84 |
| `easting_m`, `northing_m` | float | UTM 49S (EPSG:32749) |
| `local_datetime` | datetime | Waktu prakiraan lokal (WIB) |
| `temperature_c` | float | Suhu (°C) |
| `bmkg_humidity`, `bmkg_wind_speed`, `bmkg_wind_dir`, `bmkg_rain`, `bmkg_cloud`, `bmkg_weather_desc` | opsional | Informasi tambahan BMKG |
| `analysis_date` | datetime | Waktu produksi prakiraan |
| `fetched_at` | datetime | Waktu pengambilan oleh KELANA |

### 8.5 Aturan kualitas data
- Suhu numerik dan dalam rentang 15–40 °C; di luar itu ditandai, dikecualikan dari model, dan dilaporkan.
- Koordinat berada di sekitar Kebumen (bounding box + toleransi) dan idealnya di dalam poligon; di luar itu ditandai.
- Duplikat ADM4 dibuang (simpan yang terbaru).
- Satu skenario memakai satu `local_datetime` yang sama untuk seluruh titik; titik tanpa data pada waktu itu dikecualikan dan dilaporkan.
- Kegagalan request dicatat di log dan tidak menghentikan seluruh proses.

### 8.6 Snapshot dan atribusi
- Respons mentah disimpan di `data/raw/` (`bmkg_{adm4}_{timestamp}.json`) beserta manifest `bmkg_snapshot.json` yang memuat `fetched_at`, jumlah sukses/gagal, dan daftar ADM4 gagal.
- Snapshot dikomit ke repositori agar hasil dapat direproduksi **[Proposal]**.
- Seluruh keluaran dan peta mencantumkan: *"Sumber data: BMKG (Data Prakiraan Cuaca Terbuka)."*
- Pengambilan data memakai pembatasan laju: jeda ≥ 1,1 detik antar-request, tanpa request paralel; seluruh desa dan kelurahan Kebumen (sekitar 460 titik, dihitung dari daftar ADM4 final) selesai dalam kurang lebih sembilan menit.

---

## 9. Kebutuhan Fungsional

### 9.1 Akuisisi data (DATA)
| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-DATA-01 | Membaca daftar ADM4 dari `kebumen_adm4.csv`. | P0 |
| FR-DATA-02 | Mengambil JSON BMKG per ADM4 via `requests` dengan `timeout`. | P0 |
| FR-DATA-03 | Membatasi laju (≤ 60/menit; jeda ≥ 1,1 s) dan retry terbatas dengan backoff. | P0 |
| FR-DATA-04 | Menyimpan respons mentah dan manifest snapshot. | P0 |
| FR-DATA-05 | Mengekstrak lokasi, koordinat, waktu, suhu (dan parameter `bmkg_*` bila ada) ke tabel bersih. | P0 |
| FR-DATA-06 | Memvalidasi suhu, koordinat, duplikasi, dan konsistensi waktu (8.5). | P0 |
| FR-DATA-07 | Berjalan dari snapshot tanpa internet. | P0 |
| FR-DATA-08 | Menyediakan daftar waktu prakiraan yang tersedia dan jumlah titik valid per waktu. | P0 |
| FR-DATA-09 | Membangun `kebumen_villages.csv` dari hasil `process`. | P0 |
| FR-DATA-10 | Cadangan OpenWeatherMap bila BMKG gagal total. | P2 |

### 9.2 Koordinat dan grid (GRID)
| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-GRID-01 | Konversi lat/lon ↔ UTM 49S dengan `pyproj` (`always_xy=True`). | P0 |
| FR-GRID-02 | Grid persegi seragam; model kanonik `N×N`, regional `h` meter (default **1000 m**, dapat diatur `--cell-size`). | P0 |
| FR-GRID-03 | Menyimpan koordinat meter dan lat/lon balik tiap simpul. | P0 |
| FR-GRID-04 | Status simpul: `ANCHOR`, `BOUNDARY` (kanonik), `UNKNOWN`, `OUTSIDE`. | P0 |
| FR-GRID-05 | Masking terhadap poligon kabupaten (GeoPandas + Shapely) pada model regional. | P0 |
| FR-GRID-06 | Grid sintetis persegi penuh tanpa masking untuk model kanonik. | P0 |

### 9.3 Anchor dan kondisi batas (BC)
| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-BC-01 | Model regional: snap desa BMKG ke simpul domain terdekat, rata-ratakan bila bertumpuk, buang bila jarak snap > 2h, laporkan seluruhnya. | P0 |
| FR-BC-02 | Model kanonik: nilai tepi dari fungsi sintetis atau IDW (`power = 2`, `k = 4`) dari titik BMKG; parameter dicatat di laporan. | P0 |
| FR-BC-03 | Menolak model bila ada komponen unknown tanpa anchor (matriks singular) dengan pesan galat jelas. | P0 |
| FR-BC-04 | Mencatat jumlah anchor, jumlah unknown, rasio anchor/unknown, dan statistik jarak snap. | P0 |

### 9.4 Pembentukan SPL (MODEL)
| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-MODEL-01 | `build_linear_system_1d(T_left, T_right, m)` menghasilkan A tridiagonal dan b. | P0 |
| FR-MODEL-02 | `build_canonical_system(grid, boundary)` menghasilkan `A, b, index_map` (diagonal 4). | P0 |
| FR-MODEL-03 | `build_regional_system(grid, anchors)` menghasilkan `A, b, index_map` (7.4). | P0 |
| FR-MODEL-04 | Pemetaan balik solusi `x` → grid `T(i,j)` → tabel koordinat (UTM dan lat/lon). | P0 |
| FR-MODEL-05 | Diagnostik matriks: simetri, diagonal positif, dominansi diagonal, konektivitas komponen. | P0 |
| FR-MODEL-06 | Ketiga solver menerima salinan A dan b yang sama. | P0 |
| FR-MODEL-07 | Matriks A regional dipakai ulang (LU) untuk banyak skenario waktu bila himpunan anchor sama dan hanya b yang berubah. | P1 |

### 9.5 Solver (SOLV)
| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-SOLV-01 | Eliminasi Gauss dengan partial pivoting, ditulis sendiri. | P0 |
| FR-SOLV-02 | LU Doolittle dengan pivoting (`PA = LU`), substitusi maju dan mundur, ditulis sendiri. | P0 |
| FR-SOLV-03 | Gauss-Seidel dengan kriteria berhenti galat relatif dan residual, ditulis sendiri. | P0 |
| FR-SOLV-04 | Antarmuka hasil seragam (`SolverResult`). | P0 |
| FR-SOLV-05 | `numpy.linalg.solve` hanya sebagai acuan evaluasi. | P0 |
| FR-SOLV-06 | LU mendukung beberapa vektor b dengan memakai ulang L dan U. | P1 |

### 9.6 Evaluasi dan validasi (EVAL, VAL)
| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-EVAL-01 | Menghitung `Ea`, `Er`, `R` tiap metode terhadap acuan (Bagian 11). | P0 |
| FR-EVAL-02 | Mengukur waktu hanya pada proses solve (`perf_counter`), median dari ≥ 10 pengulangan setelah warm-up. | P0 |
| FR-EVAL-03 | Mencatat iterasi dan status konvergensi Gauss-Seidel. | P0 |
| FR-EVAL-04 | Benchmark ukuran grid kanonik dan regional; hasil ke `method_comparison.csv`. | P0 |
| FR-EVAL-05 | Memisahkan waktu faktorisasi vs substitusi pada LU. | P1 |
| FR-EVAL-06 | Selisih antar-metode (Gauss–LU, Gauss–GS, LU–GS). | P1 |
| FR-VAL-01 | Leave-one-out pada model regional; MAE dan RMSE. | P0 |
| FR-VAL-02 | `validation_report.csv` (suhu asli, estimasi, galat per titik). | P0 |
| FR-VAL-03 | Baseline IDW pada titik yang sama untuk menunjukkan nilai tambah Laplace. | P1 |

### 9.7 Layanan lokasi (LOC)
| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-LOC-01 | Pilih lokasi berdasarkan kecamatan → desa/kelurahan dari `kebumen_villages.csv`; tampilkan konfirmasi (Y/N). | P0 |
| FR-LOC-02 | Input koordinat: validasi format (latitude −90..90, longitude −180..180, desimal; koma desimal diterima), konversi ke UTM, dan **uji *point-in-polygon* terhadap poligon Kebumen**. Koordinat valid tetapi di luar Kebumen ditolak dengan pesan jelas. | P0 |
| FR-LOC-03 | Input kecamatan dengan dua keluaran: (1) titik representatif, (2) distribusi suhu seluruh kecamatan. | P0 |
| FR-LOC-04 | Titik representatif kecamatan = **rata-rata koordinat desa-desa dalam kecamatan itu** (pendekatan pusat permukiman); jika titik tersebut jatuh di luar poligon kecamatan, dipakai `representative_point()` poligon. Centroid geometris murni tidak dipakai karena belum tentu berada di permukiman. | P0 |
| FR-LOC-05 | Distribusi kecamatan: simpul domain dalam poligon kecamatan → tabel, statistik (min, rata-rata, maks) dan kontur kecamatan. | P0 |
| FR-LOC-06 | Estimasi suhu titik memakai **interpolasi bilinear** (7.8) dari grid solusi Gauss; nilai LU dan Gauss-Seidel pada titik yang sama ditampilkan untuk perbandingan. | P0 |
| FR-LOC-07 | Untuk desa yang merupakan titik data BMKG, tampilkan **suhu prakiraan BMKG (anchor)** dan **estimasi model** secara terpisah dengan label jelas. | P0 |
| FR-LOC-08 | Memakai ulang hasil regional tersimpan bila skenario dan snapshot sama; bila tidak ada, menjalankan model otomatis. | P0 |
| FR-LOC-09 | Menampilkan informasi cuaca tambahan BMKG (bila tersedia) dengan label *"Data BMKG, bukan hasil estimasi Laplace"*. | P1 |
| FR-LOC-10 | Menyimpan hasil ke `results/locations/{slug}_result.csv`. | P0 |

### 9.8 Keluaran (OUT)
| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-OUT-01 | `temperature_results.csv` (suhu tiap simpul). | P0 |
| FR-OUT-02 | `kelana_contour.png` (kontur, colorbar °C, sumbu, judul, waktu skenario). | P0 |
| FR-OUT-03 | Peta menampilkan batas Kebumen, titik anchor BMKG, dan titik estimasi dengan marker berbeda. | P0 |
| FR-OUT-04 | `method_comparison.csv` dan tabel ringkas di terminal. | P0 |
| FR-OUT-05 | Grafik waktu vs n, iterasi vs n, galat vs n. | P0 |
| FR-OUT-06 | Atribusi BMKG dan waktu skenario pada setiap peta/laporan. | P0 |
| FR-OUT-07 | Simpul `OUTSIDE` dimasker pada gambar. | P0 |

### 9.9 Menu dan riwayat (UI, HIS)
| ID | Kebutuhan | Prioritas |
|---|---|---|
| FR-UI-01 | `python main.py` tanpa argumen membuka **menu utama interaktif** (13.2). | P0 |
| FR-UI-02 | Semua fitur juga tersedia sebagai subperintah non-interaktif (13.4). | P0 |
| FR-UI-03 | Setiap layar punya opsi kembali `[0]`; Ctrl+C keluar dengan bersih tanpa traceback. | P0 |
| FR-UI-04 | Validasi input pengguna dengan pengulangan prompt dan pesan galat jelas. | P0 |
| FR-UI-05 | Menampilkan progres tahapan proses otomatis (8 langkah, 4.3). | P0 |
| FR-HIS-01 | Setiap eksekusi analisis mendapat `run_id` (`YYYYMMDD-HHMMSS-<jenis>`) dan folder hasil sendiri. | P0 |
| FR-HIS-02 | `results/history.csv` mencatat `run_id, jenis, waktu_eksekusi, waktu_skenario, parameter, snapshot, ringkasan, lokasi_berkas`. | P0 |
| FR-HIS-03 | Menu 04 menampilkan daftar, detail, dan lokasi berkas hasil tanpa menjalankan ulang. | P0 |
| FR-HIS-04 | Hasil lokasi tersimpan dapat dibuka ulang dari riwayat. | P1 |

---

## 10. Spesifikasi Solver

### 10.1 Kontrak umum
```python
@dataclass
class SolverResult:
    x: np.ndarray
    method: str              # "gauss" | "lu" | "gauss_seidel"
    time_s: float
    iterations: int | None   # hanya Gauss-Seidel
    converged: bool
    residual_inf: float      # ||Ax-b||_inf
    meta: dict               # waktu faktorisasi/substitusi, jumlah pivot, dsb.
```
- `A`, `b` disalin (`np.array(..., dtype=float).copy()`); data asli tidak berubah.
- Error informatif untuk matriks singular atau tidak konvergen.
- NumPy dipakai untuk array dan operasi elemen dasar. **Dilarang** dipakai di dalam solver: `np.linalg.solve`, `np.linalg.inv`, `scipy.linalg.lu`, dan fungsi sejenis.

### 10.2 Eliminasi Gauss (metode utama) **[Proposal]**
1. Eliminasi maju ke segitiga atas dengan *partial pivoting* (baris dengan |elemen| terbesar pada kolom k).
2. `|pivot| < 1e-12` → `ValueError("Matriks singular")`.
3. Substitusi mundur.
- Biaya ≈ n³/3. Nilai Gauss adalah **nilai resmi** yang dilaporkan di peta dan hasil lokasi; LU dan Gauss-Seidel sebagai pembanding.

### 10.3 LU Doolittle (pembanding 1) **[Proposal]**
- `A = LU`, L segitiga bawah **berdiagonal 1**, U segitiga atas; dengan pivoting `PA = LU`.
- `Ly = Pb` (substitusi maju), `Ux = y` (substitusi mundur).
- Fungsi: `lu_decomposition(A)`, `forward_substitution(L, b)`, `backward_substitution(U, y)`, `lu_doolittle(A, b)`.
- Biaya ≈ n³/3 faktorisasi + n² per vektor b; waktu faktorisasi dan substitusi dicatat terpisah di `meta`.

### 10.4 Gauss-Seidel (pembanding 2) **[Proposal]**
```
x_i^(k+1) = (1/a_ii) · ( b_i − Σ_{j<i} a_ij·x_j^(k+1) − Σ_{j>i} a_ij·x_j^(k) )
```
- Tebakan awal default `x⁽⁰⁾ = 0`; variasi tebakan awal (nol vs rata-rata anchor) diuji pada eksperimen kekokohan.
- Galat relatif: `e_r = ‖x^(k+1) − x^(k)‖∞ / max(‖x^(k+1)‖∞, 1e-12)`.
- Residual: `r = ‖Ax − b‖∞`.
- **Berhenti** bila `e_r < 1e-6` **[Proposal]** dan `r < 1e-8` (parameter tambahan yang didokumentasikan di paper).
- `max_iterations = 100000`; bila terlampaui → `converged=False` dan dilaporkan, hasil tidak dipaksakan.
- Pemeriksaan awal: diagonal tidak nol dan diagnostik dominansi diagonal.
- Biaya ≈ n² per iterasi (matriks dense); sebanding dengan jumlah elemen nonzero pada representasi sparse.

### 10.5 Ringkasan teoretis **[Proposal]**
| Aspek | Gauss | LU Doolittle | Gauss-Seidel |
|---|---|---|---|
| Jenis | Langsung (eliminasi) | Langsung (faktorisasi) | Iteratif |
| Syarat | Pivot ≠ 0 (partial pivoting) | Pivot ≠ 0 (pivoting bila perlu) | Dominan diagonal / M-matrix / SPD |
| Sumber galat | Pembulatan | Pembulatan | Iterasi (dikendalikan toleransi) |
| Biaya | ~n³/3 | ~n³/3 + n²/vektor b | ~n² per iterasi |

---

## 11. Evaluasi dan Pembandingan Metode

### 11.1 Acuan
`x_ref = np.linalg.solve(A, b)` (hanya evaluasi). Pembanding tambahan: solusi Eliminasi Gauss terhadap LU dan Gauss-Seidel **[Proposal]**.

### 11.2 Metrik
| Metrik | Rumus |
|---|---|
| Galat absolut maksimum | `Ea = ‖x_metode − x_ref‖∞` |
| Galat relatif (norma) | `Er = ‖x_metode − x_ref‖∞ / ‖x_ref‖∞` |
| Residual | `R = ‖A·x − b‖∞` |
| Waktu komputasi | median ≥ 10 pengulangan (`perf_counter`), laporkan juga min dan maks |
| Iterasi | khusus Gauss-Seidel |
| Selisih antar-metode | `‖x_i − x_j‖∞` |

### 11.3 Protokol eksperimen
1. Bangun A dan b **sekali** per konfigurasi/ukuran.
2. Jalankan tiga solver pada salinan A dan b yang sama.
3. Waktu hanya pada tahap solve (bukan fetch, grid, atau plotting); satu kali warm-up, lalu ≥ 10 pengulangan; laporkan median.
4. Himpunan eksperimen:
   - **Kanonik**: N ∈ {3, 5, 7, 10} (wajib), {15, 20, 30} (tren).
   - **Regional**: `h` ∈ {4000, 2000, 1000} m pada skenario yang sama.
   - **Kekokohan**: pivoting aktif vs nonaktif (Gauss, LU); tebakan awal dan toleransi (`1e-4`, `1e-6`, `1e-8`) pada Gauss-Seidel **[Proposal: kriteria kekokohan]**.
   - **Skenario waktu majemuk**: beberapa waktu prakiraan dengan A sama dan b berbeda untuk mendemonstrasikan pemakaian ulang faktor LU.
5. Hasil ke `method_comparison.csv` dan grafik.

### 11.4 Skema `method_comparison.csv`
`run_id, config (canonical|regional), scenario, grid_n_or_h, unknowns, method, time_median_s, time_min_s, time_max_s, iterations, converged, Ea, Er, residual_inf, tol, notes`

### 11.5 Analisis yang disajikan di paper
- Pertumbuhan waktu Gauss/LU (~n³) vs Gauss-Seidel (iterasi bertambah seiring n pada grid Laplace).
- Titik silang kapan iteratif lebih unggul; bila pada n kecil metode langsung lebih cepat, hal itu dilaporkan apa adanya (overhead Python dapat mendominasi).
- Keuntungan LU untuk banyak vektor b.
- Pengaruh pivoting, tebakan awal, dan toleransi.
- Perbandingan konfigurasi kanonik vs regional (jumlah iterasi, kondisi).

---

## 12. Validasi Estimasi Suhu

### 12.1 Leave-One-Out **[Proposal]**
Untuk setiap titik BMKG `p` yang valid pada waktu skenario (model regional):
1. Keluarkan `p` dari himpunan anchor.
2. Bangun ulang A dan b tanpa `p`.
3. Selesaikan SPL (Gauss; opsional ketiga solver).
4. Estimasi suhu di koordinat `p` dengan interpolasi bilinear dari grid solusi.
5. Hitung `|T_p − T̂_p|`.

```
MAE  = (1/n) Σ |T_i − T̂_i|
RMSE = sqrt( (1/n) Σ (T_i − T̂_i)² )
```
Untuk efisiensi, faktorisasi LU SEBAIKNYA dipakai ulang bila perubahan hanya menyentuh `b`; bila anchor dihapus (A berubah), A dibentuk ulang.

### 12.2 Pelengkap
- **Baseline IDW**: MAE/RMSE IDW langsung pada titik yang sama untuk menunjukkan nilai tambah model Laplace.
- Statistik tambahan: galat maksimum dan bias rata-rata.

### 12.3 Keterbatasan (wajib dinyatakan di paper)
Karena acuan dan nilai pembanding sama-sama berasal dari prakiraan BMKG, validasi menguji rekonstruksi nilai prakiraan, **bukan** kesesuaian dengan suhu aktual. Validasi terhadap kondisi sebenarnya memerlukan data observasi independen; hal ini dicantumkan sebagai keterbatasan dan arah pengembangan.

### 12.4 Skema `validation_report.csv`
`run_id, scenario, adm4, desa, kecamatan, lat, lon, t_true, t_est, abs_error, sq_error, method, model_config` + baris ringkasan `MAE, RMSE, max_error, bias, n_points`, serta kolom pembanding `t_idw, abs_error_idw`.

---

## 13. Spesifikasi CLI dan Pengalaman Pengguna

### 13.1 Prinsip UX
- Menu berbasis teks (`input()` pustaka standar), lebar maksimal 80 kolom, tanpa ketergantungan warna (ANSI opsional, nonaktif dengan `--no-color`).
- Setiap layar memiliki `[0] Kembali`; konfirmasi `Y/N` sebelum proses berat.
- Pengguna tidak diminta memahami metode numerik; detail solver hanya pada menu 03 dan sebagai ringkasan pada hasil lokasi.
- Seluruh angka berasal dari perhitungan aktual; tidak ada nilai yang ditulis manual.

### 13.2 Menu utama
```
==========================================
             K E L A N A
   Kebumen Temperature Estimation System
   Exploring Every Coordinate of Kebumen.
==========================================
 Study Area : Kabupaten Kebumen, Jawa Tengah

 MAIN MENU
 [01] Pemetaan Suhu Seluruh Kebumen
 [02] Estimasi Suhu Lokasi Tertentu
 [03] Perbandingan Metode Numerik dan Validasi
 [04] Riwayat dan Hasil Analisis
 [00] Keluar

 Pilihan Anda:
```

### 13.3 Alur layar

**Menu 01 — Regional Mapping**
```
Pilih sumber data:
 [1] Ambil data terbaru dari BMKG
 [2] Gunakan data yang sudah tersimpan (pilih snapshot)
 [0] Kembali

Pilih waktu analisis:
 [1] Kondisi prakiraan saat ini     (langkah prakiraan terdekat)
 [2] 3 jam berikutnya
 [3] 6 jam berikutnya
 [4] 12 jam berikutnya
 [5] Pilih waktu secara manual     (dari daftar waktu tersedia)
```
Setelah konfirmasi, delapan tahap berjalan otomatis dengan progres: (1) ambil/baca data, (2) bersihkan dan validasi, (3) konversi koordinat, (4) bentuk grid + masking, (5) susun anchor dan matriks SPL, (6) jalankan tiga solver, (7) evaluasi, (8) buat peta kontur dan simpan. Akhiran: ringkasan (jumlah titik, anchor, unknown, suhu min/rata-rata/maks, perbandingan metode) dan lokasi berkas.

**Menu 02 — Location Search**
```
Pilih metode input lokasi:
 [1] Berdasarkan nama wilayah (kecamatan → desa/kelurahan)
 [2] Berdasarkan koordinat geografis
 [3] Berdasarkan kecamatan
 [0] Kembali
```
- **[1]** daftar kecamatan bernomor → daftar desa bernomor → konfirmasi lokasi (Y/N).
- **[2]** prompt `Latitude` dan `Longitude`; sistem memvalidasi format dan keberadaan di Kebumen:
```
[OK] Format koordinat valid.
[OK] Lokasi berada di Kabupaten Kebumen.
Lanjutkan estimasi? (Y/N):
```
  Koordinat di luar Kebumen: `[GAGAL] Koordinat berada di luar Kabupaten Kebumen.`
- **[3]** pilih kecamatan → pilih keluaran: `[1] Suhu pada titik representatif`, `[2] Distribusi suhu seluruh wilayah kecamatan`.

Sebelum menghitung, pengguna memilih waktu analisis dan sumber data (sama dengan menu 01; pilihan terakhir dapat dipakai ulang).

**Tampilan hasil lokasi**
```
=================================================
              KELANA - LOCATION RESULT
=================================================
LOCATION INFORMATION
 Village / District / Regency / Province : ...
COORDINATES
 Latitude / Longitude : ...
TEMPERATURE ESTIMATION
 Estimated Temperature  : <Gauss> °C
 BMKG Forecast (anchor) : <ada bila titik data BMKG>
 Forecast Time          : <waktu> WIB
 Model                  : 2D Laplace Equation (regional)
 Interpolation          : bilinear | nearest
NUMERICAL METHOD
 Main Method   (Gauss)  : <nilai> °C
 LU Doolittle           : <nilai> °C
 Gauss-Seidel           : <nilai> °C   (iterasi: ...)
VALIDATION
 Numerical Residual : ...
 Convergence        : SUCCESS | FAILED
OTHER BMKG INFORMATION (bukan hasil estimasi Laplace)
 Kelembapan / Angin / Curah hujan / Awan : ...
=================================================
[OK] Result saved: results/locations/<slug>_result.csv
```
Nilai pada contoh tampilan diisi dari perhitungan aktual.

**Menu 03 — Method Analysis dan Validasi**
```
 [1] Bandingkan tiga metode pada satu grid   (kanonik N×N atau regional)
 [2] Benchmark ukuran matriks                (3, 5, 7, 10, 15, 20, 30)
 [3] Eksperimen kekokohan                    (pivoting, tebakan awal, toleransi)
 [4] Validasi leave-one-out                  (MAE, RMSE, baseline IDW)
 [0] Kembali
```

**Menu 04 — Riwayat**
Daftar `run_id` terbaru, jenis, waktu skenario, dan ringkasan; pilih nomor untuk melihat detail, parameter, dan lokasi berkas (peta, CSV, laporan).

### 13.4 Subperintah non-interaktif
| Perintah | Fungsi |
|---|---|
| `python main.py` | Membuka menu interaktif |
| `python main.py --help` | Bantuan |
| `python main.py fetch` | Ambil data BMKG dan simpan snapshot |
| `python main.py process` | Bersihkan data, konversi koordinat, bangun `kebumen_villages.csv` |
| `python main.py demo1d` | Kasus 1D `[29,28,27]` dengan tiga solver |
| `python main.py map` | Regional Mapping |
| `python main.py locate --village ADM4/NAMA` \| `--coord LAT,LON` \| `--district NAMA [--distribution]` | Location Search |
| `python main.py compare --config {canonical,regional} --grid N` | Perbandingan tiga metode |
| `python main.py benchmark` | Benchmark ukuran dan kekokohan |
| `python main.py validate` | Leave-one-out |
| `python main.py history [--show RUN_ID]` | Riwayat |
| `python main.py all` | Seluruh pipeline dari snapshot |

### 13.5 Opsi umum
| Opsi | Keterangan | Default |
|---|---|---|
| `--time "YYYY-MM-DD HH:MM"` atau `--step {now,+3h,+6h,+12h}` | Waktu skenario (WIB) | `now` |
| `--source {live,snapshot}` / `--snapshot PATH` | Sumber data | `snapshot` terbaru |
| `--cell-size M` | Jarak grid regional (meter) | `1000` |
| `--grid N` | Ukuran grid kanonik | `10` |
| `--method {gauss,lu,seidel,all}` | Solver | `all` |
| `--bc {synthetic,idw}` | Nilai tepi model kanonik | `idw` |
| `--tol`, `--max-iter` | Gauss-Seidel | `1e-6`, `100000` |
| `--repeats` | Pengulangan waktu | `10` |
| `--out DIR` | Direktori hasil | `results/` |
| `--no-plot`, `--no-color`, `--verbose` | Tampilan | nonaktif |

### 13.6 Kode keluar
`0` sukses · `1` argumen/konfigurasi salah · `2` data kosong/tidak valid · `3` kegagalan numerik (singular/tidak konvergen) · `4` kesalahan jaringan · `5` lokasi di luar wilayah studi.

---

## 14. Spesifikasi Keluaran dan Riwayat

### 14.1 Struktur hasil
```
results/
├── history.csv
├── runs/
│   └── <run_id>/
│       ├── csv/      temperature_results.csv, method_comparison.csv, validation_report.csv
│       ├── plots/    kelana_contour.png, performance_plots.png
│       ├── reports/  run_report.md, run_meta.json
│       └── (salinan manifest snapshot yang dipakai)
└── locations/
    └── <slug>_result.csv
```

### 14.2 Berkas
| Berkas | Isi |
|---|---|
| `temperature_results.csv` | `grid_i, grid_j, easting_m, northing_m, latitude, longitude, temperature_c, status (ANCHOR/UNKNOWN/BOUNDARY/OUTSIDE), source` |
| `kelana_contour.png` | Peta kontur 300 dpi: batas Kebumen, anchor BMKG vs titik estimasi, colorbar °C, waktu skenario, atribusi BMKG |
| `method_comparison.csv` | Skema 11.4 |
| `validation_report.csv` | Skema 12.4 |
| `performance_plots.png` | Waktu vs n, iterasi vs n, galat vs n |
| `<slug>_result.csv` | `village, district, lat, lon, forecast_time, t_gauss, t_lu, t_seidel, t_bmkg_anchor, interp, residual, converged, bmkg_extra…` |
| `run_report.md` | Parameter, versi Python/NumPy, ringkasan hasil, peringatan (titik dibuang, snap) |
| `run_meta.json` | Metadata mesin-terbaca untuk riwayat |
| `bmkg_snapshot.json` | Manifest arsip data sumber (di `data/raw/`) |

Kode kontur acuan:
```python
plt.contourf(X, Y, T_masked, levels=15, cmap="coolwarm")
plt.colorbar(label="Temperature (°C)")
plt.savefig(path, dpi=300, bbox_inches="tight")
```

### 14.3 Catatan wajib pada setiap hasil
Waktu skenario, `fetched_at`, mode model, `cell-size`/ukuran grid, jumlah anchor/unknown, parameter IDW (bila dipakai), versi Python/NumPy, dan atribusi BMKG.

---

## 15. Arsitektur dan Struktur Proyek

### 15.1 Tech stack
| Teknologi | Fungsi |
|---|---|
| Python 3.10+ | Bahasa utama |
| NumPy | Array dan operasi dasar |
| Pandas | Pengolahan data |
| Requests | Akses API BMKG |
| PyProj | Konversi koordinat |
| GeoPandas, Shapely | Poligon, masking, point-in-polygon, kecamatan |
| Matplotlib | Kontur dan grafik |
| pytest | Pengujian |
| `argparse`, `json`, `time`, `logging`, `pathlib` | Pustaka standar |

### 15.2 Struktur folder
```
KELANA/
├── main.py
├── config.py
├── requirements.txt
├── README.md
├── PRD.md
├── data/
│   ├── raw/                     # snapshot JSON BMKG + manifest
│   ├── processed/               # temperature_data.csv, kebumen_villages.csv
│   └── geographic/              # kebumen_kecamatan.geojson, kebumen_adm4.csv
├── src/
│   ├── cli_menu.py              # menu interaktif dan layar
│   ├── data_fetcher.py
│   ├── data_processor.py
│   ├── coordinate_converter.py
│   ├── grid_generator.py
│   ├── anchors.py               # snap desa → simpul, anchor regional
│   ├── boundary_conditions.py   # tepi kanonik: sintetis/IDW
│   ├── laplace_model.py         # 1D, kanonik, regional; A, b, index_map
│   ├── interpolation.py         # bilinear, nearest, IDW
│   ├── location_service.py      # nama/koordinat/kecamatan, point-in-polygon
│   ├── solvers/
│   │   ├── __init__.py
│   │   ├── base.py              # SolverResult
│   │   ├── gaussian.py
│   │   ├── lu_doolittle.py
│   │   └── gauss_seidel.py
│   ├── evaluation.py
│   ├── validation.py
│   ├── visualization.py
│   └── history.py               # run_id, history.csv, run_meta.json
├── results/
└── tests/
    ├── fixtures/
    ├── test_gaussian.py  test_lu.py  test_gauss_seidel.py
    ├── test_model.py  test_anchors.py  test_interpolation.py
    ├── test_location_service.py  test_data_parsing.py
    ├── test_history.py  test_cli_menu.py
```

### 15.3 Tanggung jawab modul
| Modul | Tanggung jawab |
|---|---|
| `main.py` | Parsing CLI dan orkestrasi; tanpa logika numerik |
| `cli_menu.py` | Layar menu, prompt, validasi input, pemanggilan layanan |
| `config.py` | Parameter global |
| `data_fetcher.py` | Request BMKG, rate limit, retry, snapshot |
| `data_processor.py` | Parse, validasi, CSV bersih, basis data desa |
| `coordinate_converter.py` | Lat/lon ↔ UTM 49S |
| `grid_generator.py` | Grid, masking, status simpul, index map |
| `anchors.py` | Snap dan agregasi anchor model regional |
| `boundary_conditions.py` | Tepi model kanonik |
| `laplace_model.py` | Bentuk A dan b, diagnostik, pemetaan balik |
| `interpolation.py` | Bilinear, nearest, IDW |
| `location_service.py` | Resolusi lokasi dan titik representatif kecamatan |
| `solvers/*` | Tiga solver buatan sendiri |
| `evaluation.py` | Galat, residual, waktu, benchmark |
| `validation.py` | Leave-one-out, MAE, RMSE, baseline |
| `visualization.py` | Kontur dan grafik |
| `history.py` | Pencatatan dan pembacaan riwayat |

### 15.4 Alur data
`kebumen_adm4.csv → data_fetcher → data/raw → data_processor → temperature_data.csv + kebumen_villages.csv → coordinate_converter → grid_generator + anchors → laplace_model (A, b, index_map) → solvers → evaluation / validation → interpolation + location_service → visualization + CSV + history`

### 15.5 Lingkungan
```bash
mkdir KELANA && cd KELANA
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```
`requirements.txt`: `numpy`, `pandas`, `requests`, `matplotlib`, `pyproj`, `geopandas`, `shapely`, `pytest` (versi dikunci setelah lulus uji).

---

## 16. Kebutuhan Non-Fungsional

| ID | Kategori | Kebutuhan |
|---|---|---|
| NFR-01 | Ketepatan | Tidak ada nilai suhu yang di-*hardcode*; semua dari data/eksperimen. |
| NFR-02 | Reproduksibilitas | Snapshot, parameter, versi library tercatat; hasil identik bila diulang. |
| NFR-03 | Modularitas | Satu modul satu tanggung jawab; tidak ada file monolitik. |
| NFR-04 | Keterbacaan | Docstring tiap fungsi publik, PEP 8. |
| NFR-05 | Ketangguhan | Penanganan galat jaringan, JSON tidak valid, data kosong, matriks singular, tidak konvergen, input menu tidak valid. |
| NFR-06 | Kinerja | Grid kanonik 10×10 < 5 detik; peta regional `h=1000 m` dari snapshot < 2 menit di luar fetch; Location Search dari hasil tersimpan < 3 detik. |
| NFR-07 | Kepatuhan data | Rate limit ≤ 60 request/menit; atribusi BMKG. |
| NFR-08 | Portabilitas | Windows, Linux, macOS; `pathlib`. |
| NFR-09 | Logging | INFO/DEBUG ke terminal dan berkas log pada folder run. |
| NFR-10 | Keamanan | API key hanya via variabel lingkungan; tidak ada kredensial di repositori. |
| NFR-11 | Skalabilitas | Representasi dense dapat diganti sparse tanpa mengubah antarmuka solver. |
| NFR-12 | Dokumentasi | README: instalasi, perintah, penjelasan menu dan keluaran. |
| NFR-13 | Kegunaan | Pengguna awam dapat menyelesaikan Regional Mapping dan Location Search hanya dengan mengikuti menu. |

---

## 17. Rencana Pengujian

### 17.1 Solver
| Kasus | Ekspektasi |
|---|---|
| `A=[[2,-1,0],[-1,2,-1],[0,-1,2]]`, `b=[30,0,26]` | `x=[29,28,27]` (ketiganya) |
| `4x−y=10`, `−x+4y=10` | `x=y=10/3`; iterasi 1 Gauss-Seidel: `x=2,5`, `y=3,125` |
| Matriks acak SPD (seed tetap) | Cocok dengan `np.linalg.solve` |
| Matriks butuh pivoting (`a11=0`) | Gauss dan LU berhasil |
| Matriks singular | `ValueError` informatif |
| Gauss-Seidel dengan `max_iter` kecil | `converged=False` |
| Input tidak termodifikasi | `A`, `b` asli tetap |
| LU | `L·U == P·A` (selisih < 1e-10) |

### 17.2 Model
| Kasus | Ekspektasi |
|---|---|
| Kanonik 5×5, batas konstan `c` | Semua unknown = `c` |
| Kanonik, batas dari `T = a + bx + cy` | Solusi = fungsi linear |
| Kanonik, batas dari `T = x² − y²` | Cocok hingga galat pembulatan |
| Pola A kanonik 5×5 | Cocok dengan pola 9×9 (diag 4, luar diag −1) |
| `index_map` | Bijektif; `inverse_map[index_map[p]] == p` |
| Jumlah unknown kanonik | `(N−2)²` |
| Regional: seluruh anchor bernilai `c` | Semua unknown = `c` (fluks nol) |
| Regional: anchor dari fungsi linear pada domain persegi | Unknown mendekati fungsi linear |
| Regional: A | Simetris, diagonal = jumlah tetangga domain, SPD |
| Komponen unknown tanpa anchor | Model ditolak |

### 17.3 Data dan geografis
- Parsing fixture JSON BMKG menghasilkan baris benar; filter waktu menghasilkan satu `local_datetime`.
- Suhu di luar rentang dan koordinat tidak wajar ditandai.
- UTM: titik uji diketahui → easting/northing sesuai toleransi; konversi balik konsisten.
- Fetch dimock (tanpa jaringan) untuk uji retry dan rate limit.
- Snap anchor: desa bertumpuk dirata-ratakan; jarak > 2h dibuang dan dilaporkan.

### 17.4 Interpolasi dan layanan lokasi
| Kasus | Ekspektasi |
|---|---|
| Bilinear pada medan linear | Eksak hingga galat pembulatan |
| Titik tepat di simpul | Sama dengan nilai simpul |
| Sudut sel di luar domain | `interp=nearest` |
| Koordinat di dalam Kebumen / di luar Kebumen | Diterima / ditolak (kode keluar 5) |
| Format koordinat salah, koma desimal | Pesan galat / diterima |
| Titik representatif kecamatan | Selalu berada di dalam poligon kecamatan |
| Desa anchor | Menampilkan nilai BMKG dan estimasi model terpisah |

### 17.5 Menu dan riwayat
- `cli_menu` diuji dengan `input()` yang di-*mock*: pilihan tidak valid diulang, `[0]` kembali, alur menu 01 dan 02 tuntas.
- Setiap eksekusi menulis satu baris `history.csv` dan `run_meta.json`; menu 04 membaca dan menampilkannya.

### 17.6 Integrasi dan regresi
- `demo1d`, `map`, `locate`, dan `compare` dari snapshot uji menghasilkan seluruh berkas.
- Ketiga solver selaras dengan `x_ref` pada seluruh ukuran uji.
- Uji regresi mengunci CSV dari snapshot referensi.

**Kriteria lulus:** seluruh `pytest` hijau; M1–M4 terpenuhi.

---

## 18. Keputusan Final, Asumsi, dan Risiko

### 18.1 Keputusan final
Seluruh pertanyaan desain berikut **sudah diputuskan** dan menjadi baseline implementasi.

| ID | Persoalan | **Keputusan final** |
|---|---|---|
| KD-1 | Peran titik BMKG dalam model | Konfigurasi **regional**: seluruh titik BMKG yang tersebar = **anchor Dirichlet** (termasuk interior); tepi domain poligon = fluks nol. Konfigurasi **kanonik** (tepi Dirichlet, diagonal 4) dipakai untuk verifikasi solver dan benchmark. |
| KD-2 | Validasi | Leave-one-out terhadap data BMKG + baseline IDW; keterbatasan (prakiraan, bukan observasi) dinyatakan di paper. Data observasi independen bukan syarat penyelesaian. |
| KD-3 | Bentuk wilayah | Grid persegi seragam + *masking* poligon Kebumen; ketidakteraturan batas ditangani oleh bentuk graph-Laplacian (diagonal = jumlah tetangga domain). |
| KD-4 | Resolusi | Regional default `h = 1000 m` (dapat diatur); eksperimen `h ∈ {4000, 2000, 1000}`. Kanonik N ∈ {3, 5, 7, 10} wajib, {15, 20, 30} untuk tren. |
| KD-5 | Nilai tepi kanonik | IDW `power=2`, `k=4`; alternatif sintetis untuk uji. |
| KD-6 | Waktu skenario | Default langkah prakiraan terdekat dengan waktu sekarang; opsi +3, +6, +12 jam dan pilihan manual; eksperimen laporan memakai tiga waktu (09.00, 12.00, 15.00 WIB) pada satu hari. |
| KD-7 | Lingkup kasus | Hanya Alternatif 1 (suhu udara Kebumen). |
| KD-8 | Antarmuka | CLI dengan menu interaktif (default) + subperintah non-interaktif. |
| KD-9 | Input lokasi | Nama desa, koordinat, dan kecamatan **wajib**; alamat lengkap/geocoding di luar lingkup v2.0. |
| KD-10 | Estimasi titik | Bilinear dari hasil solve; fallback simpul terdekat; nilai resmi dari Gauss, LU dan Gauss-Seidel sebagai pembanding. |
| KD-11 | Titik representatif kecamatan | Rata-rata koordinat desa dalam kecamatan; cadangan `representative_point()`. |
| KD-12 | Variabel yang diestimasi | Hanya suhu; parameter cuaca lain hanya ditampilkan dari BMKG dengan label sumber. |
| KD-13 | Batas kabupaten | Hasil *dissolve* poligon kecamatan (satu sumber geografis). |
| KD-14 | Riwayat | `run_id` + `history.csv` + folder per eksekusi. |

### 18.2 Asumsi
- API BMKG dapat diakses gratis dan memiliki data untuk desa/kelurahan Kebumen.
- Python 3.10+ dan pustaka pada 15.1 dapat dipasang di mesin anggota.
- Sumber poligon kecamatan Kebumen tersedia secara terbuka dan dapat dipakai untuk keperluan akademik.

### 18.3 Prasyarat implementasi (pekerjaan terjadwal, bukan keputusan terbuka)
| ID | Pekerjaan | Fase |
|---|---|---|
| PR-1 | Menyusun `kebumen_adm4.csv` lengkap dari sumber resmi dan menguji setiap kode terhadap API. | F4 |
| PR-2 | Mengonfirmasi nama field parameter tambahan BMKG dari respons nyata. | F4 |
| PR-3 | Mengunduh poligon kecamatan Kebumen dan mencatat sumber serta lisensinya. | F5 |
| PR-4 | Mengunci versi library pada `requirements.txt`. | F10 |

### 18.4 Risiko dan mitigasi
| ID | Risiko | Mitigasi |
|---|---|---|
| R1 | Kode ADM4 salah/tidak lengkap | PR-1; log desa gagal; laporan cakupan di manifest. |
| R2 | API BMKG berubah/tidak tersedia | Snapshot di repositori; mode offline; cadangan OpenWeatherMap. |
| R3 | Variasi suhu antar-desa kecil sehingga peta tampak datar | Laporkan rentang data; bandingkan dengan baseline IDW; skala warna mengikuti rentang aktual. |
| R4 | Banyak anchor menyebabkan sedikit unknown pada `h` besar | Default `h = 1000 m`; laporkan rasio anchor/unknown; eksperimen beberapa `h`. |
| R5 | Waktu prakiraan tidak seragam antar desa | Filter satu `local_datetime`; laporkan titik terbuang. |
| R6 | Pengukuran waktu tidak stabil pada n kecil | Warm-up, median dari banyak pengulangan, tambahkan ukuran besar. |
| R7 | Gauss-Seidel lambat pada n besar | Batasi `max_iter`, laporkan tren; representasi sparse (P1). |
| R8 | Klaim berlebihan (prakiraan dianggap observasi) | Pernyataan 2.4 wajib masuk paper dan laporan hasil. |
| R9 | Instalasi GeoPandas/Shapely sulit | Dokumentasi instalasi di README; versi terkunci. |
| R10 | Waktu mepet Tahap 2–3 | Urutan fase F1→F10; P0 diselesaikan lebih dulu. |
| R11 | Titik koordinat pengguna dekat pantai/tepi sehingga sudut sel di luar domain | Fallback simpul terdekat dan penanda `interp=nearest`. |

---

## 19. Rencana Kerja dan Milestone

### 19.1 Tonggak mata kuliah **[Proposal]**
| Tahap | Waktu | Keluaran |
|---|---|---|
| Tahap 1 | Selesai | Proposal `B_3_SPL_1.pdf` |
| Tahap 2 | Minggu ke-14 | Kasus dikerjakan dengan tiga metode, hasil dibandingkan, laporan progres `B_3_SPL_2.pdf` |
| Tahap 3 | Minggu ke-15 | Paper, PPT interaktif, repositori kode — `B_3_SPL_3.pdf` |

### 19.2 Milestone teknis
| MS | Isi | Bukti selesai | Target tahap |
|---|---|---|---|
| MS1 | Tiga solver + uji matriks contoh (F1) | M1–M3 hijau | Tahap 2 |
| MS2 | Laplace 1D dan kanonik 2D (F2–F3) | M4; tabel benchmark awal | Tahap 2 |
| MS3 | Data BMKG Kebumen + basis data desa (F4) | `temperature_data.csv`, `kebumen_villages.csv` valid | Tahap 2 |
| MS4 | Model regional + peta Kebumen (F5) | `temperature_results.csv`, `kelana_contour.png` | Tahap 2 |
| MS5 | Eksperimen metode + validasi (F6–F7) | `method_comparison.csv`, `validation_report.csv` | Tahap 2 |
| MS6 | Location Search (F8) | Hasil lokasi dari nama, koordinat, kecamatan | Tahap 3 |
| MS7 | Menu interaktif + riwayat (F9) | Demo end-to-end dari menu | Tahap 3 |
| MS8 | Finalisasi, paper, PPT, README (F10) | Bagian 20 terpenuhi | Tahap 3 |

MS1–MS2 tidak bergantung data BMKG dan dimulai segera; MS3 berjalan paralel.

### 19.3 Pembagian peran final
| Area | Penanggung jawab utama | Pendukung |
|---|---|---|
| Pipeline data BMKG, ADM4, snapshot, basis data desa (F4); arsitektur repositori; menu CLI dan riwayat (F9) | M. Fakhri Abdullah | Dwi Agus Maulana |
| Solver Eliminasi Gauss dan LU Doolittle + uji (F1) | Dwi Agus Maulana | M. Fakhri Abdullah |
| Solver Gauss-Seidel, evaluasi, benchmark (F1, F6) | Nisa Rahmawati | Alldita Putri Amelia |
| Model Laplace 1D/2D, grid, anchor, interpolasi, Location Search (F2, F3, F5, F8) | M. Fakhri Abdullah | Nisa Rahmawati |
| Validasi, visualisasi, laporan hasil (F7, F10) | Alldita Putri Amelia | Dwi Agus Maulana |
| Paper dan PPT interaktif | Seluruh anggota | — |

Setiap anggota wajib memahami ketiga solver dan alur model untuk presentasi dan tanya-jawab.

---

## 20. Kriteria Penerimaan (Definition of Done)

Proyek dinyatakan selesai bila **seluruh** butir berikut terpenuhi:

- [ ] Tiga solver ditulis sendiri; tidak ada `numpy.linalg.solve` sebagai solver.
- [ ] Gauss memakai partial pivoting; LU Doolittle memfaktorkan `PA = LU` dengan `diag(L) = 1`; Gauss-Seidel iteratif hingga konvergen (`ε = 1e-6`).
- [ ] Kasus 1D menghasilkan `[29, 28, 27]` pada ketiga metode.
- [ ] Model kanonik 2D harmonik cocok dengan solusi analitik; model regional lolos uji konsistensi (17.2).
- [ ] Data BMKG Kebumen berhasil diambil, disnapshot, diproses; atribusi tercantum.
- [ ] Koordinat dikonversi ke UTM 49S; grid, masking, anchor, dan index mapping benar.
- [ ] A dan b yang sama dipakai ketiga solver; hasil dibandingkan (selisih, galat relatif, residual, waktu median, iterasi) pada seluruh ukuran wajib.
- [ ] Leave-one-out dijalankan; MAE, RMSE, dan baseline IDW dilaporkan beserta keterbatasannya.
- [ ] Menu interaktif berfungsi: Regional Mapping, Location Search (nama, koordinat, kecamatan), Method Analysis, Result History.
- [ ] Koordinat di luar Kebumen ditolak; estimasi lokasi memakai bilinear dengan fallback.
- [ ] Keluaran lengkap tersimpan per `run_id`, riwayat terbaca dari menu 04.
- [ ] Seluruh unit test lulus; README berisi instalasi dan penggunaan.
- [ ] Repositori dan paper dikumpulkan sesuai ketentuan (`B_3_SPL_3.pdf`); PPT interaktif siap.
- [ ] Paper memuat seluruh pernyataan pada 2.4.

---

## 21. Pemetaan ke Paper dan Presentasi

| Bagian paper | Sumber |
|---|---|
| Pendahuluan | Bagian 2 |
| Landasan teori | Bagian 7 dan 10 |
| Metodologi | Bagian 6, 8, 9, 15 (alur, data, anchor, implementasi, CLI) |
| Hasil | Bagian 11, 14 (tabel, kontur, grafik, hasil lokasi) |
| Validasi | Bagian 12 |
| Pembahasan | 11.5 dan 7.9 |
| Kesimpulan | Jawaban pertanyaan penelitian 2.3 |
| Daftar pustaka | Chapra & Canale (2015); dokumentasi BMKG |
| Lampiran | Repositori, snapshot, konfigurasi |

**Alur PPT interaktif:** `demo1d` → `compare --grid 5` (tampilkan A 9×9) → menu 01 peta Kebumen → menu 02 estimasi desa/koordinat dan perbandingan tiga metode → menu 03 grafik waktu vs n → menu 04 riwayat.

---

## 22. Lampiran

### 22.1 Glosarium
| Istilah | Arti |
|---|---|
| SPL | Sistem Persamaan Linear |
| ADM4 | Kode wilayah administrasi tingkat IV (desa/kelurahan) |
| Dirichlet | Kondisi batas bernilai tetap |
| Neumann / fluks nol | Kondisi batas tanpa aliran melewati tepi |
| Anchor | Simpul grid dengan suhu diketahui dari BMKG |
| Steady state | Keadaan tunak |
| Sparse | Matriks dengan mayoritas elemen nol |
| Pivoting | Penukaran baris untuk menghindari pivot nol/kecil |
| LOO | Leave-One-Out cross-validation |
| IDW | Inverse Distance Weighting |
| UTM 49S | Proyeksi bidang (meter), EPSG:32749 |
| MAE / RMSE | Mean Absolute Error / Root Mean Square Error |

### 22.2 Contoh `config.py`
```python
EPSG_GEO = "EPSG:4326"
EPSG_UTM = "EPSG:32749"
BMKG_URL = "https://api.bmkg.go.id/publik/prakiraan-cuaca"
REQUEST_TIMEOUT_S = 20
REQUEST_DELAY_S = 1.1
MAX_RETRIES = 3
GS_TOLERANCE = 1e-6
GS_RESIDUAL_TOL = 1e-8
GS_MAX_ITER = 100_000
PIVOT_EPS = 1e-12
TIMING_REPEATS = 10
CANONICAL_GRID_SIZES = [3, 5, 7, 10]
TREND_GRID_SIZES = [15, 20, 30]
REGIONAL_CELL_SIZE_M = 1000
REGIONAL_CELL_SIZES_EXPERIMENT_M = [4000, 2000, 1000]
SNAP_MAX_DISTANCE_FACTOR = 2        # x h
TEMP_VALID_RANGE_C = (15.0, 40.0)
IDW_POWER = 2
IDW_K = 4
```

### 22.3 Pseudocode model regional
```
function build_regional_system(V, anchors):          # V: simpul dalam poligon
    U = [p for p in V if p not in anchors]
    index_map = {p: k for k, p in enumerate(U)}      # row-major
    A = zeros(n, n); b = zeros(n)
    for p, k in index_map.items():
        nbrs = [q for q in four_neighbors(p) if q in V]
        A[k, k] = len(nbrs)                          # d_u (1..4)
        for q in nbrs:
            if q in index_map:  A[k, index_map[q]] = -1
            else:               b[k] += anchors[q]   # q anchor
    check_every_component_touches_anchor(U, anchors)
    return A, b, index_map
```

### 22.4 Pseudocode estimasi lokasi
```
function estimate_at(lat, lon, grid_solution):
    x, y = to_utm(lon, lat)
    if not point_in_polygon(x, y, kebumen):  raise OutsideStudyArea
    i, j, u, v = locate_cell(x, y, grid)
    corners = [T[i,j], T[i+1,j], T[i,j+1], T[i+1,j+1]]
    if all_valid(corners):  return bilinear(corners, u, v), "bilinear"
    return nearest_valid_node(x, y, grid_solution), "nearest"
```

### 22.5 Referensi
- Chapra, S. C., & Canale, R. P. (2015). *Numerical Methods for Engineers*. McGraw-Hill Education.
- BMKG. Data Prakiraan Cuaca Terbuka — `https://data.bmkg.go.id/prakiraan-cuaca/` (wajib dicantumkan sebagai sumber data).
- Proposal Tahap 1 Kelompok 3 — `B_3_SPL_1.pdf` (Alternatif 1).

### 22.6 Riwayat revisi
| Versi | Tanggal | Perubahan |
|---|---|---|
| 1.0 | 26 Nov 2026 | Draft awal dari proposal dan brainstorming model/solver |
| **2.0 FINAL** | 26 Nov 2026 | Status dikunci final. Ditambahkan: rancangan penggunaan CLI (menu interaktif, Regional Mapping, Location Search dengan nama/koordinat/kecamatan, Method Analysis, Result History), interpolasi bilinear pascapemrosesan, model regional berbasis anchor Dirichlet + fluks nol, batas ruang lingkup (hanya suhu, tanpa geocoding), layanan lokasi, riwayat hasil, pengujian terkait. Seluruh keputusan terbuka versi 1.0 ditetapkan (18.1). |

---
*Dokumen ini FINAL (versi 2.0) dan menjadi acuan tunggal implementasi, pengujian, dan penulisan paper KELANA.*
