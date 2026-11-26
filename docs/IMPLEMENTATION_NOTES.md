# Catatan Implementasi KELANA (`IMPLEMENTATION_NOTES.md`)

Dokumen ini mencatat ringkasan pemahaman PRD v2.0 FINAL, keputusan implementasi kecil pada detail yang tidak dirinci eksplisit oleh PRD, serta saran pengembangan di luar ruang lingkup v2.0.

## 1. Ringkasan Pemahaman PRD v2.0 FINAL
- **Tujuan:** Membangun aplikasi Python CLI (*offline-first*, tanpa GUI/web) untuk mengestimasi suhu udara di Kabupaten Kebumen menggunakan persamaan Laplace 2D beda hingga (`A·T = b`) dari Data Prakiraan Cuaca Terbuka BMKG.
- **Tiga Solver Buatan Sendiri:** Eliminasi Gauss dengan *partial pivoting* (metode utama/resmi), LU Doolittle (`PA = LU`, `diag(L) = 1`), dan Gauss-Seidel (iteratif, `tol = 1e-6` dan `residual < 1e-8`, `max_iter = 100000`). `numpy.linalg.solve` hanya dipakai di modul evaluasi/validasi/test sebagai solusi acuan (`x_ref`).
- **Dua Konfigurasi Model:**
  1. `canonical` (N×N, tepi Dirichlet sintetis atau IDW, interior unknown `n = (N−2)²`, diagonal 4) untuk verifikasi dan benchmark ukuran.
  2. `regional` (domain `V` di dalam poligon Kebumen pada proyeksi UTM 49S `EPSG:32749`, titik BMKG sebagai anchor Dirichlet yang di-snap ke `V`, tepi poligon berkondisi fluks nol/Neumann, unknown `U = V \ K`, penolakan komponen terhubung tanpa anchor) untuk pemetaan Kebumen, Location Search, dan validasi leave-one-out.
- **Pascapemrosesan & UX:** Interpolasi bilinear dengan fallback simpul valid terdekat (`interp=nearest`), menu interaktif (01–04, 00), subperintah non-interaktif, pelacakan riwayat per `run_id`, serta pernyataan ilmiah dan atribusi BMKG wajib.

## 2. Keputusan Detail Implementasi (Di Mana PRD Diam / Ringkas)
1. **Penamaan indeks grid `(i, j)` dan urutan *row-major*:**
   - Baris `i` (`0 .. n_rows - 1`) merepresentasikan sumbu Y (`northing_m`), dan kolom `j` (`0 .. n_cols - 1`) merepresentasikan sumbu X (`easting_m`). Dalam penyimpanan array 2D grid (`T[i, j]`), urutan *row-major* memetakan `(i, j)` berdasarkan `i` lalu `j`. Pada koordinat fisik, `x_j = x_min + j * h` dan `y_i = y_min + i * h` sehingga `T00 = T[i, j]`, `T10 = T[i, j+1]` (kanan bawah), `T01 = T[i+1, j]` (kiri atas), `T11 = T[i+1, j+1]` (kanan atas). Pemetaan ini konsisten untuk meshgrid `X, Y` Matplotlib maupun interpolasi bilinear.
2. **Partial pivoting pada LU Doolittle dengan pemakaian ulang `L, U`:**
   - `lu_decomposition(A)` mengembalikan `(L, U, P, swap_count)` di mana `P` adalah vektor permutasi baris (atau matriks permutasi) sehingga `P @ A = L @ U`. Fungsi `lu_doolittle(A, b)` memanggil dekomposisi lalu `forward_substitution(L, b[perm])` dan `backward_substitution(U, y)`, sekaligus mencatat waktu faktorisasi dan waktu substitusi terpisah di `SolverResult.meta` (`factorization_time_s`, `substitution_time_s`, `pivot_swaps`, `L`, `U`, `perm`). Fungsi `solve_with_lu_factors(L, U, perm, b)` disediakan agar skenario banyak vektor `b` dapat memakai ulang `L, U, perm` tanpa faktorisasi ulang.
3. **Kesesuaian kode wilayah & data geografis offline:**
   - Bila `kebumen_adm4.csv` atau `kebumen_kecamatan.geojson` nyata belum disediakan oleh pengguna, sistem tidak pernah mengarang kode ADM4 maupun batas administratif. Test otomatis dan demo offline menggunakan fixture sintetis berlabel eksplisit `SYNTHETIC` di `tests/fixtures/`, sedangkan daftar data nyata yang harus dilengkapi tercatat di `docs/DATA_TODO.md`.
4. **Deteksi komponen terhubung unknown pada model regional:**
   - Menggunakan BFS/DFS pada graf ketetanggaan 4-arah himpunan `U`. Jika suatu komponen terhubung `C ⊆ U` tidak memiliki satu pun tetangga `q ∈ K` (anchor), model melempar pengecualian eksplisit yang menyebutkan jumlah dan daftar koordinat grid simpul pada komponen bermasalah.
5. **Struktur direktori log eksekusi:**
   - Setiap `run_id` menyimpan log `run.log` di `results/runs/<run_id>/reports/run.log` agar NFR-09 terpenuhi tanpa mencemari root direktori.
6. **Penanganan data nyata Kebumen (Risiko R4 & R5 serta caching Location Search):**
   - Pada *snapshot* BMKG nyata (`459` desa), `7` desa memiliki jadwal prakiraan bergeser 1 jam (`13:00, 16:00, ...` WIB) dibanding mayoritas `452` desa (`14:00, 17:00, ...` WIB). `select_scenario_time` dan `run_lu_multi_time_reuse_demo` otomatis menyaring slot dengan cakupan >= 50% titik maksimum bila waktu dipilih otomatis (`--step`), sementara pemilihan manual (`--time`) tetap menghormati pilihan tepat pengguna.
   - Pada grid kasar `h = 4000 m`, seluruh `82` simpul domain terisi penuh oleh `452` *anchor* (`0` *unknown*). `run_benchmark` mencatat status *skipped* pada baris tersebut dan melanjutkan ke `h = 2000 m` (`n = 63`) dan `h = 1000 m` (`n = 897`).
   - `load_or_run_regional_solution` menyimpan penanda `_locate_proc_meta.json` agar pencarian lokasi berulang tidak mem-parsing ulang 459 JSON saat `fetched_at` tidak berubah (eksekusi < 1 detik).

## 3. Saran Pengembangan (Di Luar Lingkup PRD v2.0)
- Implementasi diskretisasi grid non-seragam (`hx ≠ hy`) sesuai catatan PRD 7.2.
- Representasi matriks jarang (CSR/COO) buatan sendiri untuk skala `n > 1000` (NFR-11).
- Penambahan variabel fisik seperti elevasi DEM (lapserate suhu terhadap ketinggian) dan jarak garis pantai.
- Integrasi geocoding alamat lengkap dengan disambiguasi nama jalan/gedung.
