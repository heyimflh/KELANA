# Status Data Nyata KELANA (`DATA_TODO.md`)

Dokumen ini mencatat status penyediaan dan verifikasi data nyata Kabupaten Kebumen.

## 1. Daftar Kode ADM4 Kabupaten Kebumen (`data/geographic/kebumen_adm4.csv`)
- **Status:** **SELESAI & TERVERIFIKASI**
- **Isi:** `460` baris (`449` desa, `11` kelurahan) di `26` kecamatan (`33.05.01` s.d. `33.05.26`).
- **Hasil validasi format (`python main.py fetch --validate-only`):** `valid=True, baris=460`.
- **Hasil uji endpoint BMKG (`python main.py fetch --source live`):**
  - `459` kode ADM4 sukses diambil (HTTP 200).
  - `1` kode ADM4 gagal (`33.05.11.2001` — Bojongsari, Kec. Alian: HTTP 404 *Not Found* pada API BMKG).

## 2. Poligon Batas Kecamatan Kabupaten Kebumen (`data/geographic/kebumen_kecamatan.geojson`)
- **Status:** **SELESAI & TERVERIFIKASI**
- **Isi:** `26` poligon kecamatan, CRS `EPSG:4326`, nama kecamatan cocok 100% dengan `kebumen_adm4.csv`.
- **Sumber tercatat di atribut GeoJSON:** `Badan Informasi Geospasial (BIG) - BATAS_KECAMATAN_AR edisi Juni 2026`.
- **Kesesuaian titik desa:** Seluruh `459` desa yang memiliki koordinat BMKG berada di dalam hasil *dissolve* poligon Kabupaten Kebumen (`0` titik di luar poligon).

## 3. Snapshot Data Prakiraan Cuaca BMKG (`data/raw/`)
- **Status:** **SELESAI & TERSIMPAN LOKAL (`bmkg_snapshot.json`)**
- **Waktu pengambilan (`fetched_at`):** `2026-11-26T13:40:58.738824+07:00`
- **Jumlah baris terparsing (`process`):** `9180` baris valid (`0` suhu di luar `[15, 40] °C`, `0` duplikat, `459` desa unik).
- **Catatan variasi waktu prakiraan (Risiko R5):** Sebanyak `452` desa memiliki jadwal 3-jaman pada `14:00, 17:00, 20:00, ...` WIB, sedangkan `7` desa (`Mangunweni`, `Tugu`, `Tukinggedong`, `Grogolpenatus`, `Lundong`, `Tanuharjo`, `Panjer`) berada pada jadwal `13:00, 16:00, 19:00, ...` WIB. Pemilihan otomatis (`--step`) secara *default* memprioritaskan slot waktu mayoritas (`452` titik valid).
- **Verifikasi field tambahan BMKG (PR-2):** Terkonfirmasi pada respons nyata: `hu`, `ws`, `wd`, `wd_to`, `tp`, `tcc`, `weather_desc`, `weather_desc_en`, `local_datetime`, `analysis_date`.
