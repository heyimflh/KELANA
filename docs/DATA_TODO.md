# Daftar Data Nyata yang Harus Disediakan / Diverifikasi (`DATA_TODO.md`)

Sesuai aturan proyek KELANA, kode tidak boleh mengarang kode wilayah ADM4, koordinat desa, atau poligon kecamatan Kebumen. Bagian berikut merinci data nyata yang diperlukan untuk menjalankan pemetaan dan estimasi wilayah Kabupaten Kebumen secara penuh.

## 1. Daftar Kode ADM4 Kabupaten Kebumen (`data/geographic/kebumen_adm4.csv`)
- **Status saat ini:** Belum tersedia (template kosong disediakan di `data/geographic/kebumen_adm4.template.csv`).
- **Lokasi target:** `data/geographic/kebumen_adm4.csv`
- **Format kolom wajib:** `adm4,desa,kecamatan,tipe`
  - `adm4`: Kode wilayah 4 segmen berawalan `33.05` (`33.05.xx.xxxx`) dari Kepmendagri / BPS-Kemendagri / BMKG.
  - `desa`: Nama desa/kelurahan resmi.
  - `kecamatan`: Nama kecamatan resmi.
  - `tipe`: `Desa` atau `Kelurahan`.
- **Verifikasi format sebelum fetch:**
  ```bash
  python main.py fetch --validate-only --adm4 data/geographic/kebumen_adm4.csv
  ```
- **Pengambilan snapshot nyata (dengan koneksi internet, jeda >= 1,1 detik/request):**
  ```bash
  python main.py fetch --source live
  python main.py process
  ```
  Setelah selesai, periksa `data/raw/bmkg_snapshot.json` untuk melihat cakupan `success_count` / `failure_count` dan daftar `failed_adm4`.

## 2. Poligon Batas Kecamatan Kabupaten Kebumen (`data/geographic/kebumen_kecamatan.geojson`)
- **Status saat ini:** Belum tersedia.
- **Lokasi target:** `data/geographic/kebumen_kecamatan.geojson`
- **Syarat format:**
  - GeoJSON dengan CRS `EPSG:4326` (WGS84) atau CRS terdefinisi yang dapat dikonversi ke `EPSG:32749`.
  - Memuat atribut nama kecamatan (`kecamatan`, `WADMKC`, `NAMOBJ`, `district`, atau `NAME_3`).
  - Batas kabupaten akan dibentuk otomatis melalui `dissolve()` seluruh poligon kecamatan (PRD KD-13).
- **Sumber & Lisensi:** Gunakan batas administrasi resmi BIG (Peta RBI) / Kemendagri / Ina-Geoportal, dan catat sumber serta ketentuan lisensinya di `README.md`.

## 3. Verifikasi Field Tambahan BMKG (PR-2)
- `data_processor.py` mengekstrak `hu`, `ws`, `wd`/`wd_to`, `tp`/`rr`, `tcc`, `weather_desc`/`weather_desc_en` ke kolom `bmkg_*`. Saat `fetch --source live` pertama kali dijalankan dengan kode ADM4 nyata, periksa satu berkas JSON di `data/raw/` untuk memastikan seluruh key tambahan sesuai dengan respons aktual endpoint BMKG.

## 4. Status Pengujian Offline Saat Ini
- Pengujian otomatis (`pytest`) dan verifikasi pipeline F4–F10 telah dijalankan menggunakan *fixture* uji bertanda `SYNTHETIC` di `tests/fixtures/`:
  - `tests/fixtures/synthetic_kebumen_adm4.csv`
  - `tests/fixtures/synthetic_kebumen_kecamatan.geojson`
  - `tests/fixtures/synthetic_bmkg_snapshot/`
- **Jangan pernah menyajikan hasil *fixture* `SYNTHETIC` sebagai prakiraan BMKG Kebumen yang sesungguhnya.**
