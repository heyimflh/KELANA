# Daftar Data Nyata yang Harus Disediakan / Diverifikasi (`DATA_TODO.md`)

Sesuai aturan proyek KELANA, kode tidak boleh mengarang kode wilayah ADM4, koordinat desa, atau poligon kecamatan Kebumen. Bagian berikut merinci data nyata yang diperlukan untuk menjalankan pemetaan dan estimasi wilayah Kabupaten Kebumen secara penuh.

## 1. Daftar Kode ADM4 Kabupaten Kebumen (`data/geographic/kebumen_adm4.csv`)
- **Status saat ini:** Belum tersedia / menunggu pengisian dari sumber resmi Kemendagri / BPS / BMKG (PR-1 pada PRD Bagian 18.3).
- **Lokasi target:** `data/geographic/kebumen_adm4.csv`
- **Format kolom wajib:** `adm4,desa,kecamatan,tipe`
  - `adm4`: Kode wilayah 4 segmen berawalan `33.05` (contoh format: `33.05.xx.xxxx`, diisi dari sumber resmi Kemendagri / Kepmendagri / kode wilayah BMKG — jangan menebak).
  - `desa`: Nama desa/kelurahan.
  - `kecamatan`: Nama kecamatan.
  - `tipe`: `Desa` atau `Kelurahan`.
- **Template:** Tersedia di `data/geographic/kebumen_adm4.template.csv` (dibuat pada Fase F4) beserta utilitas validasi format.
- **Langkah pengguna:**
  1. Unduh daftar kode wilayah administrasi tingkat IV Kabupaten Kebumen (`33.05`) dari sumber resmi (Kepmendagri / kode wilayah BPS-Kemendagri / daftar endpoint terbuka BMKG).
  2. Simpan ke `data/geographic/kebumen_adm4.csv`.
  3. Jalankan `python main.py fetch --source live` (dengan koneksi internet; mematuhi jeda >= 1,1 detik/request) untuk menguji seluruh kode terhadap API BMKG dan menghasilkan `data/raw/bmkg_snapshot.json`, lalu jalankan `python main.py process`.

## 2. Poligon Batas Kecamatan Kabupaten Kebumen (`data/geographic/kebumen_kecamatan.geojson`)
- **Status saat ini:** Belum tersedia / menunggu pengunduhan dari sumber geografis resmi (PR-3 pada PRD Bagian 18.3).
- **Lokasi target:** `data/geographic/kebumen_kecamatan.geojson`
- **Syarat format:**
  - Format GeoJSON dengan CRS `EPSG:4326` (WGS84) atau CRS berdefinisi jelas yang dapat dikonversi ke `EPSG:32749`.
  - Memuat atribut nama kecamatan (mis. properti `kecamatan`, `NAMOBJ`, `WADMKC`, atau `district` — didukung fleksibel oleh pemuat geografis KELANA).
  - Batas kabupaten akan dibentuk otomatis oleh KELANA melalui operasi `dissolve()` seluruh poligon kecamatan (PRD KD-13).
- **Sumber disarankan:** Peta Rupa Bumi Indonesia (RBI) Badan Informasi Geospasial (BIG) / Dukcapil-Kemendagri / Ina-Geoportal resmi (catat sumber dan lisensi pada `README.md`).

## 3. Snapshot Data Prakiraan Cuaca BMKG (`data/raw/`)
- **Status saat ini:** Belum ada snapshot nyata lokal; pengujian F4–F9 menggunakan fixture sintetis bertanda `SYNTHETIC` di `tests/fixtures/`.
- **Catatan:** Jangan pernah menyajikan hasil fixture `SYNTHETIC` sebagai prakiraan BMKG nyata. Setelah butir (1) tersedia dan `fetch` dijalankan saat terhubung internet, snapshot nyata di `data/raw/` dapat dikomit untuk reproduksibilitas (PRD 8.6).
