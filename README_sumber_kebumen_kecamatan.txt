SUMBER DATA BATAS KECAMATAN KABUPATEN KEBUMEN - KELANA

Sumber utama:
Badan Informasi Geospasial (BIG), BATAS_KECAMATAN_AR_2026,
Basis Data Batas Wilayah Administrasi Kecamatan/Distrik Edisi Juni 2026.
Dataset di data.go.id: https://data.go.id/dataset/dataset/batas_kecamatan_ar_2026
Layanan fitur resmi BIG:
https://geoservices.big.go.id/rbi/rest/services/BATASWILAYAH/BATAS_KECAMATAN_AR/MapServer/0

Layer: Area Batas Wilayah Administrasi Kecamatan (Layer ID 0)
Atribut penting: NAMOBJ, WADMKC (nama kecamatan), WADMKK (nama kabupaten/kota),
KDPKAB, KDBBPS, KDCPUM, KDCBPS.
CRS layanan: EPSG:4326. Output GeoJSON juga diminta dalam EPSG:4326.
Pengambilan untuk KELANA dilakukan dengan query atribut WADMKK LIKE '%Kebumen%'.
Jika lebih dari satu fitur tercatat untuk kecamatan yang sama, fitur digabungkan
(unary_union) berdasarkan WADMKC.

Status dan batasan sumber:
Halaman data.go.id menandai dataset sebagai "Terbuka" dan menjelaskan bahwa data
merupakan edisi Juni 2026. Halaman yang sama menyebut data masih dalam proses
pemenuhan Prinsip Satu Data Indonesia (SDI) dan mencatat sejumlah isu umum pada
basis data batas administrasi. Karena itu jangan mengklaim bahwa semua batas
sudah definitif/sempurna. Atribusikan data kepada BIG dan catat tanggal akses.
Pada metadata halaman dataset yang diperiksa, tidak ditemukan keterangan eksplisit
berupa nomor lisensi Creative Commons tertentu. Untuk redistribusi publik atau
penggunaan komersial, periksa ketentuan BIG terbaru atau minta konfirmasi BIG.

Sitasi singkat yang disarankan di README proyek:
"Sumber geometri batas kecamatan: Badan Informasi Geospasial (BIG),
BATAS_KECAMATAN_AR_2026, Edisi Juni 2026, diakses 26 November 2026.
Atribut dan geometri diambil melalui layanan ArcGIS REST resmi BIG.
Dataset tercantum berstatus Terbuka pada data.go.id."

Catatan penggunaan untuk KELANA:
- GeoJSON menggunakan urutan koordinat longitude, latitude sesuai EPSG:4326.
- Ubah ke EPSG:32749 hanya saat analisis jarak/grid, bukan dengan mengubah
  angka koordinat secara manual.
- Batas kabupaten dapat dibuat dari union/dissolve seluruh poligon kecamatan.
- Jangan mengasumsikan dissolved polygon otomatis menghilangkan semua
  ketidakselarasan batas yang disebutkan BIG.
