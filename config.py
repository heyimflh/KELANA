"""Konfigurasi global proyek KELANA (sesuai PRD Bagian 22.2 dan 13-16)."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
GEOGRAPHIC_DATA_DIR = DATA_DIR / "geographic"

RESULTS_DIR = BASE_DIR / "results"
RUNS_DIR = RESULTS_DIR / "runs"
LOCATIONS_DIR = RESULTS_DIR / "locations"
HISTORY_CSV = RESULTS_DIR / "history.csv"

ADM4_CSV = GEOGRAPHIC_DATA_DIR / "kebumen_adm4.csv"
KECAMATAN_GEOJSON = GEOGRAPHIC_DATA_DIR / "kebumen_kecamatan.geojson"
VILLAGES_CSV = PROCESSED_DATA_DIR / "kebumen_villages.csv"
TEMPERATURE_CSV = PROCESSED_DATA_DIR / "temperature_data.csv"
SNAPSHOT_MANIFEST_JSON = RAW_DATA_DIR / "bmkg_snapshot.json"

# Proyeksi koordinat (PRD 7.1, 22.2)
EPSG_GEO = "EPSG:4326"
EPSG_UTM = "EPSG:32749"

# Akuisisi data BMKG (PRD 8.1, 8.6, 22.2)
BMKG_URL = "https://api.bmkg.go.id/publik/prakiraan-cuaca"
REQUEST_TIMEOUT_S = 20
REQUEST_DELAY_S = 1.1
MAX_RETRIES = 3
RETRY_BACKOFF_FACTOR = 2.0
OWM_URL = "https://api.openweathermap.org/data/2.5/weather"
OWM_API_KEY_ENV = "OPENWEATHER_API_KEY"

# Parameter solver (PRD 10, 22.2)
GS_TOLERANCE = 1e-6
GS_RESIDUAL_TOL = 1e-8
GS_MAX_ITER = 100_000
PIVOT_EPS = 1e-12
LU_VERIFY_TOL = 1e-10

# Parameter eksperimen dan evaluasi (PRD 11.3, 22.2)
TIMING_REPEATS = 10
CANONICAL_GRID_SIZES = [3, 5, 7, 10]
TREND_GRID_SIZES = [15, 20, 30]
ROBUSTNESS_TOLERANCES = [1e-4, 1e-6, 1e-8]
DEFAULT_RANDOM_SEED = 42

# Parameter grid dan model regional (PRD 7.4, 9.2, 22.2)
REGIONAL_CELL_SIZE_M = 1000
REGIONAL_CELL_SIZES_EXPERIMENT_M = [4000, 2000, 1000]
SNAP_MAX_DISTANCE_FACTOR = 2  # x h

# Kualitas data dan batas geografis perkiraan Kabupaten Kebumen (PRD 8.5)
TEMP_VALID_RANGE_C = (15.0, 40.0)
KEBUMEN_BBOX_WGS84 = {
    "min_lat": -8.05,
    "max_lat": -7.30,
    "min_lon": 109.20,
    "max_lon": 110.10,
}

# Parameter IDW (PRD 9.3, 18.1, 22.2)
IDW_POWER = 2
IDW_K = 4

# Visualisasi & CLI (PRD 13.1, 14.2)
CLI_MAX_WIDTH = 80
CONTOUR_LEVELS = 15
CONTOUR_CMAP = "coolwarm"
CONTOUR_DPI = 300

# Kode keluar CLI (PRD 13.6)
EXIT_SUCCESS = 0
EXIT_INVALID_ARGS = 1
EXIT_EMPTY_OR_INVALID_DATA = 2
EXIT_NUMERICAL_FAILURE = 3
EXIT_NETWORK_ERROR = 4
EXIT_OUTSIDE_STUDY_AREA = 5

# Pernyataan dan atribusi wajib (PRD 2.4, 8.6)
BMKG_ATTRIBUTION = "Sumber data: BMKG (Data Prakiraan Cuaca Terbuka)"
SCIENTIFIC_STATEMENTS = [
    "Data BMKG merupakan data prakiraan cuaca, bukan pengukuran termometer langsung di lapangan; klaim penelitian ini adalah estimasi spasial berdasarkan nilai prakiraan BMKG.",
    "Persamaan Laplace memodelkan keadaan tunak (steady state) per snapshot waktu prakiraan terpisah; KELANA bukan sistem prediksi waktu.",
    "Validasi leave-one-out menguji kemampuan model merekonstruksi nilai prakiraan BMKG yang disembunyikan, bukan kesesuaian terhadap suhu aktual lapangan.",
    "Model belum memperhitungkan variasi ketinggian (elevasi), tutupan lahan, vegetasi, jarak terhadap laut, maupun faktor topografi lainnya.",
]
