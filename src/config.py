from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR, MODEL_DIR, REPORT_DIR = ROOT / "data", ROOT / "models", ROOT / "reports"
DATA_PATH, MODEL_PATH = DATA_DIR / "demand_history.csv", MODEL_DIR / "demandcast_bundle.joblib"
METRICS_PATH = REPORT_DIR / "metrics.json"
for folder in (DATA_DIR, MODEL_DIR, REPORT_DIR): folder.mkdir(parents=True, exist_ok=True)
FEATURES = ["sku_id","store_id","day_of_week","month","day_of_year","is_weekend","is_holiday","promotion","price","lag_1","lag_7","lag_14","lag_28","rolling_mean_7","rolling_mean_28"]
