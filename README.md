# DemandCast — Demand Forecasting & Inventory Intelligence

A portfolio-ready retail forecasting starter with a synthetic dataset, time-series features, a scikit-learn forecasting baseline, 1–28 day recursive forecasts, uncertainty bands, evaluation metrics, FastAPI and Streamlit.

**Data honesty:** the included generator creates synthetic demonstration data. It is not retailer data and its results must not be presented as real business performance. The PDF's 15–20% WMAPE reduction is a target, not a guaranteed result.

## Requirements
- Windows 10/11
- Python 3.10–3.12 (your Python 3.12.4 should be suitable for this starter)
- VS Code recommended
- Internet to install Python packages
- Docker and AWS are optional for later deployment

## Run (PowerShell, from the folder containing `src`, `app` and `requirements.txt`)
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.generate_data
python -m src.train
python -m streamlit run app/streamlit_app.py
```
Keep the dashboard terminal open.

## Optional API (open a second terminal in the project root)
```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn api.main:app --reload
```
API: http://127.0.0.1:8000/health and docs: http://127.0.0.1:8000/docs

## Included
- SKU/store sales history with promotions, price, holidays and calendar fields
- Lag and rolling-window features
- Chronological holdout evaluation: MAE, RMSE, WMAPE, R²
- Central forecast plus lower/upper quantile estimates
- Streamlit forecast and replenishment dashboard
- FastAPI `/health`, `/features`, `/forecast`

## Important scope
The runnable baseline uses scikit-learn HistGradientBoostingRegressor. The portfolio PDF also asks for PyTorch, PyTorch Forecasting, Temporal Fusion Transformer (TFT), SHAP, FastAPI and Docker. See `docs/TFT_UPGRADE.md` for the advanced TFT milestone. This ZIP does not claim TFT, live web trends, competitor APIs, AWS deployment or automated retraining are already implemented.
