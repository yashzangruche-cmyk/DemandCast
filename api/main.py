import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from src.config import DATA_PATH
from src.forecasting import forecast_series
app=FastAPI(title="DemandCast API",version="1.0.0")
class Request(BaseModel):
    sku_id:str
    store_id:str
    horizon:int=Field(default=14,ge=1,le=28)
    promotion:int=Field(default=0,ge=0,le=1)
    price:float|None=Field(default=None,gt=0)
@app.get("/health")
def health(): return {"status":"ok","service":"DemandCast"}
@app.get("/features")
def features():
    if not DATA_PATH.exists(): raise HTTPException(404,"Run data generator first")
    d=pd.read_csv(DATA_PATH)
    return {"sku_ids":sorted(d.sku_id.unique().tolist()),"store_ids":sorted(d.store_id.unique().tolist())}
@app.post("/forecast")
def forecast(req:Request):
    try:
        result=forecast_series(req.sku_id,req.store_id,req.horizon,req.promotion,req.price)
        return {"sku_id":req.sku_id,"store_id":req.store_id,"horizon_days":req.horizon,"forecast":result.to_dict("records")}
    except (ValueError,FileNotFoundError) as e: raise HTTPException(400,str(e))
