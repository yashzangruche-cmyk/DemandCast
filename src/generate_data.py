import numpy as np
import pandas as pd
from src.config import DATA_PATH

def main():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2022-01-01", periods=850, freq="D")
    rows = []
    for sn in range(1, 5):
        for pn in range(1, 9):
            sku, store = f"SKU_{pn:03d}", f"STORE_{sn:02d}"
            base, phase, store_factor = 18 + pn*5, rng.uniform(0, 6.28), 0.82 + sn*0.11
            for date in dates:
                promo = int(rng.random() < (0.12 if date.month < 10 else 0.20))
                holiday = int((date.month,date.day) in {(1,1),(8,15),(10,2),(12,25)})
                price = (8 + pn*1.7) * (0.92 if promo else 1) * (1 + rng.normal(0,.015))
                seasonal = 1 + .18*np.sin(2*np.pi*date.dayofyear/365.25 + phase)
                mean = max(2, base*store_factor*seasonal*(1.12 if date.dayofweek>=5 else .96)*(1.28 if promo else 1)*(1.35 if holiday else 1))
                rows.append((date,sku,store,int(rng.poisson(mean)),round(float(price),2),promo,holiday))
    df = pd.DataFrame(rows, columns=["date","sku_id","store_id","units_sold","price","promotion","is_holiday"])
    df.to_csv(DATA_PATH,index=False)
    print(f"Created {len(df):,} rows at {DATA_PATH}")

if __name__ == "__main__": main()
