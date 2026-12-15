import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd, streamlit as st
from src.config import DATA_PATH,MODEL_PATH,METRICS_PATH
from src.forecasting import forecast_series
st.set_page_config(page_title="DemandCast",page_icon="📈",layout="wide")
st.title("DemandCast")
st.caption("Multi-horizon demand forecasting & inventory intelligence")
if not DATA_PATH.exists(): st.warning("Run `python -m src.generate_data` from the project root."); st.stop()
if not MODEL_PATH.exists(): st.warning("Run `python -m src.train` from the project root."); st.stop()
data=pd.read_csv(DATA_PATH,parse_dates=["date"])
with st.sidebar:
    st.header("Forecast controls")
    sku=st.selectbox("SKU",sorted(data.sku_id.unique()))
    store=st.selectbox("Store",sorted(data.store_id.unique()))
    horizon=st.slider("Forecast horizon",1,28,14)
    promo=st.checkbox("Promotion planned")
    subset=data[(data.sku_id==sku)&(data.store_id==store)]
    price=st.number_input("Planned price",min_value=.1,value=float(subset.price.iloc[-1]),step=.5)
    go=st.button("Generate forecast",type="primary")
if "fc" not in st.session_state or go:
    try: st.session_state.fc=forecast_series(sku,store,horizon,int(promo),price)
    except Exception as e: st.error(str(e)); st.stop()
fc=st.session_state.fc; hist=subset.tail(60)[["date","units_sold"]].rename(columns={"units_sold":"Actual"})
metrics=json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
a,b,c=st.columns(3); a.metric("Mean daily forecast",f"{fc.forecast.mean():.1f} units")
b.metric("Forecast total",f"{fc.forecast.sum():.0f} units"); c.metric("Holdout WMAPE",f"{metrics.get('wmape',0)*100:.1f}%")
st.subheader("Recent sales and forecast")
st.line_chart(hist.set_index("date").join(fc[["date","forecast"]].rename(columns={"forecast":"Forecast"}).set_index("date"),how="outer"))
st.subheader("Forecast range"); st.dataframe(fc,use_container_width=True,hide_index=True)
st.subheader("Inventory planning")
stock=st.number_input("Current stock",min_value=0,value=100,step=10)
buffer=st.slider("Safety stock buffer",0,50,15)
suggested=max(0,int(round(fc.forecast.sum()*(1+buffer/100)-stock)))
st.metric("Suggested replenishment",f"{suggested:,} units")
st.caption("Estimate excludes supplier lead times, minimum order quantities and perishability.")
with st.expander("Evaluation details"): st.json(metrics)
