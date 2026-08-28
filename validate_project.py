
from pathlib import Path
import pandas as pd
from analytics import build_scored

ROOT=Path(__file__).resolve().parent
p=pd.read_csv(ROOT/"data/sample_market_prices.csv")
s=pd.read_csv(ROOT/"data/sample_supply_transport_context.csv")
w=pd.read_csv(ROOT/"data/sample_weather_demand_context.csv")
out=build_scored(p.head(80),s.head(80),w.head(80))
assert out["fairness_attention_score"].between(0,100).all()
assert out["fairness_band"].notna().all()
assert len(set(out.columns))==len(out.columns)
print("PASS: sample scoring")
print("Rows:",len(out))
print("Columns:",len(out.columns))
