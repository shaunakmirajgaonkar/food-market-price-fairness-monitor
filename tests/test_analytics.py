
import sys
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from analytics import normalize, minmax, build_scored

def make_data():
    price=pd.DataFrame({
        "date":["2026-08-01"]*4,
        "market_id":["M1","M2","M3","M4"],
        "market_name":["A","B","C","D"],
        "zone":["Z1"]*4,
        "item_id":["I1"]*4,
        "item_name":["Rice"]*4,
        "wholesale_price":[50,80,49,51],
        "retail_price":[55,90,54,57],
        "observed_price":[55,110,54,56],
        "sample_quantity":[20,25,30,22]
    })
    supply=pd.DataFrame({
        "date":["2026-08-01"]*4,"market_id":["M1","M2","M3","M4"],
        "market_name":["A","B","C","D"],"zone":["Z1"]*4,"item_id":["I1"]*4,"item_name":["Rice"]*4,
        "supply_availability":[.8,.3,.7,.9],"transport_pressure":[.2,.8,.3,.2],
        "lead_time_days":[1,4,2,1],"freight_cost_index":[10,30,12,10],"active_supplier_count":[8,2,7,9]
    })
    weather=pd.DataFrame({
        "date":["2026-08-01"]*4,"market_id":["M1","M2","M3","M4"],
        "market_name":["A","B","C","D"],"zone":["Z1"]*4,"item_id":["I1"]*4,"item_name":["Rice"]*4,
        "temperature_c":[30,35,31,29],"rainfall_mm":[2,25,5,1],
        "demand_index":[.5,.9,.55,.6],"weather_pressure":[.2,.8,.25,.15]
    })
    return price,supply,weather

def test_normalize():
    out=normalize(pd.DataFrame({"Market Name":[1],"Item-ID":[2]}))
    assert list(out.columns)==["market_name","item_id"]

def test_minmax_constant():
    out=minmax(pd.Series([4,4,4]))
    assert (out==0.5).all()

def test_scoring_is_bounded_and_unique():
    p,s,w=make_data()
    out=build_scored(p,s,w)
    assert len(out)==4
    assert out["fairness_attention_score"].between(0,100).all()
    assert out["fairness_band"].notna().all()
    assert out["primary_signal"].notna().all()
    assert len(set(out.columns))==len(out.columns)
