"""Quick check that every route works.  Run:  python test_api.py"""
import io, time
from app import app
from preprocessing import make_messy
import pandas as pd

c = app.test_client()
print("health  :", c.get("/api/health").get_json()["status"])
d = c.get("/api/data").get_json()
print("data    :", len(d["wards"]), "wards, cost to fix all =", d["total_cost_to_fix_all"])

t = time.time()
r = c.post("/api/optimize", json={"budget": 5000}).get_json()
print(f"optimize: {round(time.time()-t,1)}s, plans found = {r['plans_found']}")
for name, p in r["plans"].items():
    s = p["summary"]; print(f"   {name:12} cost={s['cost']} people={s['people_helped']} unfairness={s['unfairness']}")

r2 = c.post("/api/optimize", json={"budget": 5000, "weights": {"danger": 1, "people": 0, "waiting": 0, "poverty": 0}}).get_json()
print("weights : danger-only ->", r2["weights_used"])
print("bad     :", c.post("/api/optimize", json={"budget": -5}).get_json())
print("tiny    :", c.post("/api/optimize", json={"budget": 3}).get_json())

messy = make_messy(pd.read_csv("problems.csv")).to_csv(index=False).encode()
u = c.post("/api/upload", data={"problems": (io.BytesIO(messy), "p.csv")}, content_type="multipart/form-data").get_json()
print("upload  :", u)
bad = c.post("/api/upload", data={"problems": (io.BytesIO(b"a,b\n1,2"), "p.csv")}, content_type="multipart/form-data")
print("bad csv :", bad.status_code, bad.get_json())
