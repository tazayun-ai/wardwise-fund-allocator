"""Step 1: make SAMPLE data for the ward fund allocator.
Run:  python generate_data.py
Creates wards.csv and problems.csv in the same folder.
All numbers are fake (sample) but follow realistic patterns.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)  # same seed = same data every time

# ---------- 1. WARDS (20 neighbourhoods) ----------
n_wards = 20
wards = pd.DataFrame({
    "ward_id": range(1, n_wards + 1),
    "name": [f"Ward {i}" for i in range(1, n_wards + 1)],
    "population": rng.integers(15000, 60000, n_wards),
    "poverty_level": np.round(rng.uniform(0.1, 0.9, n_wards), 2),  # 0 = rich, 1 = very poor
})

# ---------- 2. PROBLEM TYPES ----------
# cost in rupees (thousands), base danger (1-5)
types = {
    "pothole":        {"cost": (20, 150),  "danger": 3},
    "drain_blockage": {"cost": (50, 300),  "danger": 4},
    "streetlight":    {"cost": (5, 40),    "danger": 2},
    "garbage_dump":   {"cost": (10, 80),   "danger": 2},
    "water_leak":     {"cost": (30, 200),  "danger": 3},
}

# ---------- 3. PROBLEMS (~200 rows) ----------
rows, pid = [], 1
for _, w in wards.iterrows():
    # poorer wards have more problems that stay open longer
    n_problems = int(rng.integers(6, 12) + w.poverty_level * 6)
    for _ in range(n_problems):
        t = rng.choice(list(types))
        lo, hi = types[t]["cost"]
        danger = int(np.clip(types[t]["danger"] + rng.integers(-1, 2), 1, 5))
        rows.append({
            "problem_id": pid,
            "ward_id": w.ward_id,
            "type": t,
            "repair_cost": int(rng.integers(lo, hi)),          # thousand rupees
            "days_open": int(rng.integers(3, 60) + w.poverty_level * 60),
            "people_affected": int(w.population * rng.uniform(0.01, 0.12)),
            "danger_level": danger,
        })
        pid += 1

problems = pd.DataFrame(rows)

wards.to_csv("wards.csv", index=False)
problems.to_csv("problems.csv", index=False)

print("wards:", len(wards), "| problems:", len(problems))
print("total cost of fixing everything: Rs", problems.repair_cost.sum(), "thousand")
print(problems.head())
