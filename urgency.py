"""Step 2: give every problem an urgency score from 0 to 100.
Run:  python urgency.py
Reads wards.csv + problems.csv, writes problems_scored.csv
"""
import pandas as pd

# ---- Weights: how much each factor matters (must add up to 1.0) ----
# Officers can change these later using sliders in the app.
WEIGHTS = {
    "danger":  0.40,   # how dangerous is the problem
    "people":  0.30,   # how many people it affects
    "waiting": 0.20,   # how long it has been waiting
    "poverty": 0.10,   # is the ward poor (extra care for neglected areas)
}

def scale_0_to_1(col):
    """Turn any column into 0..1 so different units can be mixed fairly."""
    return (col - col.min()) / (col.max() - col.min())

def add_urgency(problems, wards, weights=WEIGHTS):
    df = problems.merge(wards[["ward_id", "poverty_level"]], on="ward_id")
    score = (
        weights["danger"]  * scale_0_to_1(df["danger_level"])
        + weights["people"]  * scale_0_to_1(df["people_affected"])
        + weights["waiting"] * scale_0_to_1(df["days_open"])
        + weights["poverty"] * scale_0_to_1(df["poverty_level"])
    )
    df["urgency"] = (score * 100).round(1)
    return df

if __name__ == "__main__":
    wards = pd.read_csv("wards.csv")
    problems = pd.read_csv("problems.csv")
    scored = add_urgency(problems, wards)
    scored.to_csv("problems_scored.csv", index=False)

    cols = ["problem_id", "ward_id", "type", "repair_cost", "urgency"]
    print("TOP 5 most urgent:\n", scored.sort_values("urgency", ascending=False)[cols].head(5))
    print("\nLEAST 5 urgent:\n", scored.sort_values("urgency")[cols].head(5))
    print("\nAverage urgency per ward (top 5):")
    print(scored.groupby("ward_id")["urgency"].mean().round(1).sort_values(ascending=False).head(5))
