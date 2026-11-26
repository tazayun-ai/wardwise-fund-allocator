"""Step 2.5: scikit-learn pipeline that cleans + prepares ANY city's complaint CSV.
Run the demo:  python preprocessing.py
Use in code:   from preprocessing import clean_problems, clean_wards, build_feature_pipeline
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

NUM_COLS = ["repair_cost", "days_open", "people_affected", "danger_level"]
VALID_TYPES = ["pothole", "drain_blockage", "streetlight", "garbage_dump", "water_leak"]
# Real complaint files spell things many ways. Map them to our 5 types.
SYNONYMS = {
    "pot_hole": "pothole", "potholes": "pothole", "road_damage": "pothole",
    "drain": "drain_blockage", "blocked_drain": "drain_blockage", "drainage": "drain_blockage",
    "street_light": "streetlight", "light": "streetlight", "lights": "streetlight",
    "garbage": "garbage_dump", "waste": "garbage_dump", "dump": "garbage_dump",
    "leak": "water_leak", "pipe_leak": "water_leak", "water_leakage": "water_leak",
}


class ProblemCleaner(BaseEstimator, TransformerMixin):
    """Fix text, turn text-numbers into numbers, remove impossible values."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.array(X.columns)
        return self

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_

    def transform(self, X):
        df = X.copy()
        # 1. Tidy the text column: " Pot Hole " -> "pothole"
        t = (df["type"].astype("string").str.strip().str.lower()
             .str.replace(r"[\s\-]+", "_", regex=True))
        t = t.replace(SYNONYMS)
        df["type"] = t.where(t.isin(VALID_TYPES), other=pd.NA)   # unknown -> missing
        # 2. Numbers saved as text ("1,200") -> real numbers
        for c in NUM_COLS:
            df[c] = pd.to_numeric(df[c].astype("string").str.replace(",", "", regex=False)
                                  .str.strip(), errors="coerce").astype("float64")
        # 3. Impossible values -> missing (they get filled in later)
        df.loc[df["repair_cost"] <= 0, "repair_cost"] = np.nan
        df.loc[df["days_open"] < 0, "days_open"] = np.nan
        df.loc[df["people_affected"] < 0, "people_affected"] = np.nan
        df["danger_level"] = df["danger_level"].round()
        df.loc[~df["danger_level"].between(1, 5), "danger_level"] = np.nan
        # 4. Rows we cannot use: no id / no ward. Repeated ids: keep the first.
        df = df.dropna(subset=["problem_id", "ward_id"])
        df = df.drop_duplicates(subset="problem_id", keep="first")
        df["type"] = df["type"].astype(object).where(df["type"].notna(), np.nan)
        return df.reset_index(drop=True)


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Cut extreme values (like 100x typos) down to a sensible limit.
    The limit is learned from the data (3 x IQR rule), so it works for any city."""

    def __init__(self, cols=NUM_COLS, k=3.0):
        self.cols, self.k = cols, k

    def fit(self, X, y=None):
        q1, q3 = X[self.cols].quantile(0.25), X[self.cols].quantile(0.75)
        iqr = q3 - q1
        self.low_, self.high_ = q1 - self.k * iqr, q3 + self.k * iqr
        self.feature_names_in_ = np.array(X.columns)
        return self

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_

    def transform(self, X):
        df = X.copy()
        df[self.cols] = df[self.cols].clip(self.low_, self.high_, axis=1)
        return df


def build_cleaning_pipeline():
    """raw problems table -> clean problems table (same columns)."""
    fill = ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), NUM_COLS),      # missing number -> middle value
         ("cat", SimpleImputer(strategy="most_frequent"), ["type"])],  # missing type -> most common
        remainder="passthrough", verbose_feature_names_out=False)
    return Pipeline([("clean", ProblemCleaner()),
                     ("cap", OutlierCapper()),
                     ("fill", fill)]).set_output(transform="pandas")


def build_feature_pipeline():
    """clean table -> numbers ready for ML (scaled 0..1 + one-hot type)."""
    features = ColumnTransformer(
        [("scale", MinMaxScaler(), NUM_COLS),
         ("type", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["type"])],
        remainder="drop")
    return Pipeline([("cleaning", build_cleaning_pipeline()), ("features", features)])


def clean_problems(raw, pipeline=None):
    """Easy helper: raw DataFrame in -> clean DataFrame out (original column order + dtypes)."""
    pipe = pipeline or build_cleaning_pipeline()
    out = pipe.fit_transform(raw) if pipeline is None else pipe.transform(raw)
    out = out[["problem_id", "ward_id", "type", "repair_cost", "days_open",
               "people_affected", "danger_level"]]
    for c in ["problem_id", "ward_id", *NUM_COLS]:
        out[c] = out[c].astype(float).round().astype(int)
    return out.reset_index(drop=True)


def clean_wards(raw):
    """Ward table: fill gaps, keep poverty_level between 0 and 1."""
    df = raw.dropna(subset=["ward_id"]).drop_duplicates("ward_id").copy()
    for c in ["population", "poverty_level"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[df["population"] <= 0, "population"] = np.nan
    df["poverty_level"] = df["poverty_level"].clip(0, 1)
    imp = SimpleImputer(strategy="median")
    df[["population", "poverty_level"]] = imp.fit_transform(df[["population", "poverty_level"]])
    df["population"] = df["population"].round().astype(int)
    df["ward_id"] = df["ward_id"].astype(int)
    df["name"] = df["name"].fillna("Ward " + df["ward_id"].astype(str))
    return df.reset_index(drop=True)


# ------------------------- DEMO: make data messy, then clean it -------------------------
def make_messy(df, seed=7):
    rng = np.random.default_rng(seed)
    m = df.copy().astype({"repair_cost": object, "type": object})
    n = len(m)
    for c in ["days_open", "people_affected", "danger_level", "type"]:       # random gaps
        m.loc[rng.choice(n, 10, replace=False), c] = np.nan
    ix = rng.choice(n, 30, replace=False)                                     # spelling chaos
    m.loc[ix[:10], "type"] = " Pot Hole "
    m.loc[ix[10:20], "type"] = "STREET-LIGHT"
    m.loc[ix[20:], "type"] = "blocked drain"
    m.loc[rng.choice(n, 5, replace=False), "repair_cost"] = -50               # impossible
    m.loc[rng.choice(n, 3, replace=False), "danger_level"] = 9                # impossible
    m.loc[rng.choice(n, 3, replace=False), "people_affected"] = 5_000_000     # 100x typo
    m.loc[rng.choice(n, 6, replace=False), "repair_cost"] = "1,200"           # text number
    m.loc[rng.choice(n, 2, replace=False), "ward_id"] = np.nan                # unusable rows
    m = pd.concat([m, m.sample(10, random_state=1)])                          # duplicates
    return m


if __name__ == "__main__":
    original = pd.read_csv("problems.csv")
    messy = make_messy(original)
    print(f"MESSY  : {len(messy)} rows, {int(messy.isna().sum().sum())} missing cells")

    pipe = build_cleaning_pipeline()
    clean = clean_problems(messy, pipeline=None)
    print(f"CLEAN  : {len(clean)} rows, {int(clean.isna().sum().sum())} missing cells")
    print("types  :", sorted(clean['type'].unique()))
    print("danger :", sorted(clean['danger_level'].unique()))
    print("max people_affected: before", int(pd.to_numeric(messy['people_affected']).max()),
          "-> after", clean['people_affected'].max())

    clean.to_csv("problems_clean.csv", index=False)
    X = build_feature_pipeline().fit_transform(messy)
    print("ML-ready matrix shape:", X.shape, "| all between 0 and 1:", bool(X.min() >= 0 and X.max() <= 1))
