"""
pandas_pipeline.py
------------------
Pipeline EQUIVALENTE al de Polars pero usando Pandas.
Mismo orden de operaciones, mismas transformaciones.
"""

import pandas as pd
import time
import json
from pathlib import Path


RAW_DIR     = Path("../data/raw")
RESULTS_DIR = Path("../results")
RESULTS_DIR.mkdir(exist_ok=True)

PARQUET_FILE = RAW_DIR / "yellow_tripdata_2024-01.parquet"
ZONES_FILE   = RAW_DIR / "taxi_zone_lookup.csv"



def time_it(label: str, fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    print(f"  [{label:25s}] {elapsed:.4f}s")
    return result, elapsed


def run_pandas_pipeline(parquet_path: Path = PARQUET_FILE) -> dict:
    timings = {}
    print("\n=== PANDAS PIPELINE ===")

    # ── 1. Lectura ────────────────────────────────────────────────────────────
    df, t = time_it("read_parquet", pd.read_parquet, parquet_path)
    timings["read"] = t

    # ── 2. Filtrado ───────────────────────────────────────────────────────────
    def _filter(df):
        mask = (
            (df["trip_distance"] > 0) &
            (df["trip_distance"] <= 100) &
            (df["fare_amount"] > 0) &
            (df["tip_amount"] >= 0) &
            (df["payment_type"] == 1) &
            (df["passenger_count"] >= 1)
        )
        return df[mask].copy()
    df, t = time_it("filter", _filter, df)
    timings["filter"] = t

    # ── 3. Feature engineering ────────────────────────────────────────────────
    def _transform(df):
        df["pickup_hour"]    = df["tpep_pickup_datetime"].dt.hour
        df["pickup_weekday"] = df["tpep_pickup_datetime"].dt.dayofweek
        df["duration_min"]   = (
            (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"])
            .dt.total_seconds() / 60
        ).astype("float32")
        df["is_weekend"]     = (df["pickup_weekday"] >= 5).astype("int8")
        df["avg_speed_mph"]  = (
            df["trip_distance"] / (df["duration_min"] / 60 + 1e-6)
        ).round(2).astype("float32")
        return df
    df, t = time_it("feature_engineering", _transform, df)
    timings["feature_engineering"] = t

    # ── 4. Agregación (groupby) ───────────────────────────────────────────────
    def _groupby(df):
        return df.groupby(["PULocationID", "pickup_hour"]).agg(
            avg_tip      =("tip_amount",    "mean"),
            avg_distance =("trip_distance", "mean"),
            total_fare   =("fare_amount",   "sum"),
            trip_count   =("fare_amount",   "count"),
        ).reset_index()
    agg_df, t = time_it("group_by_aggregation", _groupby, df)
    timings["aggregation"] = t

    # ── 5. Join con tabla de zonas ────────────────────────────────────────────
    def _join(df):
        zones = pd.read_csv(ZONES_FILE).rename(columns={
            "LocationID": "PULocationID",
            "Borough":    "pickup_borough",
        })
        return df.merge(
            zones[["PULocationID", "pickup_borough"]],
            on="PULocationID",
            how="left"
        )
    df, t = time_it("join_zones", _join, df)
    timings["join"] = t

    # ── 6. Manejo de nulos ────────────────────────────────────────────────────
    def _fill_nulls(df):
        num_cols = df.select_dtypes(include="number").columns.tolist()
        for c in num_cols:
            df[c] = df[c].fillna(df[c].median())
        return df
    df, t = time_it("fill_nulls", _fill_nulls, df)
    timings["fill_nulls"] = t

    timings["total"] = sum(timings.values())
    timings["rows"]  = len(df)

    print(f"\n  Total Pandas: {timings['total']:.4f}s · {timings['rows']:,} filas")
    return timings


if __name__ == "__main__":
    results = run_pandas_pipeline()
    out = RESULTS_DIR / "pandas_timings.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Resultados guardados en {out}")
