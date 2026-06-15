"""
polars_pipeline.py
------------------
Pipeline completo de procesamiento con Polars.
Mide tiempos de cada operación para el benchmark.
"""

import polars as pl
import time
import json
from pathlib import Path

RAW_DIR       = Path("../data/raw")
PROCESSED_DIR = Path("../data/processed")
RESULTS_DIR   = Path("../results")
RESULTS_DIR.mkdir(exist_ok=True)

PARQUET_FILE = RAW_DIR / "yellow_tripdata_2024-01.parquet"
ZONES_FILE   = RAW_DIR / "taxi_zone_lookup.csv"


def time_it(label: str, fn, *args, **kwargs):
    """Ejecuta fn y retorna (resultado, tiempo_segundos)."""
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    print(f"  [{label:25s}] {elapsed:.4f}s")
    return result, elapsed


def run_polars_pipeline(parquet_path: Path = PARQUET_FILE) -> dict:
    """
    Pipeline completo en Polars. Retorna diccionario con tiempos.
    """
    timings = {}
    print("\n=== POLARS PIPELINE ===")

    # ── 1. Lectura ───────────────────────────────────────────────
    df, t = time_it("read_parquet", pl.read_parquet, parquet_path)
    timings["read"] = t

    # ── 2. Filtrado ──────────────────────────────────────────────
    def _filter(df):
        return df.filter(
            (pl.col("trip_distance") > 0) &
            (pl.col("trip_distance") <= 100) &
            (pl.col("fare_amount") > 0) &
            (pl.col("tip_amount") >= 0) &
            (pl.col("payment_type") == 1) &
            (pl.col("passenger_count") >= 1)
        )
    df, t = time_it("filter", _filter, df)
    timings["filter"] = t

    # ── 3. Transformación ───────────────────────────────────────
    def _transform(df):
        return df.with_columns([
            pl.col("tpep_pickup_datetime").dt.hour().alias("pickup_hour"),
            pl.col("tpep_pickup_datetime").dt.weekday().alias("pickup_weekday"),
            (
                (pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime"))
                .dt.total_seconds() / 60
            ).cast(pl.Float32).alias("duration_min"),
            (pl.col("tpep_pickup_datetime").dt.weekday() >= 5)
            .cast(pl.Int8).alias("is_weekend"),
        ]).with_columns(
            avg_speed_mph=(
                pl.col("trip_distance") / (pl.col("duration_min") / 60 + 1e-6)
            ).round(2).cast(pl.Float32)
        )
    df, t = time_it("feature_engineering", _transform, df)
    timings["feature_engineering"] = t

    # ── 4. Aggregation ──────────────────────────────────────────
    def _groupby(df):
        return (
            df.group_by(["PULocationID", "pickup_hour"])
              .agg([
                  pl.col("tip_amount").mean().alias("avg_tip"),
                  pl.col("trip_distance").mean().alias("avg_distance"),
                  pl.col("fare_amount").sum().alias("total_fare"),
                  pl.len().alias("trip_count"),
              ])
        )
    agg_df, t = time_it("group_by_aggregation", _groupby, df)
    timings["aggregation"] = t

    # ── 5. Join zonas ───────────────────────────────────────────
    def _join(df):
        zones = pl.read_csv(ZONES_FILE).rename({
            "LocationID": "PULocationID",
            "Borough":    "pickup_borough",
        })
        return df.join(
            zones.select(["PULocationID", "pickup_borough"]),
            on="PULocationID",
            how="left"
        )
    df, t = time_it("join_zones", _join, df)
    timings["join"] = t

    # ── 6. Fill nulls ───────────────────────────────────────────
    def _fill_nulls(df):
        num_cols = [c for c, t in zip(df.columns, df.dtypes)
                    if t in (pl.Float32, pl.Float64, pl.Int32, pl.Int64, pl.Int8)]
        return df.with_columns([
            pl.col(c).fill_null(pl.col(c).median()) for c in num_cols
        ])
    df, t = time_it("fill_nulls", _fill_nulls, df)
    timings["fill_nulls"] = t

    timings["total"] = sum(timings.values())
    timings["rows"]  = len(df)

    print(f"\n  Total Polars: {timings['total']:.4f}s · {timings['rows']:,} filas")
    return timings


if __name__ == "__main__":
    results = run_polars_pipeline()
    out = RESULTS_DIR / "polars_timings.json"

    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Resultados guardados en {out}")