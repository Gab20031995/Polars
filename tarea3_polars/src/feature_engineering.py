"""
feature_engineering.py
-----------------------
Ingeniería de características usando Polars.
Lee train/test de data/processed/, agrega features, guarda versión enriquecida.
"""

import polars as pl
import time
from pathlib import Path

PROCESSED_DIR = Path("../data/processed")
RAW_DIR       = Path("../data/raw")


def load_zones() -> pl.DataFrame:
    """Carga la tabla de zonas para el join."""
    return pl.read_csv(RAW_DIR / "taxi_zone_lookup.csv").rename({
        "LocationID": "PULocationID",
        "Borough":    "pickup_borough",
        "Zone":       "pickup_zone",
        "service_zone": "pickup_service_zone"
    })


def build_features(df: pl.DataFrame, zones: pl.DataFrame) -> pl.DataFrame:
    """
    Pipeline de feature engineering con Polars.
    """
    t0 = time.perf_counter()

    # 1. Variables temporales
    df = df.with_columns([
        pl.col("tpep_pickup_datetime").dt.hour().alias("pickup_hour"),
        pl.col("tpep_pickup_datetime").dt.weekday().alias("pickup_weekday"),
        pl.col("tpep_pickup_datetime").dt.month().alias("pickup_month"),
        (pl.col("tpep_pickup_datetime").dt.hour().is_between(7, 10) |
         pl.col("tpep_pickup_datetime").dt.hour().is_between(16, 20))
        .cast(pl.Int8).alias("is_rush_hour"),
        (pl.col("tpep_pickup_datetime").dt.weekday() >= 5)
        .cast(pl.Int8).alias("is_weekend"),
    ])

    # 2. Velocidad promedio
    df = df.with_columns(
        avg_speed_mph=(
            pl.col("trip_distance") / (pl.col("duration_min") / 60 + 1e-6)
        ).round(2).cast(pl.Float32)
    ).filter(pl.col("avg_speed_mph") <= 80)

    # 3. Ratio propina
    df = df.with_columns(
        tip_pct=(
            pl.col("tip_amount") / (pl.col("fare_amount") + 1e-6) * 100
        ).round(2).cast(pl.Float32)
    )

    # 4. Join zonas
    df = df.join(
        zones.select(["PULocationID", "pickup_borough", "pickup_zone"]),
        on="PULocationID",
        how="left"
    )

    # 5. Promedio propina por zona
    zone_tip_avg = (
        df.group_by("PULocationID")
          .agg(pl.col("tip_amount").mean().alias("zone_avg_tip"))
    )
    df = df.join(zone_tip_avg, on="PULocationID", how="left")

    # 6. Codificación borough
    borough_map = {
        "Manhattan": 0, "Brooklyn": 1, "Queens": 2,
        "Bronx": 3, "Staten Island": 4, "EWR": 5
    }

    
    df = df.with_columns(
    pickup_borough_id=pl.col("pickup_borough")
    .map_elements(lambda x: borough_map.get(x, -1))
    .cast(pl.Int8)
    )


    elapsed = time.perf_counter() - t0
    print(f"[feature_engineering] {len(df):,} filas · "
          f"{len(df.columns)} columnas · {elapsed:.3f}s")

    return df


FEATURE_COLS = [
    "trip_distance", "fare_amount", "duration_min",
    "pickup_hour", "pickup_weekday", "pickup_month",
    "is_rush_hour", "is_weekend", "avg_speed_mph",
    "passenger_count", "PULocationID", "DOLocationID",
    "pickup_borough_id", "zone_avg_tip"
]

TARGET_COL = "tip_amount"


def select_model_features(df: pl.DataFrame) -> pl.DataFrame:
    """Selecciona columnas para ML."""
    cols = FEATURE_COLS + [TARGET_COL]
    available = [c for c in cols if c in df.columns]
    return df.select(available).drop_nulls()


def main():
    print("=" * 50)
    print("FEATURE ENGINEERING — Polars")
    print("=" * 50)

    zones = load_zones()
    print(f"Zonas cargadas: {len(zones)} registros")

    for split in ["train", "test"]:
        print(f"\n── Procesando {split} ──")

        df = pl.read_parquet(PROCESSED_DIR / f"{split}.parquet")

        df = build_features(df, zones)
        df = select_model_features(df)

        out = PROCESSED_DIR / f"{split}_features.parquet"
        df.write_parquet(out)

        print(f"   Guardado: {out} ({len(df):,} filas)")

    print("\n✅ Feature engineering completado.")


if __name__ == "__main__":
    main()