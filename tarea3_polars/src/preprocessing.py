"""
preprocessing.py
----------------
Limpieza y validación del dataset NYC Yellow Taxi.
Usa Polars exclusivamente. Genera train.parquet y test.parquet en data/processed/.
"""

import polars as pl
import time
from pathlib import Path


RAW_DIR = Path("../data/raw")
PROCESSED_DIR = Path("../data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

PARQUET_FILE = RAW_DIR / "yellow_tripdata_2024-01.parquet"
ZONES_FILE   = RAW_DIR / "taxi_zone_lookup.csv"


def load_raw(path: Path) -> pl.DataFrame:
    """Carga el parquet original con Polars."""
    t0 = time.perf_counter()
    df = pl.read_parquet(path)
    elapsed = time.perf_counter() - t0
    print(f"[load]  {len(df):,} filas · {len(df.columns)} columnas · {elapsed:.3f}s")
    return df


def describe_missing(df: pl.DataFrame) -> None:
    """Imprime análisis de valores faltantes."""
    missing = (
        df.null_count()
        .unpivot(variable_name="columna", value_name="nulos")
        .with_columns(
            pct=(pl.col("nulos") / len(df) * 100).round(2)
        )
        .filter(pl.col("nulos") > 0)
        .sort("nulos", descending=True)
    )
    print("\n=== Valores faltantes ===")
    print(missing)


def clean(df: pl.DataFrame) -> pl.DataFrame:
    """Limpieza de datos."""
    t0 = time.perf_counter()

    n_before = len(df)

    df = (
        df
        .drop_nulls(subset=[
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "trip_distance",
            "fare_amount",
            "tip_amount"
        ])
        .filter(
            (pl.col("trip_distance") > 0) &
            (pl.col("trip_distance") <= 100) &
            (pl.col("fare_amount") > 0) &
            (pl.col("tip_amount") >= 0) &
            (pl.col("total_amount") > 0) &
            (pl.col("payment_type") == 1) &
            (pl.col("passenger_count") >= 1) &
            (pl.col("passenger_count") <= 6) &
            (pl.col("tpep_pickup_datetime") < pl.col("tpep_dropoff_datetime"))
        )
    )

    n_after = len(df)
    elapsed = time.perf_counter() - t0
    print(f"\n[clean] {n_before:,} → {n_after:,} filas (eliminados {n_before - n_after:,}) · {elapsed:.3f}s")
    return df


def add_duration(df: pl.DataFrame) -> pl.DataFrame:
    """Duración del viaje."""
    return df.with_columns(
        duration_min=(
            (pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime"))
            .dt.total_seconds() / 60
        ).cast(pl.Float32)
    ).filter(
        (pl.col("duration_min") >= 1) & (pl.col("duration_min") <= 180)
    )


def split_and_save(df: pl.DataFrame, test_frac: float = 0.2) -> None:
    """Split train/test."""
    n = len(df)
    n_test = int(n * test_frac)

    df = df.sample(fraction=1.0, seed=42, shuffle=True)

    train = df.slice(0, n - n_test)
    test  = df.slice(n - n_test, n_test)

    train.write_parquet(PROCESSED_DIR / "train.parquet")
    test.write_parquet(PROCESSED_DIR / "test.parquet")

    print(f"\n[save]  train={len(train):,}  test={len(test):,}")


def main():
    print("=" * 50)
    print("PREPROCESAMIENTO — NYC Yellow Taxi 2024-01")
    print("=" * 50)

    df = load_raw(PARQUET_FILE)

    print("\n=== Estadísticas descriptivas ===")
    print(df.describe())

    describe_missing(df)

    df = clean(df)
    df = add_duration(df)

    print("\n=== Distribución de tip_amount ===")
   
    print(df.select("tip_amount").describe())

    split_and_save(df)
    print("\n✅ Preprocesamiento completado.")


if __name__ == "__main__":
    main()