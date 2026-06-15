"""
experiments.py
--------------
Experimentos de benchmarking:
  1. Escalabilidad con tamaño de datos (25 / 50 / 75 / 100%)
  2. Lazy Execution: pl.read_csv vs pl.scan_csv().collect()

Genera figuras en figures/ y resultados en results/.
"""

import polars as pl
import pandas as pd
import time
import json
import psutil
import os
from pathlib import Path

# ✅ CORRECCIÓN DE RUTAS
RAW_DIR     = Path("../data/raw")
RESULTS_DIR = Path("../results")
FIGURES_DIR = Path("../figures")

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

PARQUET_FILE = RAW_DIR / "yellow_tripdata_2024-01.parquet"
ZONES_FILE   = RAW_DIR / "taxi_zone_lookup.csv"


# ═══════════════════════════════════════════════════════════════
# SISTEMA
# ═══════════════════════════════════════════════════════════════

def system_info() -> dict:
    info = {
        "cpu_cores_logical":  psutil.cpu_count(logical=True),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "ram_gb":             round(psutil.virtual_memory().total / 1e9, 1),
        "dataset_file":       str(PARQUET_FILE),
    }
    print("\n=== SISTEMA ===")
    for k, v in info.items():
        print(f"  {k}: {v}")
    return info


# ═══════════════════════════════════════════════════════════════
# PIPELINES
# ═══════════════════════════════════════════════════════════════

def polars_mini_pipeline(df: pl.DataFrame) -> pl.DataFrame:
    zones = pl.read_csv(ZONES_FILE).rename({
        "LocationID": "PULocationID",
        "Borough": "pickup_borough"
    })

    return (
        df
        .filter(
            (pl.col("trip_distance") > 0) &
            (pl.col("fare_amount") > 0) &
            (pl.col("payment_type") == 1)
        )
        .with_columns([
            pl.col("tpep_pickup_datetime").dt.hour().alias("pickup_hour"),
            (
                (pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime"))
                .dt.total_seconds() / 60
            ).cast(pl.Float32).alias("duration_min"),
        ])
        .group_by("PULocationID")
        .agg([
            pl.col("tip_amount").mean().alias("avg_tip"),
            pl.len().alias("trip_count"),
        ])
        .join(
            zones.select(["PULocationID", "pickup_borough"]),
            on="PULocationID",
            how="left"
        )
    )


def pandas_mini_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    zones = pd.read_csv(ZONES_FILE).rename(columns={
        "LocationID": "PULocationID",
        "Borough": "pickup_borough"
    })

    df = df[
        (df["trip_distance"] > 0) &
        (df["fare_amount"] > 0) &
        (df["payment_type"] == 1)
    ].copy()

    df["pickup_hour"]  = df["tpep_pickup_datetime"].dt.hour
    df["duration_min"] = (
        (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"])
        .dt.total_seconds() / 60
    ).astype("float32")

    agg = df.groupby("PULocationID").agg(
        avg_tip=("tip_amount", "mean"),
        trip_count=("tip_amount", "count"),
    ).reset_index()

    return agg.merge(
        zones[["PULocationID", "pickup_borough"]],
        on="PULocationID",
        how="left"
    )


# ═══════════════════════════════════════════════════════════════
# EXPERIMENTO 1 — ESCALABILIDAD
# ═══════════════════════════════════════════════════════════════

def experiment_scalability() -> list[dict]:
    print("\n" + "=" * 50)
    print("EXPERIMENTO 1 — Escalabilidad")
    print("=" * 50)

    full_pl = pl.read_parquet(PARQUET_FILE)
    full_pd = full_pl.to_pandas()

    n = len(full_pl)
    fractions = [0.25, 0.50, 0.75, 1.00]

    results = []

    for frac in fractions:
        n_rows = int(n * frac)

        subset_pl = full_pl.slice(0, n_rows)
        subset_pd = full_pd.iloc[:n_rows].copy()

        print(f"\n── {int(frac*100)}% → {n_rows:,} filas ──")

        t0 = time.perf_counter()
        polars_mini_pipeline(subset_pl)
        t_polars = time.perf_counter() - t0

        t0 = time.perf_counter()
        pandas_mini_pipeline(subset_pd)
        t_pandas = time.perf_counter() - t0

        speedup = round(t_pandas / t_polars, 2)

        print(f"  Polars: {t_polars:.4f}s | Pandas: {t_pandas:.4f}s | Speedup: {speedup}x")

        results.append({
            "fraction": frac,
            "n_rows": n_rows,
            "polars_s": round(t_polars, 4),
            "pandas_s": round(t_pandas, 4),
            "speedup": speedup,
        })

    return results


# ═══════════════════════════════════════════════════════════════
# EXPERIMENTO 2 — LAZY VS EAGER
# ═══════════════════════════════════════════════════════════════

def experiment_lazy_execution() -> dict:
    print("\n" + "=" * 50)
    print("EXPERIMENTO 2 — Lazy vs Eager")
    print("=" * 50)

    t0 = time.perf_counter()
    pl.read_parquet(PARQUET_FILE)\
      .filter(pl.col("payment_type") == 1)\
      .group_by("PULocationID")\
      .agg(pl.col("tip_amount").mean())
    t_eager = time.perf_counter() - t0

    t0 = time.perf_counter()
    pl.scan_parquet(PARQUET_FILE)\
      .filter(pl.col("payment_type") == 1)\
      .group_by("PULocationID")\
      .agg(pl.col("tip_amount").mean())\
      .collect()
    t_lazy = time.perf_counter() - t0

    speedup = round(t_eager / t_lazy, 2)

    print(f"\n  Eager: {t_eager:.4f}s")
    print(f"  Lazy:  {t_lazy:.4f}s")
    print(f"  Speedup: {speedup}x")

    return {
        "eager_s": round(t_eager, 4),
        "lazy_s": round(t_lazy, 4),
        "speedup": speedup,
    }


# ═══════════════════════════════════════════════════════════════
# FIGURAS
# ═══════════════════════════════════════════════════════════════

def plot_scalability(data: list[dict]) -> None:
    import matplotlib.pyplot as plt

    fracs   = [d["fraction"] * 100 for d in data]
    t_pol   = [d["polars_s"] for d in data]
    t_pan   = [d["pandas_s"] for d in data]
    speedup = [d["speedup"]  for d in data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Escalabilidad — Polars vs Pandas", fontsize=12)

    ax1.plot(fracs, t_pan, "o-", label="Pandas")
    ax1.plot(fracs, t_pol, "s-", label="Polars")
    ax1.set_title("Tiempo")
    ax1.set_xlabel("% dataset")
    ax1.set_ylabel("Segundos")
    ax1.legend()
    ax1.grid()

    ax2.bar(fracs, speedup)
    ax2.set_title("Speedup (Pandas / Polars)")
    ax2.set_xlabel("% dataset")
    ax2.set_ylabel("x veces")
    ax2.grid()

    plt.tight_layout()
    out = FIGURES_DIR / "speedup_by_size.png"
    plt.savefig(out)
    print(f"Figura guardada: {out}")
    plt.show()


def plot_lazy(data: dict) -> None:
    import matplotlib.pyplot as plt

    labels = ["Eager", "Lazy"]
    times  = [data["eager_s"], data["lazy_s"]]

    plt.bar(labels, times)
    plt.title(f"Lazy vs Eager (speedup: {data['speedup']}x)")
    plt.ylabel("Segundos")

    out = FIGURES_DIR / "lazy_vs_eager.png"
    plt.savefig(out)
    print(f"Figura guardada: {out}")
    plt.show()

