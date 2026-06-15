"""
train_models.py
---------------
Entrena 3 modelos sobre los features generados:
  1. Regresión Lineal (baseline)
  2. Random Forest
  3. XGBoost (Gradient Boosting)

Reporta RMSE, MAE y tiempo de entrenamiento.
"""

import polars as pl
import numpy as np
import json
import time
from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


PROCESSED_DIR = Path("../data/processed")
RESULTS_DIR   = Path("../results")
FIGURES_DIR   = Path("../figures")

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


FEATURE_COLS = [
    "trip_distance", "fare_amount", "duration_min",
    "pickup_hour", "pickup_weekday", "pickup_month",
    "is_rush_hour", "is_weekend", "avg_speed_mph",
    "passenger_count", "PULocationID", "DOLocationID",
    "pickup_borough_id", "zone_avg_tip"
]
TARGET = "tip_amount"


def load_data():
    """Carga train y test desde parquet."""
    train = pl.read_parquet(PROCESSED_DIR / "train_features.parquet")
    test  = pl.read_parquet(PROCESSED_DIR / "test_features.parquet")

    available = [c for c in FEATURE_COLS if c in train.columns]

    X_train = train.select(available).to_numpy()
    y_train = train[TARGET].to_numpy()
    X_test  = test.select(available).to_numpy()
    y_test  = test[TARGET].to_numpy()

    print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")
    return X_train, y_train, X_test, y_test, available


def evaluate(name: str, model, X_train, y_train, X_test, y_test) -> dict:
    """Entrena, predice y calcula métricas."""
    # Entrenamiento
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    # Predicción
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    infer_time = time.perf_counter() - t0

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae  = float(mean_absolute_error(y_test, y_pred))

    result = {
        "model":      name,
        "rmse":       round(rmse, 4),
        "mae":        round(mae, 4),
        "train_time": round(train_time, 4),
        "infer_time": round(infer_time, 4),
    }
    print(f"\n  {name}")
    print(f"    RMSE:        {rmse:.4f}")
    print(f"    MAE:         {mae:.4f}")
    print(f"    Train time:  {train_time:.3f}s")
    return result


def plot_results(results: list[dict]) -> None:
    """Genera gráfica comparativa de modelos."""
    try:
        import matplotlib.pyplot as plt

        names  = [r["model"] for r in results]
        rmses  = [r["rmse"]  for r in results]
        maes   = [r["mae"]   for r in results]
        times  = [r["train_time"] for r in results]

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        fig.suptitle("Comparación de modelos — NYC Taxi Tip Prediction", fontsize=13)

        colors = ["#4a90d9", "#e67e22", "#27ae60"]

        axes[0].bar(names, rmses, color=colors)
        axes[0].set_title("RMSE (menor = mejor)")
        axes[0].set_ylabel("RMSE ($)")

        axes[1].bar(names, maes, color=colors)
        axes[1].set_title("MAE (menor = mejor)")
        axes[1].set_ylabel("MAE ($)")

        axes[2].bar(names, times, color=colors)
        axes[2].set_title("Tiempo de entrenamiento")
        axes[2].set_ylabel("segundos")

        plt.tight_layout()
        out = FIGURES_DIR / "model_comparison.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"\n  Figura guardada: {out}")
        plt.close()
    except ImportError:
        print("  matplotlib no disponible, saltando gráfica.")


def main():
    print("=" * 50)
    print("ENTRENAMIENTO DE MODELOS ML")
    print("=" * 50)

    X_train, y_train, X_test, y_test, features = load_data()

    # Escalar para Regresión Lineal
    scaler  = StandardScaler()
    Xs_train = scaler.fit_transform(X_train)
    Xs_test  = scaler.transform(X_test)

    models = [
        ("Regresión Lineal",
         LinearRegression(n_jobs=-1),
         Xs_train, y_train, Xs_test, y_test),

        ("Random Forest",
         RandomForestRegressor(n_estimators=200, max_depth=12,
                               n_jobs=-1, random_state=42),
         X_train, y_train, X_test, y_test),

        ("XGBoost",
         xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1,
                           tree_method="hist", n_jobs=-1, random_state=42,
                           verbosity=0),
         X_train, y_train, X_test, y_test),
    ]

    results = []
    for name, model, Xtr, ytr, Xte, yte in models:
        r = evaluate(name, model, Xtr, ytr, Xte, yte)
        results.append(r)

    # Resumen
    print("\n=== RESUMEN ===")
    best = min(results, key=lambda x: x["rmse"])
    print(f"Mejor modelo: {best['model']}  (RMSE={best['rmse']}, MAE={best['mae']})")

    # Guardar resultados
    out = RESULTS_DIR / "model_metrics.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Métricas guardadas en {out}")

    plot_results(results)


if __name__ == "__main__":
    main()
