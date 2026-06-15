# Tarea 3 — Polars vs Pandas Benchmark
### NYC Taxi Trip Records · Análisis de duración y propina

<img width="183" height="103" alt="LOGO ULEAD" src="https://github.com/user-attachments/assets/e2f6c997-a071-41f5-93a1-33cfb5b2fe7e" />

**Curso:** Procesamiento de Datos  
**Profesor:** Johansell Villalobos Cubillo  
**Alumno:** Luis Gabriel Corrales Mora
**Universidad:** LEAD University  
**Fecha:** 2026-06-10

---

## Descripción del problema

Se utiliza el dataset **NYC Yellow Taxi Trip Records** para construir un pipeline completo de análisis de datos y aprendizaje automático. El objetivo predictivo es estimar el **monto de propina** (`tip_amount`) dado el viaje — problema de regresión.

El proyecto compara sistemáticamente el rendimiento de **Polars** vs **Pandas** en cada etapa del pipeline, midiendo tiempos de lectura, filtrado, agregación, joins y feature engineering.

---

## Dataset

| Atributo | Valor |
|---|---|
| Fuente | [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) |
| Archivo usado | Yellow Taxi — Enero 2024 (Parquet) |
| Registros | ~2.9 millones |
| Columnas | 19 |
| Tipo de problema | Regresión |
| Variable objetivo | `tip_amount` |

### Variables principales

| Variable | Tipo | Descripción |
|---|---|---|
| `tpep_pickup_datetime` | datetime | Fecha/hora de recogida |
| `tpep_dropoff_datetime` | datetime | Fecha/hora de bajada |
| `passenger_count` | int | Número de pasajeros |
| `trip_distance` | float | Distancia del viaje (millas) |
| `PULocationID` | int | Zona de recogida |
| `DOLocationID` | int | Zona de bajada |
| `fare_amount` | float | Tarifa base |
| `tip_amount` | float | **Variable objetivo** |
| `total_amount` | float | Total pagado |
| `payment_type` | int | Tipo de pago (1=tarjeta, 2=efectivo) |

### Cómo obtener el dataset

```bash
# Opción 1 — Descarga directa (sin cuenta)
wget https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet \
     -O data/raw/yellow_tripdata_2024-01.parquet

# Opción 2 — Varios meses para experimentos de escalabilidad
for month in 01 02 03; do
  wget https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-${month}.parquet \
       -O data/raw/yellow_tripdata_2024-${month}.parquet
done

# Tabla de zonas (para el join)
wget https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv \
     -O data/raw/taxi_zone_lookup.csv
```

---

## Requisitos de software

- Python 3.10+
- polars >= 0.20
- pandas >= 2.0
- scikit-learn >= 1.4
- xgboost >= 2.0
- lightgbm >= 4.0
- matplotlib >= 3.8
- seaborn >= 0.13
- pyarrow >= 15.0
- psutil >= 5.9
- jupyter >= 1.0

---

## Instalación

```bash
# Clonar el repositorio
git clone <url-del-repositorio>
cd tarea3_polars

# Crear entorno virtual
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
# .venv\Scripts\activate       # Windows

# Instalar dependencias
pip install -r requirements.txt
```

---

## Instrucciones de ejecución

### Opción A — Notebook completo (recomendado)

```bash
jupyter notebook notebooks/analysis.ipynb
```

Ejecutar las celdas en orden. El notebook llama a los módulos en `src/` automáticamente.

### Opción B — Scripts individuales

```bash
# 1. Preprocesamiento
python src/preprocessing.py

# 2. Feature engineering
python src/feature_engineering.py

# 3. Benchmark Polars vs Pandas
python src/polars_pipeline.py
python src/pandas_pipeline.py

# 4. Entrenamiento de modelos
python src/train_models.py

# 5. Experimentos de escalabilidad y lazy execution
python src/experiments.py
```

Los resultados se guardan en `results/` y las figuras en `figures/`.

---

## Estructura del repositorio

```
tarea3_polars/
│
├── data/
│   ├── raw/                        # Datos originales (no versionar)
│   │   ├── yellow_tripdata_2024-01.parquet
│   │   └── taxi_zone_lookup.csv
│   └── processed/                  # Datos limpios generados por preprocessing.py
│       ├── train.parquet
│       └── test.parquet
│
├── notebooks/
│   └── analysis.ipynb              # Notebook principal con análisis completo
│
├── src/
│   ├── polars_pipeline.py          # Pipeline completo en Polars (con timings)
│   ├── pandas_pipeline.py          # Pipeline equivalente en Pandas (con timings)
│   ├── preprocessing.py            # Limpieza y validación de datos
│   ├── feature_engineering.py      # Creación de nuevas variables
│   ├── train_models.py             # Entrenamiento y evaluación de modelos ML
│   └── experiments.py              # Escalabilidad y lazy execution benchmark
│
├── figures/                        # Gráficas generadas
│   ├── benchmark_times.png
│   ├── speedup_by_size.png
│   ├── lazy_vs_eager.png
│   ├── feature_distributions.png
│   └── model_comparison.png
│
├── results/                        # Resultados numéricos en JSON/CSV
│   ├── benchmark_results.json
│   ├── scalability_results.json
│   └── model_metrics.json
│
├── report/
│   └── report.pdf                  # Informe final
│
├── requirements.txt
└── README.md
```

---

## Resumen de resultados

> *Esta sección se completa al finalizar los experimentos.*

| Operación | Pandas (s) | Polars (s) | Speedup |
|---|---|---|---|
| Lectura CSV | — | — | — |
| Filtrado | — | — | — |
| Agregación | — | — | — |
| Join | — | — | — |
| Feature engineering | — | — | — |
| **Total pipeline** | — | — | — |

| Modelo | RMSE | MAE | Tiempo entrenamiento |
|---|---|---|---|
| Regresión Lineal | — | — | — |
| Random Forest | — | — | — |
| Gradient Boosting (XGB) | — | — | — |

---

## Control de versiones

El repositorio refleja el trabajo progresivo de la tarea con commits incrementales por etapa:

- `feat: estructura inicial del proyecto`
- `feat: preprocessing y limpieza de datos`
- `feat: pipeline polars con timings`
- `feat: pipeline pandas equivalente`
- `feat: feature engineering`
- `feat: entrenamiento de modelos ML`
- `feat: experimentos de escalabilidad`
- `docs: informe final`
