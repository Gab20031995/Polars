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

| Operación | Pandas (s) | Polars (s) | Speedup |
|---|---|---|---|
| Lectura Parquet | 0.5023 | 0.2422 | 2.07x |
| Filtrado | 0.4735 | 0.0853 | 5.55x |
| Agregación | 0.2330 | 0.1490 | 1.56x |
| Join | 0.3459 | 0.0655 | 5.28x |
| Feature engineering | 0.2426 | 0.0768 | 3.16x |
| **Total pipeline** | **2.6000** | **0.7500** | **3.50x** |

| Modelo | RMSE | MAE | Tiempo entrenamiento |
|---|---|---|---|
| Regresión Lineal | 2.4057 | 1.2941 | 0.78s |
| Random Forest | 2.2746 | 1.1893 | 686.6s |
| Gradient Boosting (XGB) | 2.2773 | 1.1947 | 25.7s |

---

Análisis de Resultados
1. ¿Qué ventajas observó al utilizar Polars? Polars demostró ser consistentemente más rápido que Pandas en todas las operaciones del pipeline (3.5x más rápido en el total). Las ventajas más notables fueron:

Ejecución paralela automática aprovechando los 4 núcleos físicos (8 lógicos) sin ninguna configuración adicional.

Expresiones vectorizadas que permiten encadenar operaciones de forma legible y eficiente con pl.col().

Menor consumo de memoria gracias al almacenamiento columnar basado en Apache Arrow.

2. ¿Qué operaciones obtuvieron el mayor speedup? Las tres operaciones con mayor ganancia fueron fill_nulls (6.1x), filter (5.6x) y join (5.3x). Estas son operaciones que Polars paraleliza a nivel de columna de forma nativa; Pandas las ejecuta secuencialmente.

3. ¿En cuáles operaciones la diferencia fue pequeña? La lectura del parquet (2.07x) y la agregación group_by (1.56x) fueron donde menor diferencia hubo. La lectura está limitada por el I/O del disco y la descompresión (operaciones delegadas a PyArrow en ambos). La agregación mostró poca ganancia porque el group_by sobre ~265 zonas únicas es un problema pequeño donde el overhead de iniciar los hilos paralelos compite con el trabajo real.

4. ¿Qué beneficios aporta Lazy Execution? El experimento mostró un Speedup de 1.61x utilizando Lazy Execution (Eager: 0.3286s vs Lazy: 0.2046s). El modo Lazy construye un plan de consulta optimizado antes de ejecutar cualquier operación, permitiendo reordenar filtros para reducir filas lo antes posible, eliminar columnas innecesarias y fusionar operaciones.

5. ¿Qué limitaciones encontró en Polars? * Curva de aprendizaje: La API es diferente a Pandas y requiere acostumbrarse.

Sin índices de fila: Polars no tiene el concepto de índice, complicando el acceso posicional o reindex.

Integración con scikit-learn: Requiere conversión explícita con .to_numpy().

Ecosistema menos maduro: Librerías como seaborn y statsmodels no aceptan Polars directamente.

6. ¿Qué ventajas mantiene Pandas? * Ecosistema amplio: Compatibilidad nativa con la mayoría de librerías de data science.

Documentación y comunidad: Mayor cantidad de ejemplos y soporte.

Sistema de índices: Facilita operaciones temporales y lookups por etiqueta.

Familiaridad: Reduce el tiempo de onboarding en equipos existentes.

7. ¿La aceleración observada justifica migrar un proyecto existente? Depende del contexto. En este proyecto la diferencia es de menos de 2 segundos absolutos. En entornos productivos con miles de ejecuciones o cientos de millones de filas, sí se justifica plenamente por ahorro en tiempo y costo computacional.

Recomendación: Adoptar Polars para proyectos nuevos de datos grandes. Migrar proyectos existentes solo si los tiempos de procesamiento son un cuello de botella real.

8. ¿Cómo afecta el tamaño del dataset al beneficio? El speedup crece con el tamaño del dataset. En la muestra del 25% fue de 2.14x, escalando a 3.96x en el 75%, debido a que hay más trabajo para distribuir entre los núcleos y el paralelismo de Polars se aprovecha mejor.

9. ¿Qué modelo produjo el mejor desempeño predictivo? El Random Forest obtuvo el menor RMSE ($2.27) y MAE ($1.19). Sin embargo, su tiempo de entrenamiento fue de ~11 minutos, frente a los apenas 25.7 segundos de XGBoost, el cual logró resultados prácticamente idénticos. XGBoost es el mejor balance entre rendimiento predictivo y eficiencia computacional. Ambos superaron a la Regresión Lineal (RMSE=2.41), confirmando la no linealidad del problema.

10. ¿Qué recomendaciones daría para proyectos futuros? 1. Adoptar Polars desde el inicio en proyectos con >500k registros.
2. Usar Lazy Execution (scan_parquet / scan_csv) siempre que sea posible.
3. Mantener Pandas solo para visualización y entrega a ML (scikit-learn/seaborn).
4. Preferir XGBoost sobre Random Forest por su velocidad de entrenamiento.
5. Incluir variables temporales (hora, día de la semana, mes) para problemas de transporte/retail.
6. Realizar benchmarks por operación para identificar verdaderos cuellos de botella.

Conclusiones
Este proyecto implementó un pipeline completo de ciencia de datos sobre el dataset NYC Yellow Taxi Trip Records (Enero 2024), con 2,964,624 registros originales reducidos a ~2.27M tras limpieza, utilizando Polars y Pandas en paralelo para comparación de rendimiento.

Resultado principal del benchmark: Polars completó el pipeline completo en 0.75 segundos frente a los 2.60 segundos de Pandas, logrando un speedup de 3.5x en el mismo hardware (4 núcleos físicos, 16.9 GB RAM). Las operaciones con mayor ganancia fueron fill_nulls (6.1x), filter (5.6x) y join (5.3x). Lazy Execution aportó adicionalmente un speedup de 1.61x sobre el modo eager de Polars.

Escalabilidad: El speedup creció de 2.14x (25% datos) hasta 3.96x (75%), confirmando que la ventaja de Polars se amplifica con el volumen de datos.

Desempeño de modelos: Random Forest obtuvo el mejor RMSE ($2.2746) y MAE ($1.1893), pero XGBoost logró resultados prácticamente idénticos (RMSE=2.2773) en solo 25.7s vs 686s del Random Forest. XGBoost es el modelo recomendado por su balance entre precisión y eficiencia.

Recomendación general: Para proyectos de ciencia de datos con datasets medianos a grandes (>500k registros), Polars es la herramienta de preprocesamiento superior. La estrategia óptima es usar Polars con Lazy Execution para ETL, convertir a NumPy solo en el momento del entrenamiento, y preferir XGBoost sobre Random Forest cuando el tiempo de entrenamiento sea un factor importante.


## Control de versiones

El repositorio refleja el trabajo progresivo de la tarea con commits incrementales por etapa:

- `feat: estructura inicial del proyecto`
- `feat: feature engineering`
- `feat: entrenamiento de modelos ML`
- `feat: análisis`
- `docs: informe final`
