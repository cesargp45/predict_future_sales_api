# API de predicción — Predict Future Sales

API REST (FastAPI + Uvicorn + Pydantic) que expone el **pipeline completo**
del Proyecto 2 (`models/full_pipeline.pkl`) para estimar las **unidades
vendidas en el mes** (`item_cnt_month`) de un par tienda-producto de la
cadena 1C Company (competencia *Predict Future Sales* de Kaggle).

Forma parte del Proyecto 3 de Product Development. Hay tres repositorios
**independientes**:

| Pieza | Repositorio | Rol |
|---|---|---|
| Investigación | [predict-future-sales](https://github.com/cesargp45/predict-future-sales) | EDA, pipeline, torneo de modelos; genera el `.pkl` |
| **API (este repo)** | [predict_future_sales_api](https://github.com/cesargp45/predict_future_sales_api) | Sirve el modelo por HTTP (puerto 8000) |
| Web app | [predict_future_sales_webapp](https://github.com/cesargp45/predict_future_sales_webapp) | Dashboard + formularios de predicción (puerto 8501) |

**Equipo:** César García, Sergio Ruano y Dorotthy Estrada.

---

## 1. Levantar el API

Requisitos: Python 3.12 y acceso a internet la primera vez (el paquete
del repo de entrenamiento se instala desde GitHub).

```bash
cd predict_future_sales_api
# (opcional) entorno aislado
conda create -n predict-future-sales-api python=3.12 -y
conda activate predict-future-sales-api

pip install -r requirements.txt
uvicorn app.main:app --reload        # http://127.0.0.1:8000
```

* Documentación interactiva (Swagger): <http://127.0.0.1:8000/docs>
* El pipeline se carga **una sola vez** al iniciar (evento `lifespan`,
  ~4 s). Después, una predicción tarda ~100 ms y un lote de 1,000 filas
  menos de 1 s.

### Pruebas y estilo

```bash
pip install -r requirements-dev.txt
pytest -q                   # 18 pruebas contra el modelo real
ruff check . && ruff format --check .   # PEP 8, líneas de 79 caracteres
```

## 2. Archivo del modelo

`models/full_pipeline.pkl` (24.6 MB) **se incluye en el repositorio**, así
que no hay que descargarlo. Es el mismo archivo que produce el notebook
`04_model_training_n_tunning` del repo de entrenamiento (Random Forest
reentrenado con los meses 0-33). Para actualizarlo cuando se reentrene:

```bash
# desde una copia local del repo de entrenamiento
python scripts/sincronizar_modelo.py --local "../Predict Future Sales"
# o descargándolo de GitHub (rama o commit)
python scripts/sincronizar_modelo.py --ref main

# luego, regenerar las estadísticas de referencia de las columnas
python scripts/generar_estadisticas.py
```

El `.pkl` contiene transformadores propios (`SalesHistoryFeatures`,
`Mapper`, `DtypeDowncaster`) definidos en el paquete
`predict_future_sales`. Para deserializarlo, `requirements.txt` instala ese
paquete desde GitHub fijado al commit `5ebc265` (sin copiar código). Las
versiones de scikit-learn 1.9.1, feature-engine 1.9.4, numpy 2.5.4,
pandas 3.1.1 y joblib 1.6.0 son las mismas del entrenamiento.

## 3. Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/predict_one_row` | Predice las ventas mensuales de **un** par tienda-producto |
| `POST` | `/predict_multiple_rows` | Predice de **1 a 1,000** pares (arreglo JSON sin llave) |
| `GET` | `/health` | Indica que el API está activo y el modelo cargado |
| `POST` | `/calcular_variables` | *(apoyo)* Arma las 30 variables de una combinación desde el historial real |
| `GET` | `/esquema_entrada` | *(apoyo)* Columnas, descripciones y rangos observados |

### Ejemplo con `curl`

```bash
curl -X POST http://127.0.0.1:8000/predict_one_row \
  -H "Content-Type: application/json" \
  -d '{"date_block_num": 34, "shop_id": 25, "item_id": 2252,
       "item_category_id": 30,
       "cnt_lag_1": 4, "cnt_lag_2": 3, "cnt_lag_3": 3, "cnt_lag_6": 3,
       "cnt_lag_12": 6,
       "item_cnt_lag_1": 2.1591, "item_cnt_lag_2": 1.5814,
       "item_cnt_lag_3": 2.1667, "item_cnt_lag_6": 1.1364,
       "item_cnt_lag_12": 2.24,
       "cat_cnt_lag_1": 0.5918, "cat_cnt_lag_2": 0.7171,
       "cat_cnt_lag_12": 1.0319,
       "shop_cnt_lag_1": 0.9723, "shop_cnt_lag_2": 0.9123,
       "shop_cnt_lag_12": 0.9804,
       "shop_cat_cnt_lag_1": 1.6093, "shop_cat_cnt_lag_2": 1.3865,
       "shop_cat_cnt_lag_12": 2.4635,
       "item_price_last": 397.5684,
       "item_is_new": 0, "pair_is_new": 0, "item_age": 34, "pair_age": 34,
       "month": 10, "days_in_month": 30}'
```

Respuesta (200):

```json
{
  "uuid": "2d53e355-1adb-489a-a201-144f6b7dc76d",
  "item_cnt_month": 3.2584,
  "timestamp": "2026-12-14 19:41:58"
}
```

Lote (el cuerpo es un **arreglo** con las mismas filas):

```bash
curl -X POST http://127.0.0.1:8000/predict_multiple_rows \
  -H "Content-Type: application/json" \
  -d '[{...fila 1...}, {...fila 2...}]'
```

```json
[
  {"uuid": "e2bd...", "item_cnt_month": 3.2584,
   "timestamp": "2026-12-14 19:41:58", "error": null},
  {"uuid": "c18e...", "item_cnt_month": null,
   "timestamp": "2026-12-14 19:41:58",
   "error": "La columna 'shop_id' debe ser numérica; se recibió el texto 'veinte'."}
]
```

Variables de una combinación desde el historial (lo usa la web app):

```bash
curl -X POST http://127.0.0.1:8000/calcular_variables \
  -H "Content-Type: application/json" \
  -d '{"shop_id": 25, "item_id": 2252, "date_block_num": 34}'
```

## 4. Formato de entrada

Un **objeto JSON plano** con las **30 columnas que espera el pipeline**:
son las variables que define el Proyecto 2 (las que genera el paso
`history`, `SalesHistoryFeatures`, a partir de mes, tienda y producto).
El API recibe esas 30 variables y aplica el resto del pipeline del `.pkl`
sin modificarlo: mapeos (ciudad, tipo de tienda, grupo de categoría),
indicadores de faltante, imputación, codificación, winsorización,
logaritmo, escalado y Random Forest.

* **Todas las columnas son obligatorias** y deben venir en el JSON. Las
  que dicen "Sí (se imputa)" pueden venir en `null`: el pipeline las
  imputa (mediana del entrenamiento para lags y precio; categoría
  `Missing` para tienda y categoría).
* Las columnas **adicionales se ignoran**.
* `m` = mes a predecir (`date_block_num`); `k` = rezago en meses.

| # | Columna | Descripción | Tipo | ¿Admite null? | Valores válidos |
|---|---|---|---|---|---|
| 1 | `date_block_num` | Mes a predecir (m) como número consecutivo: 0 = enero 2013, 33 = octubre 2015, 34 = noviembre 2015. | entero | No | Entero >= 0 (el historial cubre 0-33; lo usual es 34). |
| 2 | `shop_id` | Identificador de la tienda. | entero | Sí (se imputa) | Entero 0-59 (tiendas duplicadas ya unificadas). null -> ciudad y tipo de tienda 'Missing'. |
| 3 | `item_id` | Identificador del producto (no entra al modelo; se usa para el registro y las advertencias). | entero | No | Entero 0-22169. |
| 4 | `item_category_id` | Categoría del producto (debe corresponder al item_id). | entero | Sí (se imputa) | Entero 0-83. null -> grupo de categoría 'Missing'. |
| 5 | `cnt_lag_1` | Unidades vendidas del par tienda-producto 1 mes(es) antes del mes a predecir (recortadas a [0, 20]). | decimal | Sí (se imputa) | 0-20; null si el mes m-k es anterior a enero 2013. |
| 6 | `cnt_lag_2` | Unidades vendidas del par tienda-producto 2 mes(es) antes del mes a predecir (recortadas a [0, 20]). | decimal | Sí (se imputa) | 0-20; null si el mes m-k es anterior a enero 2013. |
| 7 | `cnt_lag_3` | Unidades vendidas del par tienda-producto 3 mes(es) antes del mes a predecir (recortadas a [0, 20]). | decimal | Sí (se imputa) | 0-20; null si el mes m-k es anterior a enero 2013. |
| 8 | `cnt_lag_6` | Unidades vendidas del par tienda-producto 6 mes(es) antes del mes a predecir (recortadas a [0, 20]). | decimal | Sí (se imputa) | 0-20; null si el mes m-k es anterior a enero 2013. |
| 9 | `cnt_lag_12` | Unidades vendidas del par tienda-producto 12 mes(es) antes del mes a predecir (recortadas a [0, 20]). | decimal | Sí (se imputa) | 0-20; null si el mes m-k es anterior a enero 2013. |
| 10 | `item_cnt_lag_1` | Promedio de unidades por tienda del producto 1 mes(es) antes (todas las tiendas). | decimal | Sí (se imputa) | 0-20; null si el mes m-k es anterior a enero 2013. |
| 11 | `item_cnt_lag_2` | Promedio de unidades por tienda del producto 2 mes(es) antes (todas las tiendas). | decimal | Sí (se imputa) | 0-20; null si el mes m-k es anterior a enero 2013. |
| 12 | `item_cnt_lag_3` | Promedio de unidades por tienda del producto 3 mes(es) antes (todas las tiendas). | decimal | Sí (se imputa) | 0-20; null si el mes m-k es anterior a enero 2013. |
| 13 | `item_cnt_lag_6` | Promedio de unidades por tienda del producto 6 mes(es) antes (todas las tiendas). | decimal | Sí (se imputa) | 0-20; null si el mes m-k es anterior a enero 2013. |
| 14 | `item_cnt_lag_12` | Promedio de unidades por tienda del producto 12 mes(es) antes (todas las tiendas). | decimal | Sí (se imputa) | 0-20; null si el mes m-k es anterior a enero 2013. |
| 15 | `cat_cnt_lag_1` | Promedio de unidades por par tienda-producto de la categoría 1 mes(es) antes. | decimal | Sí (se imputa) | >= 0 (observado 0-19.2); null si el mes m-k es anterior a enero 2013. |
| 16 | `cat_cnt_lag_2` | Promedio de unidades por par tienda-producto de la categoría 2 mes(es) antes. | decimal | Sí (se imputa) | >= 0 (observado 0-19.2); null si el mes m-k es anterior a enero 2013. |
| 17 | `cat_cnt_lag_12` | Promedio de unidades por par tienda-producto de la categoría 12 mes(es) antes. | decimal | Sí (se imputa) | >= 0 (observado 0-19.2); null si el mes m-k es anterior a enero 2013. |
| 18 | `shop_cnt_lag_1` | Promedio de unidades por producto activo en la tienda 1 mes(es) antes. | decimal | Sí (se imputa) | >= 0 (observado 0-1.8); null si el mes m-k es anterior a enero 2013. |
| 19 | `shop_cnt_lag_2` | Promedio de unidades por producto activo en la tienda 2 mes(es) antes. | decimal | Sí (se imputa) | >= 0 (observado 0-1.8); null si el mes m-k es anterior a enero 2013. |
| 20 | `shop_cnt_lag_12` | Promedio de unidades por producto activo en la tienda 12 mes(es) antes. | decimal | Sí (se imputa) | >= 0 (observado 0-1.8); null si el mes m-k es anterior a enero 2013. |
| 21 | `shop_cat_cnt_lag_1` | Promedio de unidades por producto de la categoría en la tienda 1 mes(es) antes. | decimal | Sí (se imputa) | >= 0 (observado 0-20); null si el mes m-k es anterior a enero 2013. |
| 22 | `shop_cat_cnt_lag_2` | Promedio de unidades por producto de la categoría en la tienda 2 mes(es) antes. | decimal | Sí (se imputa) | >= 0 (observado 0-20); null si el mes m-k es anterior a enero 2013. |
| 23 | `shop_cat_cnt_lag_12` | Promedio de unidades por producto de la categoría en la tienda 12 mes(es) antes. | decimal | Sí (se imputa) | >= 0 (observado 0-20); null si el mes m-k es anterior a enero 2013. |
| 24 | `item_price_last` | Último precio medio mensual conocido del producto, en rublos (solo meses anteriores al mes a predecir). | decimal | Sí (se imputa) | > 0; null si el producto nunca se ha vendido. Valores sobre 4,999 se acotan (winsorización). |
| 25 | `item_is_new` | 1 si el producto no tiene ventas antes del mes a predecir. | entero | No | 0 o 1 (1 si y solo si item_age = 0). |
| 26 | `pair_is_new` | 1 si el par tienda-producto no tiene ventas antes del mes. | entero | No | 0 o 1 (1 si y solo si pair_age = 0). |
| 27 | `item_age` | Meses desde la primera venta del producto (0 si es nuevo). | entero | No | Entero 0-date_block_num. |
| 28 | `pair_age` | Meses desde la primera venta del par tienda-producto. | entero | No | Entero 0-item_age. |
| 29 | `month` | Mes del año del mes a predecir (0 = enero, 11 = diciembre). | entero | No | Entero 0-11 (date_block_num % 12). |
| 30 | `days_in_month` | Número de días del mes a predecir. | entero | No | 28, 29, 30 o 31. |

## 5. Respuestas y errores

| Código | Cuándo | Cuerpo |
|---|---|---|
| 200 | Predicción correcta | `uuid`, `item_cnt_month`, `timestamp` (`YYYY-MM-DD HH:MM:SS`) |
| 200 (lote) | Siempre que el cuerpo sea un arreglo de 1 a 1,000 | Lista en el **mismo orden** de la entrada; cada fila con `uuid`, `item_cnt_month` (o `null`), `timestamp` (igual para todo el lote) y `error` (`null` o el motivo) |
| 422 | Falta una columna obligatoria, una numérica trae texto (o booleano), un entero trae decimales, NaN/infinito o `null` en una columna que no lo admite | `{"detail": ["motivo en español", ...]}` |
| 422 (lote) | El cuerpo no es arreglo, está vacío o tiene más de 1,000 pares | `{"detail": ["motivo"]}` |
| 500 | El modelo generó un valor no numérico o infinito | `{"detail": ["El modelo generó..."]}` |

La predicción se recorta a **[0, 20]**, el mismo rango en que se entrenó y
evalúa el objetivo (Kaggle); si el modelo se saliera de ese rango queda
registrado en el log.

## 6. Registro (logs)

Cada solicitud se guarda en `logs/api.log` (rota a 5 MB) con su `uuid`
(también se devuelve en la cabecera `X-Request-ID`). En el lote cada fila
tiene su propio `uuid` y se registra junto al `uuid` del lote.

El API **no rechaza valores raros ni valida la coherencia entre
columnas** (eso lo hace la web app): solo advierte en el log y responde.
Advertencias que se registran:

* Tienda no vista en el entrenamiento o sin ventas en el historial.
* Producto fuera del catálogo o sin ventas en el historial.
* Categoría no vista en el entrenamiento.
* Valores imputados (columnas que llegaron en `null`).
* Precio sobre el tope de winsorización (4,999).
* Valores fuera del rango observado en el entrenamiento
  (`app/resources/estadisticas_entrada.json`).
* Predicción fuera del rango esperado [0, 20].

Ejemplo:

```text
2026-12-14 19:41:58 | WARNING  | uuid=1f0c... | shop_id=70 no visto en el entrenamiento
2026-12-14 19:41:58 | WARNING  | uuid=1f0c... | valores imputados por el pipeline: ['item_price_last']
2026-12-14 19:41:58 | INFO     | uuid=1f0c... | predict_one_row | shop_id=70 item_id=2252 mes=34 -> item_cnt_month=2.9
2026-12-14 19:41:58 | INFO     | uuid=1f0c... | POST /predict_one_row -> 200 (96 ms)
```

## 7. Estructura

```text
predict_future_sales_api/
├── app/
│   ├── main.py                 # FastAPI, lifespan (carga única), middleware de log, errores
│   ├── api/
│   │   ├── prediccion.py       # /predict_one_row y /predict_multiple_rows
│   │   └── utilidades.py       # /health, /calcular_variables, /esquema_entrada
│   ├── core/
│   │   ├── columnas.py         # definición única de las 30 columnas
│   │   ├── config.py           # rutas (sobrescribibles con SALES_API_*)
│   │   ├── errores.py          # mensajes 422 en español
│   │   └── registro.py         # logs/api.log
│   ├── schemas/prediccion.py   # modelos de Pydantic
│   ├── services/modelo.py      # ServicioModelo: carga, predicción, advertencias
│   └── resources/estadisticas_entrada.json
├── models/full_pipeline.pkl    # pipeline del Proyecto 2
├── scripts/
│   ├── sincronizar_modelo.py   # actualizar el .pkl
│   └── generar_estadisticas.py # rangos y medianas de las columnas
├── tests/test_api.py           # pytest contra el modelo real
├── logs/                       # api.log (ignorado por git)
├── requirements.txt            # versiones fijas
└── requirements-dev.txt        # pytest, httpx, ruff
```

Variables de entorno opcionales: `SALES_API_RUTA_MODELO`,
`SALES_API_RUTA_ESTADISTICAS` y `SALES_API_RUTA_LOG`.
