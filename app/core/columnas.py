"""Definición de las columnas de entrada del API (fuente única).

Las 30 columnas son las variables que produce el paso ``history``
(``SalesHistoryFeatures``) del pipeline del Proyecto 2 y que consume el
resto del pipeline (mapeos, imputación, codificación, escalado y modelo).
De esta lista salen el esquema de Pydantic, la documentación de Swagger y
las advertencias del log.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Columna:
    """Metadatos de una columna de entrada.

    Attributes:
        nombre: nombre exacto de la columna en el pipeline.
        tipo: ``"int"`` o ``"float"``.
        admite_nulo: ``True`` si el pipeline imputa el valor nulo.
        descripcion: significado de negocio de la columna.
        valores: valores válidos (texto para la documentación).
    """

    nombre: str
    tipo: str
    admite_nulo: bool
    descripcion: str
    valores: str


_NULO_LAG = "null si el mes m-k es anterior a enero 2013"
_LAGS_PAR = (1, 2, 3, 6, 12)
_LAGS_GRUPO = (1, 2, 12)

COLUMNAS: list[Columna] = [
    Columna(
        "date_block_num",
        "int",
        False,
        "Mes a predecir (m) como número consecutivo: 0 = enero 2013, "
        "33 = octubre 2015, 34 = noviembre 2015.",
        "Entero >= 0 (el historial cubre 0-33; lo usual es 34).",
    ),
    Columna(
        "shop_id",
        "int",
        True,
        "Identificador de la tienda.",
        "Entero 0-59 (tiendas duplicadas ya unificadas). null -> "
        "ciudad y tipo de tienda 'Missing'.",
    ),
    Columna(
        "item_id",
        "int",
        False,
        "Identificador del producto (no entra al modelo; se usa para el "
        "registro y las advertencias).",
        "Entero 0-22169.",
    ),
    Columna(
        "item_category_id",
        "int",
        True,
        "Categoría del producto (debe corresponder al item_id).",
        "Entero 0-83. null -> grupo de categoría 'Missing'.",
    ),
    *[
        Columna(
            f"cnt_lag_{k}",
            "float",
            True,
            f"Unidades vendidas del par tienda-producto {k} mes(es) "
            "antes del mes a predecir (recortadas a [0, 20]).",
            f"0-20; {_NULO_LAG}.",
        )
        for k in _LAGS_PAR
    ],
    *[
        Columna(
            f"item_cnt_lag_{k}",
            "float",
            True,
            f"Promedio de unidades por tienda del producto {k} mes(es) "
            "antes (todas las tiendas).",
            f"0-20; {_NULO_LAG}.",
        )
        for k in _LAGS_PAR
    ],
    *[
        Columna(
            f"cat_cnt_lag_{k}",
            "float",
            True,
            f"Promedio de unidades por par tienda-producto de la "
            f"categoría {k} mes(es) antes.",
            f">= 0 (observado 0-19.2); {_NULO_LAG}.",
        )
        for k in _LAGS_GRUPO
    ],
    *[
        Columna(
            f"shop_cnt_lag_{k}",
            "float",
            True,
            f"Promedio de unidades por producto activo en la tienda "
            f"{k} mes(es) antes.",
            f">= 0 (observado 0-1.8); {_NULO_LAG}.",
        )
        for k in _LAGS_GRUPO
    ],
    *[
        Columna(
            f"shop_cat_cnt_lag_{k}",
            "float",
            True,
            f"Promedio de unidades por producto de la categoría en la "
            f"tienda {k} mes(es) antes.",
            f">= 0 (observado 0-20); {_NULO_LAG}.",
        )
        for k in _LAGS_GRUPO
    ],
    Columna(
        "item_price_last",
        "float",
        True,
        "Último precio medio mensual conocido del producto, en rublos "
        "(solo meses anteriores al mes a predecir).",
        "> 0; null si el producto nunca se ha vendido. Valores sobre "
        "4,999 se acotan (winsorización).",
    ),
    Columna(
        "item_is_new",
        "int",
        False,
        "1 si el producto no tiene ventas antes del mes a predecir.",
        "0 o 1 (1 si y solo si item_age = 0).",
    ),
    Columna(
        "pair_is_new",
        "int",
        False,
        "1 si el par tienda-producto no tiene ventas antes del mes.",
        "0 o 1 (1 si y solo si pair_age = 0).",
    ),
    Columna(
        "item_age",
        "int",
        False,
        "Meses desde la primera venta del producto (0 si es nuevo).",
        "Entero 0-date_block_num.",
    ),
    Columna(
        "pair_age",
        "int",
        False,
        "Meses desde la primera venta del par tienda-producto.",
        "Entero 0-item_age.",
    ),
    Columna(
        "month",
        "int",
        False,
        "Mes del año del mes a predecir (0 = enero, 11 = diciembre).",
        "Entero 0-11 (date_block_num % 12).",
    ),
    Columna(
        "days_in_month",
        "int",
        False,
        "Número de días del mes a predecir.",
        "28, 29, 30 o 31.",
    ),
]

#: Nombres de columna en el orden del pipeline.
NOMBRES: list[str] = [c.nombre for c in COLUMNAS]
#: Columnas que el pipeline imputa si vienen en null.
NULABLES: list[str] = [c.nombre for c in COLUMNAS if c.admite_nulo]
#: Columnas de rezago (lags).
LAGS: list[str] = [c.nombre for c in COLUMNAS if "_lag_" in c.nombre]

#: Fila de ejemplo (tienda 25, producto 2252, noviembre 2015), con los
#: valores reales que devuelve ``/calcular_variables``.
EJEMPLO: dict[str, float | int | None] = {
    "date_block_num": 34,
    "shop_id": 25,
    "item_id": 2252,
    "item_category_id": 30,
    "cnt_lag_1": 4.0,
    "cnt_lag_2": 3.0,
    "cnt_lag_3": 3.0,
    "cnt_lag_6": 3.0,
    "cnt_lag_12": 6.0,
    "item_cnt_lag_1": 2.1591,
    "item_cnt_lag_2": 1.5814,
    "item_cnt_lag_3": 2.1667,
    "item_cnt_lag_6": 1.1364,
    "item_cnt_lag_12": 2.24,
    "cat_cnt_lag_1": 0.5918,
    "cat_cnt_lag_2": 0.7171,
    "cat_cnt_lag_12": 1.0319,
    "shop_cnt_lag_1": 0.9723,
    "shop_cnt_lag_2": 0.9123,
    "shop_cnt_lag_12": 0.9804,
    "shop_cat_cnt_lag_1": 1.6093,
    "shop_cat_cnt_lag_2": 1.3865,
    "shop_cat_cnt_lag_12": 2.4635,
    "item_price_last": 397.5684,
    "item_is_new": 0,
    "pair_is_new": 0,
    "item_age": 34,
    "pair_age": 34,
    "month": 10,
    "days_in_month": 30,
}
