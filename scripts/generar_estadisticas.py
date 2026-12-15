"""Genera ``app/resources/estadisticas_entrada.json``.

Reconstruye el grid de entrenamiento (meses 0-33, pares tienda-producto
activos con ceros) desde el historial que trae el propio ``.pkl`` y
calcula, sobre una muestra aleatoria, el mínimo, el máximo, la mediana y
percentiles de cada columna de entrada. El API usa el mínimo y el máximo
para advertir valores fuera de rango; la web app usa las medianas como
valores iniciales y los rangos para los sliders.

Uso::

    python scripts/generar_estadisticas.py --muestra 1000000
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from predict_future_sales.features import build_monthly_grid

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from app.core.columnas import NOMBRES  # noqa: E402


def calcular(ruta_modelo: Path, muestra: int, semilla: int) -> dict:
    """Calcula las estadísticas de las columnas de entrada.

    Args:
        ruta_modelo: pipeline completo ``.pkl``.
        muestra: número de filas del grid a muestrear.
        semilla: semilla del muestreo.

    Returns:
        Diccionario serializable a JSON.
    """
    pipeline = joblib.load(ruta_modelo)
    historia = pipeline.named_steps["history"]
    grid = build_monthly_grid(historia.history)
    filas = grid.sample(n=min(muestra, len(grid)), random_state=semilla)
    variables = historia.transform(
        filas[["date_block_num", "shop_id", "item_id"]]
    )
    columnas = {}
    for col in NOMBRES:
        serie = variables[col].astype("float64")
        validos = serie.dropna()
        columnas[col] = {
            "min": float(validos.min()),
            "max": float(validos.max()),
            "mediana": float(validos.median()),
            "media": float(validos.mean()),
            "p01": float(validos.quantile(0.01)),
            "p99": float(validos.quantile(0.99)),
            "pct_nulos": round(float(serie.isna().mean() * 100), 3),
        }
    # El mes a predecir (34) y las antigüedades de 34 meses son válidos
    # aunque el entrenamiento llegue al mes 33: se amplía el máximo.
    siguiente = int(historia.max_block_) + 1
    for col in ("date_block_num", "item_age", "pair_age"):
        columnas[col]["max"] = float(siguiente)
    ventas = historia.history
    ventas = ventas.assign(
        item_category_id=ventas["item_id"].map(historia.cat_map_)
    )
    modas = {
        "shop_id": int(ventas["shop_id"].mode().iloc[0]),
        "item_category_id": int(ventas["item_category_id"].mode().iloc[0]),
    }
    en_categoria = ventas[
        ventas["item_category_id"] == modas["item_category_id"]
    ]
    modas["item_id"] = int(en_categoria["item_id"].mode().iloc[0])
    return {
        "generado": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "fuente": (
            "Grid de entrenamiento (meses 0-33) reconstruido desde el "
            "historial del pipeline; muestra aleatoria"
        ),
        "filas_grid": len(grid),
        "filas_muestra": len(filas),
        "semilla": semilla,
        "ultimo_mes_historial": int(historia.max_block_),
        "modas": modas,
        "columnas": columnas,
    }


def main() -> None:
    """Punto de entrada de la línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modelo", type=Path, default=RAIZ / "models" / "full_pipeline.pkl"
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=RAIZ / "app" / "resources" / "estadisticas_entrada.json",
    )
    parser.add_argument("--muestra", type=int, default=1_000_000)
    parser.add_argument("--semilla", type=int, default=42)
    args = parser.parse_args()
    np.random.seed(args.semilla)
    resultado = calcular(args.modelo, args.muestra, args.semilla)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Estadísticas guardadas en {args.salida}")
    print(pd.DataFrame(resultado["columnas"]).T.round(3).to_string())


if __name__ == "__main__":
    main()
