"""Servicio del modelo: carga única del pipeline, predicción y advertencias.

El archivo ``full_pipeline.pkl`` del Proyecto 2 se usa sin modificar. Su
primer paso (``history``) convierte ``(date_block_num, shop_id, item_id)``
en las 30 variables de historia; el API recibe esas 30 variables y las
pasa al resto del pipeline (``pipeline[1:]``). El paso ``history`` se
reutiliza en ``/calcular_variables`` para que la web app pueda completar
el historial real de una combinación.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from app.core.columnas import LAGS, NOMBRES, NULABLES
from app.core.errores import ErrorPrediccion


def _huella(ruta: Path) -> str:
    """Calcula los primeros 12 caracteres del SHA-256 de un archivo.

    Args:
        ruta: archivo a resumir.

    Returns:
        Huella corta que identifica la versión del modelo.
    """
    sha = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1 << 20), b""):
            sha.update(bloque)
    return sha.hexdigest()[:12]


class ServicioModelo:
    """Envuelve el pipeline cargado una sola vez al iniciar el API."""

    def __init__(self) -> None:
        """Crea el servicio vacío; el modelo se carga con ``cargar``."""
        self._pipeline: Pipeline | None = None
        self._modelo: Pipeline | None = None
        self._historia: Any = None
        self._estadisticas: dict[str, dict[str, float]] = {}
        self.version = ""
        self.nombre_modelo = ""
        self.ultimo_mes = -1

    @property
    def cargado(self) -> bool:
        """Indica si el pipeline está listo para predecir."""
        return self._modelo is not None

    def cargar(self, ruta_modelo: Path, ruta_estadisticas: Path) -> None:
        """Carga el pipeline y las estadísticas de referencia.

        Args:
            ruta_modelo: archivo ``.pkl`` del pipeline completo.
            ruta_estadisticas: JSON con mínimo y máximo observados por
                columna (``scripts/generar_estadisticas.py``).

        Raises:
            FileNotFoundError: si no existe el archivo del modelo.
        """
        pipeline = joblib.load(ruta_modelo)
        modelo_final = pipeline.steps[-1][1]
        # Una fila o un lote pequeño se predicen más rápido sin hilos.
        modelo_final.set_params(n_jobs=1)
        self._pipeline = pipeline
        self._historia = pipeline.named_steps["history"]
        self._modelo = Pipeline(pipeline.steps[1:])
        self.version = _huella(ruta_modelo)
        self.nombre_modelo = type(modelo_final).__name__
        self.ultimo_mes = int(self._historia.max_block_)

        mapeo_tiendas = pipeline.named_steps["map_city"].mappings
        mapeo_categorias = pipeline.named_steps["map_category_group"].mappings
        self._tiendas = {int(t) for t in mapeo_tiendas}
        self._tiendas_historial = {
            int(t)
            for t in self._historia.pair_first_.index.get_level_values(
                "shop_id"
            )
        }
        self._categorias = {int(c) for c in mapeo_categorias}
        self._productos_catalogo = {
            int(i) for i in self._historia.cat_map_.index
        }
        self._productos_vendidos = {
            int(i) for i in self._historia.item_first_.index
        }
        self._tope_precio = float(
            pipeline.named_steps["outliers"].right_tail_caps_[
                "item_price_last"
            ]
        )
        if ruta_estadisticas.exists():
            datos = json.loads(ruta_estadisticas.read_text(encoding="utf-8"))
            self._estadisticas = datos.get("columnas", {})

    def predecir(self, df: pd.DataFrame) -> np.ndarray:
        """Predice las unidades del mes para cada fila.

        Args:
            df: DataFrame con las 30 columnas de entrada.

        Returns:
            Predicciones crudas del modelo (sin recortar).

        Raises:
            RuntimeError: si el modelo no se ha cargado.
            ErrorPrediccion: si alguna predicción no es numérica o es
                infinita.
        """
        if self._modelo is None:
            raise RuntimeError("El modelo no ha sido cargado.")
        crudas = self._modelo.predict(df[NOMBRES])
        try:
            crudas = np.asarray(crudas, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ErrorPrediccion(
                "El modelo generó un valor no numérico."
            ) from exc
        if not np.all(np.isfinite(crudas)):
            raise ErrorPrediccion(
                "El modelo generó un valor no numérico o infinito."
            )
        return crudas

    def advertencias_entrada(self, fila: dict[str, Any]) -> list[str]:
        """Detecta valores raros de una fila (no la rechaza).

        Args:
            fila: fila validada (columna -> valor).

        Returns:
            Lista de advertencias para el log.
        """
        avisos = []
        tienda = fila.get("shop_id")
        producto = fila.get("item_id")
        categoria = fila.get("item_category_id")
        mes = fila.get("date_block_num")
        if tienda is not None and tienda not in self._tiendas:
            avisos.append(f"shop_id={tienda} no visto en el entrenamiento")
        elif tienda is not None and tienda not in self._tiendas_historial:
            avisos.append(f"shop_id={tienda} sin ventas en el historial")
        if producto not in self._productos_catalogo:
            avisos.append(f"item_id={producto} no existe en el catálogo")
        elif producto not in self._productos_vendidos:
            avisos.append(f"item_id={producto} sin ventas en el historial")
        if categoria is not None and categoria not in self._categorias:
            avisos.append(
                f"item_category_id={categoria} no visto en el entrenamiento"
            )
        if mes is not None and mes > self.ultimo_mes + 1:
            avisos.append(
                f"date_block_num={mes} posterior al mes siguiente al "
                f"historial ({self.ultimo_mes + 1})"
            )
        nulos = [c for c in NULABLES if fila.get(c) is None]
        if nulos:
            avisos.append(f"valores imputados por el pipeline: {nulos}")
        precio = fila.get("item_price_last")
        if precio is not None and precio > self._tope_precio:
            avisos.append(
                f"item_price_last={precio} se acota a {self._tope_precio:g}"
            )
        for col in NOMBRES:
            valor = fila.get(col)
            rango = self._estadisticas.get(col)
            if valor is None or not rango or col in ("item_id",):
                continue
            if valor < rango["min"] or valor > rango["max"]:
                avisos.append(
                    f"{col}={valor} fuera del rango observado "
                    f"[{rango['min']:g}, {rango['max']:g}]"
                )
        return avisos

    def calcular_variables(
        self, shop_id: int, item_id: int, date_block_num: int
    ) -> tuple[dict[str, float | int | None], list[str]]:
        """Calcula las 30 variables de una combinación desde el historial.

        Usa el mismo paso ``history`` del pipeline entrenado, por lo que
        los valores coinciden exactamente con los del entrenamiento.

        Args:
            shop_id: tienda.
            item_id: producto.
            date_block_num: mes a predecir.

        Returns:
            Tupla ``(variables, advertencias)``.

        Raises:
            RuntimeError: si el modelo no se ha cargado.
        """
        if self._historia is None:
            raise RuntimeError("El modelo no ha sido cargado.")
        consulta = pd.DataFrame(
            {
                "date_block_num": [date_block_num],
                "shop_id": [shop_id],
                "item_id": [item_id],
            }
        )
        fila = self._historia.transform(consulta).iloc[0]
        variables: dict[str, float | int | None] = {}
        for col in NOMBRES:
            valor = fila[col]
            if pd.isna(valor):
                variables[col] = None
            elif col in LAGS or col == "item_price_last":
                variables[col] = round(float(valor), 6)
            else:
                variables[col] = int(valor)
        avisos = []
        if shop_id not in self._tiendas_historial:
            avisos.append("La tienda no tiene ventas en el historial.")
        if item_id not in self._productos_vendidos:
            avisos.append("El producto no tiene ventas en el historial.")
        return variables, avisos

    def existe_producto(self, item_id: int) -> bool:
        """Indica si el producto está en el catálogo ``items.csv``.

        Args:
            item_id: producto.

        Returns:
            ``True`` si existe.
        """
        return item_id in self._productos_catalogo

    def estadisticas(self) -> dict[str, dict[str, float]]:
        """Estadísticas de referencia por columna (mín, máx, mediana...).

        Returns:
            Diccionario columna -> estadísticas.
        """
        return self._estadisticas


servicio_modelo = ServicioModelo()
