"""Configuración del API: rutas de archivos y parámetros de servicio.

Los valores se pueden sobrescribir con variables de entorno (prefijo
``SALES_API_``), por ejemplo ``SALES_API_RUTA_MODELO`` para usar otro
archivo ``.pkl`` sin tocar el código.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

#: Raíz del repositorio (carpeta que contiene ``app/``).
RAIZ = Path(__file__).resolve().parents[2]


def _ruta(variable: str, por_defecto: Path) -> Path:
    """Lee una ruta de una variable de entorno o usa el valor por defecto.

    Args:
        variable: nombre de la variable de entorno.
        por_defecto: ruta a usar si la variable no está definida.

    Returns:
        Ruta absoluta resultante.
    """
    valor = os.getenv(variable)
    return Path(valor).resolve() if valor else por_defecto


@dataclass(frozen=True)
class Configuracion:
    """Parámetros del servicio.

    Attributes:
        ruta_modelo: pipeline completo serializado con ``joblib``.
        ruta_estadisticas: estadísticas de las columnas de entrada
            calculadas sobre los datos de entrenamiento.
        ruta_log: archivo de registro del API.
        max_filas_lote: máximo de pares por solicitud de lote.
        rango_prediccion: rango esperado de ``item_cnt_month`` (el
            objetivo se recortó a [0, 20] al entrenar).
    """

    ruta_modelo: Path = field(
        default_factory=lambda: _ruta(
            "SALES_API_RUTA_MODELO", RAIZ / "models" / "full_pipeline.pkl"
        )
    )
    ruta_estadisticas: Path = field(
        default_factory=lambda: _ruta(
            "SALES_API_RUTA_ESTADISTICAS",
            RAIZ / "app" / "resources" / "estadisticas_entrada.json",
        )
    )
    ruta_log: Path = field(
        default_factory=lambda: _ruta(
            "SALES_API_RUTA_LOG", RAIZ / "logs" / "api.log"
        )
    )
    max_filas_lote: int = 1000
    rango_prediccion: tuple[float, float] = (0.0, 20.0)


configuracion = Configuracion()
