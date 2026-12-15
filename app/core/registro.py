"""Configuración del registro (logs) del API en ``logs/api.log``."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

NOMBRE_LOGGER = "predict_future_sales_api"
FORMATO = "%(asctime)s | %(levelname)-8s | %(message)s"


def configurar_registro(ruta_log: Path) -> logging.Logger:
    """Crea el logger del API con salida a archivo y a consola.

    El archivo rota al llegar a 5 MB (se conservan 3 respaldos) para que
    no crezca sin límite.

    Args:
        ruta_log: ruta del archivo de log (se crea la carpeta si falta).

    Returns:
        Logger configurado.
    """
    ruta_log.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(NOMBRE_LOGGER)
    if logger.handlers:  # evita duplicar handlers con --reload
        return logger
    logger.setLevel(logging.INFO)
    formato = logging.Formatter(FORMATO, datefmt="%Y-%m-%d %H:%M:%S")
    archivo = RotatingFileHandler(
        ruta_log, maxBytes=5_000_000, backupCount=3, encoding="utf-8"
    )
    archivo.setFormatter(formato)
    consola = logging.StreamHandler()
    consola.setFormatter(formato)
    logger.addHandler(archivo)
    logger.addHandler(consola)
    logger.propagate = False
    return logger


def obtener_logger() -> logging.Logger:
    """Devuelve el logger del API (configurado en el arranque).

    Returns:
        Logger del API.
    """
    return logging.getLogger(NOMBRE_LOGGER)
