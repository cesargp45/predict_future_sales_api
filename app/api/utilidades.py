"""Endpoints de apoyo: salud, esquema de entrada y cálculo de variables."""

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from app.core.columnas import COLUMNAS
from app.core.registro import obtener_logger
from app.schemas.prediccion import (
    ConsultaVariables,
    RespuestaSalud,
    RespuestaVariables,
)
from app.services.modelo import servicio_modelo

router = APIRouter()


@router.get(
    "/health",
    response_model=RespuestaSalud,
    tags=["Salud"],
    summary="Indica que el API está activo y el modelo cargado",
)
def health() -> RespuestaSalud:
    """Estado del servicio.

    Returns:
        ``estado = "ok"`` si el modelo está cargado.

    Raises:
        HTTPException: 503 si el modelo no se pudo cargar.
    """
    if not servicio_modelo.cargado:
        raise HTTPException(status_code=503, detail=["Modelo no cargado."])
    return RespuestaSalud(
        estado="ok",
        modelo_cargado=True,
        modelo=servicio_modelo.nombre_modelo,
        version_modelo=servicio_modelo.version,
        columnas_entrada=len(COLUMNAS),
        ultimo_mes_historial=servicio_modelo.ultimo_mes,
    )


@router.get(
    "/esquema_entrada",
    tags=["Apoyo a la web app"],
    summary="Columnas de entrada con descripción y rangos observados",
)
def esquema_entrada() -> dict[str, Any]:
    """Describe las 30 columnas y sus estadísticas de entrenamiento.

    Returns:
        Lista de columnas (nombre, tipo, nulo, descripción, valores) y
        estadísticas (mínimo, máximo, mediana, percentiles).
    """
    return {
        "columnas": [asdict(c) for c in COLUMNAS],
        "estadisticas": servicio_modelo.estadisticas(),
    }


@router.post(
    "/calcular_variables",
    response_model=RespuestaVariables,
    tags=["Apoyo a la web app"],
    summary="Calcula las 30 variables de una combinación desde el historial",
)
def calcular_variables(
    consulta: ConsultaVariables, request: Request
) -> RespuestaVariables:
    """Calcula lags, precio, antigüedad y calendario de una combinación.

    Usa el paso ``history`` del mismo pipeline entrenado, así la web app
    puede completar el formulario con el historial real en lugar de
    pedirle al usuario las ventas de meses anteriores.

    Args:
        consulta: tienda, producto y mes a predecir.
        request: solicitud HTTP (uuid asignado por el middleware).

    Returns:
        Las 30 variables y avisos.

    Raises:
        HTTPException: 422 si el producto no existe en el catálogo.
    """
    if not servicio_modelo.existe_producto(consulta.item_id):
        raise HTTPException(
            status_code=422,
            detail=[f"El producto {consulta.item_id} no existe."],
        )
    variables, avisos = servicio_modelo.calcular_variables(
        consulta.shop_id, consulta.item_id, consulta.date_block_num
    )
    obtener_logger().info(
        f"uuid={request.state.uuid} | calcular_variables | "
        f"shop_id={consulta.shop_id} item_id={consulta.item_id} "
        f"mes={consulta.date_block_num}"
    )
    return RespuestaVariables(variables=variables, advertencias=avisos)
