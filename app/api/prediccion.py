"""Endpoints de predicción: una fila y lote de 1 a 1,000 filas."""

from datetime import datetime
from typing import Any
from uuid import uuid4

import numpy as np
from fastapi import APIRouter, Body, HTTPException, Request
from pydantic import ValidationError

from app.core.config import configuracion
from app.core.errores import traducir_errores
from app.core.registro import obtener_logger
from app.schemas.prediccion import (
    FilaEntrada,
    RespuestaPrediccion,
    ResultadoLote,
    fila_a_dataframe,
)
from app.services.modelo import servicio_modelo

router = APIRouter(tags=["Predicción"])
FORMATO_FECHA = "%Y-%m-%d %H:%M:%S"


def _ahora() -> str:
    """Fecha y hora actual en formato ``YYYY-MM-DD HH:MM:SS``.

    Returns:
        Fecha y hora como texto.
    """
    return datetime.now().strftime(FORMATO_FECHA)


def _ajustar_rango(valor: float, uuid: str) -> float:
    """Recorta la predicción al rango esperado y advierte si se salía.

    Args:
        valor: predicción cruda del modelo.
        uuid: identificador de la fila (para el log).

    Returns:
        Predicción dentro de ``configuracion.rango_prediccion``.
    """
    minimo, maximo = configuracion.rango_prediccion
    if valor < minimo or valor > maximo:
        obtener_logger().warning(
            f"uuid={uuid} | predicción {valor:.4f} fuera del rango "
            f"esperado [{minimo:g}, {maximo:g}]; se recorta"
        )
    return round(float(np.clip(valor, minimo, maximo)), 4)


def _registrar_advertencias(uuid: str, fila: dict[str, Any]) -> None:
    """Escribe en el log las advertencias de una fila.

    Args:
        uuid: identificador de la fila.
        fila: valores validados.
    """
    logger = obtener_logger()
    for aviso in servicio_modelo.advertencias_entrada(fila):
        logger.warning(f"uuid={uuid} | {aviso}")


@router.post(
    "/predict_one_row",
    response_model=RespuestaPrediccion,
    summary="Predice las ventas mensuales de un par tienda-producto",
    responses={
        422: {"description": "Falta una columna o una numérica trae texto"},
        500: {"description": "El modelo generó un valor no numérico"},
    },
)
def predict_one_row(
    fila: FilaEntrada, request: Request
) -> RespuestaPrediccion:
    """Predice ``item_cnt_month`` para una combinación.

    Args:
        fila: las 30 columnas de entrada (validadas por Pydantic).
        request: solicitud HTTP (trae el uuid asignado por el middleware).

    Returns:
        uuid, predicción y fecha y hora de la solicitud.
    """
    uuid = request.state.uuid
    timestamp = _ahora()
    datos = fila.model_dump()
    _registrar_advertencias(uuid, datos)
    cruda = servicio_modelo.predecir(fila_a_dataframe([fila]))[0]
    prediccion = _ajustar_rango(cruda, uuid)
    obtener_logger().info(
        f"uuid={uuid} | predict_one_row | shop_id={datos['shop_id']} "
        f"item_id={datos['item_id']} mes={datos['date_block_num']} "
        f"-> item_cnt_month={prediccion}"
    )
    return RespuestaPrediccion(
        uuid=uuid, item_cnt_month=prediccion, timestamp=timestamp
    )


def _validar_lote(filas: Any, uuid: str) -> list[Any]:
    """Valida la forma del lote (arreglo de 1 a ``max_filas_lote``).

    Args:
        filas: cuerpo recibido.
        uuid: identificador de la solicitud (para el log).

    Returns:
        El mismo arreglo.

    Raises:
        HTTPException: 422 si no es arreglo, está vacío o es muy grande.
    """
    maximo = configuracion.max_filas_lote
    if not isinstance(filas, list):
        motivo = "El cuerpo debe ser un arreglo JSON de pares (sin llave)."
    elif not filas:
        motivo = "El arreglo está vacío: envíe de 1 a 1,000 pares."
    elif len(filas) > maximo:
        motivo = f"El lote tiene {len(filas):,} pares; el máximo es 1,000."
    else:
        return filas
    obtener_logger().warning(f"uuid={uuid} | lote rechazado (422): {motivo}")
    raise HTTPException(status_code=422, detail=[motivo])


@router.post(
    "/predict_multiple_rows",
    response_model=list[ResultadoLote],
    summary="Predice las ventas mensuales de 1 a 1,000 pares",
    responses={
        422: {"description": "El cuerpo no es arreglo, vacío o > 1,000"},
        500: {"description": "El modelo generó un valor no numérico"},
    },
)
def predict_multiple_rows(
    request: Request,
    filas: Any = Body(  # noqa: B008 (patrón estándar de FastAPI)
        ...,
        description="Arreglo JSON de 1 a 1,000 filas (sin llave).",
        examples=[[{"date_block_num": 34}]],
    ),
) -> list[ResultadoLote]:
    """Predice un lote; las filas inválidas no detienen a las demás.

    Cada fila se valida por separado: una fila inválida devuelve
    ``item_cnt_month: null`` y el motivo en ``error``. El orden de la
    respuesta es el de la entrada y el ``timestamp`` es el mismo para
    todo el lote.

    Args:
        request: solicitud HTTP (uuid del lote).
        filas: arreglo de objetos con las 30 columnas.

    Returns:
        Un resultado por fila, en el mismo orden.
    """
    uuid_lote = request.state.uuid
    filas = _validar_lote(filas, uuid_lote)
    logger = obtener_logger()
    timestamp = _ahora()
    resultados: list[dict[str, Any]] = []
    validas: list[tuple[int, Any]] = []

    for i, fila in enumerate(filas):
        uuid = str(uuid4())
        resultado = {
            "uuid": uuid,
            "item_cnt_month": None,
            "timestamp": timestamp,
            "error": None,
        }
        try:
            if not isinstance(fila, dict):
                raise TypeError
            validada = FilaEntrada.model_validate(fila)
        except ValidationError as exc:
            resultado["error"] = " ".join(traducir_errores(exc.errors()))
        except TypeError:
            resultado["error"] = "La fila debe ser un objeto JSON."
        else:
            validas.append((i, validada))
            _registrar_advertencias(uuid, validada.model_dump())
        if resultado["error"]:
            logger.warning(
                f"uuid={uuid} | lote={uuid_lote} fila={i} inválida: "
                f"{resultado['error']}"
            )
        resultados.append(resultado)

    if validas:
        df = fila_a_dataframe([v for _, v in validas])
        crudas = servicio_modelo.predecir(df)
        for (i, _), cruda in zip(validas, crudas, strict=True):
            uuid = resultados[i]["uuid"]
            resultados[i]["item_cnt_month"] = _ajustar_rango(cruda, uuid)

    for i, res in enumerate(resultados):
        if res["error"] is None:
            logger.info(
                f"uuid={res['uuid']} | lote={uuid_lote} fila={i} "
                f"-> item_cnt_month={res['item_cnt_month']}"
            )
    logger.info(
        f"uuid={uuid_lote} | predict_multiple_rows | {len(filas)} filas, "
        f"{len(validas)} válidas, {len(filas) - len(validas)} con error"
    )
    return [ResultadoLote(**r) for r in resultados]
