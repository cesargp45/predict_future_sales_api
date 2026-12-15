"""Esquemas de Pydantic de entrada y salida del API."""

from typing import Annotated, Any

import pandas as pd
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    create_model,
)
from pydantic_core import PydanticCustomError

from app.core.columnas import COLUMNAS, EJEMPLO, NOMBRES


def _rechazar_texto(valor: Any) -> Any:
    """Rechaza texto y booleanos en columnas numéricas.

    Pydantic, en modo flexible, convertiría ``"5"`` en ``5``; el
    enunciado pide responder 422 si una columna numérica trae texto.

    Args:
        valor: valor recibido en el JSON.

    Returns:
        El mismo valor si no es texto ni booleano.

    Raises:
        PydanticCustomError: si el valor es texto o booleano.
    """
    if isinstance(valor, (str, bool)):
        raise PydanticCustomError(
            "no_numerico",
            "debe ser numérica; se recibió el texto {valor!r}",
            {"valor": valor},
        )
    return valor


def _tipo(tipo: str, admite_nulo: bool) -> Any:
    """Construye el tipo anotado de una columna.

    Args:
        tipo: ``"int"`` o ``"float"``.
        admite_nulo: si acepta ``null``.

    Returns:
        Tipo anotado para ``create_model``.
    """
    base: Any = int if tipo == "int" else float
    if admite_nulo:
        base = base | None
    return Annotated[base, BeforeValidator(_rechazar_texto)]


#: Campos del modelo: todos obligatorios (``...``), aunque admitan null.
_CAMPOS: dict[str, Any] = {
    c.nombre: (
        _tipo(c.tipo, c.admite_nulo),
        Field(..., description=f"{c.descripcion} Valores: {c.valores}"),
    )
    for c in COLUMNAS
}

FilaEntrada = create_model(
    "FilaEntrada",
    __config__=ConfigDict(
        extra="ignore",
        allow_inf_nan=False,
        json_schema_extra={"examples": [EJEMPLO]},
    ),
    __doc__=(
        "Una combinación tienda-producto-mes con sus 30 variables. Todas "
        "las columnas son obligatorias; las que admiten null las imputa "
        "el pipeline. Las columnas adicionales se ignoran."
    ),
    **_CAMPOS,
)


def fila_a_dataframe(filas: list[BaseModel]) -> pd.DataFrame:
    """Convierte filas validadas en el DataFrame que espera el pipeline.

    Se fuerza el tipo numérico (``float64``) de todas las columnas: una
    columna con ``None`` se armaría como ``object`` y feature-engine
    fallaría al revisarla.

    Args:
        filas: filas validadas con ``FilaEntrada``.

    Returns:
        DataFrame con las columnas en el orden del pipeline.
    """
    df = pd.DataFrame([f.model_dump() for f in filas], columns=NOMBRES)
    return df.apply(pd.to_numeric, errors="coerce").astype("float64")


class RespuestaPrediccion(BaseModel):
    """Respuesta de ``/predict_one_row``."""

    uuid: str = Field(..., description="Identificador único de la solicitud.")
    item_cnt_month: float = Field(
        ..., description="Unidades estimadas del par en el mes (0-20)."
    )
    timestamp: str = Field(
        ..., description="Fecha y hora (YYYY-MM-DD HH:MM:SS)."
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "uuid": "d52a0ebc-db86-4a21-85a2-a0028d111b5d",
                    "item_cnt_month": 2.37,
                    "timestamp": "2026-12-04 20:10:36",
                }
            ]
        }
    )


class ResultadoLote(BaseModel):
    """Resultado de una fila de ``/predict_multiple_rows``."""

    uuid: str = Field(..., description="Identificador único de la fila.")
    item_cnt_month: float | None = Field(
        ..., description="Predicción, o null si la fila es inválida."
    )
    timestamp: str = Field(
        ..., description="Fecha y hora del lote (igual para todas)."
    )
    error: str | None = Field(
        ..., description="null si se predijo; si no, el motivo del fallo."
    )


class ConsultaVariables(BaseModel):
    """Entrada de ``/calcular_variables``."""

    shop_id: int = Field(..., ge=0, description="Tienda (0-59).")
    item_id: int = Field(..., ge=0, description="Producto (0-22169).")
    date_block_num: int = Field(
        34, ge=1, le=34, description="Mes a predecir (1-34)."
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"shop_id": 31, "item_id": 20949, "date_block_num": 34}
            ]
        }
    )


class RespuestaVariables(BaseModel):
    """Salida de ``/calcular_variables``."""

    variables: dict[str, float | int | None] = Field(
        ..., description="Las 30 columnas de entrada calculadas."
    )
    advertencias: list[str] = Field(
        ..., description="Avisos (tienda o producto sin historial)."
    )


class RespuestaSalud(BaseModel):
    """Salida de ``/health``."""

    estado: str
    modelo_cargado: bool
    modelo: str
    version_modelo: str
    columnas_entrada: int
    ultimo_mes_historial: int
