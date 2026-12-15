"""Traducción de errores de validación de Pydantic a mensajes en español."""

from typing import Any

from app.core.columnas import NULABLES


class ErrorPrediccion(Exception):
    """El modelo generó un valor no numérico o infinito (HTTP 500)."""


def _columna(loc: tuple[Any, ...]) -> str:
    """Extrae el nombre de la columna de la ubicación del error.

    Args:
        loc: ubicación reportada por Pydantic (p. ej. ``("body", "x")``).

    Returns:
        Nombre de la columna, o cadena vacía si el error es del cuerpo.
    """
    partes = [str(p) for p in loc if p != "body" and not isinstance(p, int)]
    return partes[-1] if partes else ""


def traducir_errores(errores: list[dict[str, Any]]) -> list[str]:
    """Convierte la lista de errores de Pydantic en mensajes claros.

    Args:
        errores: salida de ``ValidationError.errors()``.

    Las columnas faltantes se agrupan en un solo mensaje.

    Returns:
        Mensajes en español.
    """
    mensajes = []
    faltantes = [
        _columna(tuple(e.get("loc", ())))
        for e in errores
        if e.get("type") == "missing" and _columna(tuple(e.get("loc", ())))
    ]
    if len(faltantes) == 1:
        col = faltantes[0]
        extra = " (puede ir en null)" if col in NULABLES else ""
        mensajes.append(f"Falta la columna obligatoria '{col}'{extra}.")
    elif faltantes:
        mensajes.append(
            f"Faltan {len(faltantes)} columnas obligatorias (deben venir "
            f"aunque sea con null): {', '.join(faltantes)}."
        )
    for err in errores:
        col = _columna(tuple(err.get("loc", ())))
        tipo = err.get("type", "")
        entrada = err.get("input")
        if tipo == "missing" and not col:
            msg = "Falta el cuerpo JSON de la solicitud."
        elif tipo == "missing":
            continue  # ya agrupadas arriba
        elif tipo == "json_invalid":
            msg = "El cuerpo no es un JSON válido."
        elif tipo in ("model_type", "model_attributes_type", "dict_type"):
            msg = "Cada fila debe ser un objeto JSON {columna: valor}."
        elif tipo == "no_numerico" and isinstance(entrada, bool):
            msg = (
                f"La columna '{col}' debe ser numérica; se recibió el "
                f"booleano {str(entrada).lower()}."
            )
        elif tipo == "no_numerico":
            msg = (
                f"La columna '{col}' debe ser numérica; se recibió el "
                f"texto {entrada!r}."
            )
        elif tipo in ("int_type", "float_type") and entrada is None:
            msg = f"La columna '{col}' no admite null."
        elif tipo == "int_from_float":
            msg = (
                f"La columna '{col}' debe ser un entero; se recibió {entrada}."
            )
        elif tipo == "finite_number":
            msg = f"La columna '{col}' no admite NaN ni infinito."
        elif tipo in ("greater_than_equal", "less_than_equal"):
            msg = f"La columna '{col}' está fuera de rango: {err['msg']}."
        else:
            msg = f"Columna '{col}': {err.get('msg', 'valor inválido')}."
        mensajes.append(msg)
    return mensajes
