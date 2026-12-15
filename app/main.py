"""Punto de entrada del API de predicción de Predict Future Sales.

Levantar con::

    uvicorn app.main:app --reload    # http://127.0.0.1:8000/docs
"""

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api import prediccion, utilidades
from app.core.config import configuracion
from app.core.errores import ErrorPrediccion, traducir_errores
from app.core.registro import configurar_registro, obtener_logger
from app.services.modelo import servicio_modelo

DESCRIPCION = """
Estima las **unidades vendidas en el mes** (`item_cnt_month`) de un par
tienda-producto con el pipeline del Proyecto 2 (Random Forest sobre
lags, precio, antigüedad y calendario).

* `POST /predict_one_row`: una combinación.
* `POST /predict_multiple_rows`: de 1 a 1,000 combinaciones.
* `GET /health`: estado del servicio.
* `POST /calcular_variables`: arma las 30 variables de una combinación
  desde el historial real (apoyo a la web app).
"""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Carga el pipeline una sola vez al iniciar el API.

    Args:
        app: aplicación FastAPI.

    Yields:
        Control a la aplicación mientras está activa.
    """
    logger = configurar_registro(configuracion.ruta_log)
    inicio = time.perf_counter()
    servicio_modelo.cargar(
        configuracion.ruta_modelo, configuracion.ruta_estadisticas
    )
    logger.info(
        f"Modelo cargado: {configuracion.ruta_modelo.name} "
        f"(versión {servicio_modelo.version}) en "
        f"{time.perf_counter() - inicio:.1f} s"
    )
    yield
    logger.info("API detenido")


app = FastAPI(
    title="API de predicción - Predict Future Sales",
    description=DESCRIPCION,
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(prediccion.router)
app.include_router(utilidades.router)


@app.middleware("http")
async def registrar_solicitud(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Asigna un uuid a cada solicitud y la registra en el log.

    Args:
        request: solicitud entrante.
        call_next: siguiente manejador.

    Returns:
        Respuesta con la cabecera ``X-Request-ID``.
    """
    request.state.uuid = str(uuid4())
    inicio = time.perf_counter()
    respuesta = await call_next(request)
    ms = (time.perf_counter() - inicio) * 1000
    obtener_logger().info(
        f"uuid={request.state.uuid} | {request.method} {request.url.path} "
        f"-> {respuesta.status_code} ({ms:.0f} ms)"
    )
    respuesta.headers["X-Request-ID"] = request.state.uuid
    return respuesta


@app.exception_handler(RequestValidationError)
async def error_validacion(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Responde 422 con la causa en español en ``detail``.

    Args:
        request: solicitud que falló.
        exc: error de validación de FastAPI/Pydantic.

    Returns:
        Respuesta 422.
    """
    mensajes = traducir_errores(list(exc.errors()))
    obtener_logger().warning(
        f"uuid={request.state.uuid} | 422 en {request.url.path}: "
        f"{' '.join(mensajes)}"
    )
    return JSONResponse(status_code=422, content={"detail": mensajes})


@app.exception_handler(ErrorPrediccion)
async def error_prediccion(
    request: Request, exc: ErrorPrediccion
) -> JSONResponse:
    """Responde 500 si el modelo generó un valor no numérico o infinito.

    Args:
        request: solicitud que falló.
        exc: error del modelo.

    Returns:
        Respuesta 500.
    """
    obtener_logger().error(
        f"uuid={request.state.uuid} | 500 en {request.url.path}: {exc}"
    )
    return JSONResponse(status_code=500, content={"detail": [str(exc)]})
