"""Pruebas del API contra el modelo real (sin mocks, salvo el caso 500).

Ejecutar con::

    pytest -q
"""

from collections.abc import Iterator
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.columnas import EJEMPLO, NOMBRES
from app.core.config import configuracion
from app.main import app
from app.services.modelo import servicio_modelo


@pytest.fixture(scope="module")
def cliente() -> Iterator[TestClient]:
    """Cliente HTTP con el modelo cargado una vez por módulo."""
    with TestClient(app) as c:
        yield c


def test_health(cliente: TestClient) -> None:
    """El API responde ok con el modelo cargado."""
    r = cliente.get("/health")
    assert r.status_code == 200
    assert r.json()["modelo_cargado"] is True


def test_una_fila_formato(cliente: TestClient) -> None:
    """La respuesta trae uuid, predicción en [0, 20] y fecha válida."""
    r = cliente.post("/predict_one_row", json=EJEMPLO)
    assert r.status_code == 200
    cuerpo = r.json()
    assert set(cuerpo) == {"uuid", "item_cnt_month", "timestamp"}
    assert 0 <= cuerpo["item_cnt_month"] <= 20
    datetime.strptime(cuerpo["timestamp"], "%Y-%m-%d %H:%M:%S")


def test_una_fila_igual_al_pipeline(cliente: TestClient) -> None:
    """El API reproduce la predicción del pipeline completo del .pkl."""
    r = cliente.post("/predict_one_row", json=EJEMPLO)
    llaves = pd.DataFrame(
        {"date_block_num": [34], "shop_id": [25], "item_id": [2252]}
    )
    esperado = servicio_modelo._pipeline.predict(llaves)[0]
    assert r.json()["item_cnt_month"] == pytest.approx(esperado, abs=1e-3)


def test_nulos_se_imputan(cliente: TestClient) -> None:
    """Las columnas que admiten null se imputan y la predicción cambia."""
    fila = dict(EJEMPLO, cnt_lag_1=None, item_price_last=None, shop_id=None)
    r = cliente.post("/predict_one_row", json=fila)
    assert r.status_code == 200
    base = cliente.post("/predict_one_row", json=EJEMPLO).json()
    assert r.json()["item_cnt_month"] != base["item_cnt_month"]


def test_columnas_extra_se_ignoran(cliente: TestClient) -> None:
    """Una columna desconocida no cambia la respuesta."""
    r = cliente.post("/predict_one_row", json=dict(EJEMPLO, otra="x"))
    assert r.status_code == 200


@pytest.mark.parametrize(
    ("cambio", "texto"),
    [
        ({"quitar": "cnt_lag_2"}, "Falta la columna obligatoria"),
        ({"month": "diez"}, "debe ser numérica"),
        ({"month": None}, "no admite null"),
        ({"item_age": 3.5}, "debe ser un entero"),
    ],
)
def test_una_fila_422(cliente: TestClient, cambio: dict, texto: str) -> None:
    """Falta de columna, texto, null o decimal en entero -> 422."""
    fila = dict(EJEMPLO)
    if "quitar" in cambio:
        del fila[cambio["quitar"]]
    else:
        fila.update(cambio)
    r = cliente.post("/predict_one_row", json=fila)
    assert r.status_code == 422
    assert texto in " ".join(r.json()["detail"])


def test_lote_mixto(cliente: TestClient) -> None:
    """Una fila inválida no detiene el lote y se respeta el orden."""
    mala = {k: v for k, v in EJEMPLO.items() if k != "cnt_lag_1"}
    filas = [EJEMPLO, mala, "no es objeto", dict(EJEMPLO, cnt_lag_1=0)]
    r = cliente.post("/predict_multiple_rows", json=filas)
    assert r.status_code == 200
    res = r.json()
    assert len(res) == 4
    assert [x["error"] is None for x in res] == [True, False, False, True]
    assert res[1]["item_cnt_month"] is None
    assert len({x["timestamp"] for x in res}) == 1
    assert len({x["uuid"] for x in res}) == 4


@pytest.mark.parametrize("cuerpo", [{"a": 1}, [], [EJEMPLO] * 1001])
def test_lote_422(cliente: TestClient, cuerpo: object) -> None:
    """Cuerpo que no es arreglo, vacío o > 1,000 pares -> 422."""
    r = cliente.post("/predict_multiple_rows", json=cuerpo)
    assert r.status_code == 422
    assert r.json()["detail"]


def test_lote_1000_igual_a_individual(cliente: TestClient) -> None:
    """El lote máximo funciona y da lo mismo que fila por fila."""
    r = cliente.post("/predict_multiple_rows", json=[EJEMPLO] * 1000)
    assert r.status_code == 200
    unico = cliente.post("/predict_one_row", json=EJEMPLO).json()
    valores = {x["item_cnt_month"] for x in r.json()}
    assert valores == {unico["item_cnt_month"]}


def test_calcular_variables(cliente: TestClient) -> None:
    """Las variables calculadas coinciden con el ejemplo documentado."""
    r = cliente.post(
        "/calcular_variables",
        json={"shop_id": 25, "item_id": 2252, "date_block_num": 34},
    )
    assert r.status_code == 200
    variables = r.json()["variables"]
    assert list(variables) == NOMBRES
    for col in NOMBRES:
        assert variables[col] == pytest.approx(EJEMPLO[col], abs=1e-4)


def test_calcular_variables_producto_inexistente(cliente: TestClient) -> None:
    """Un producto fuera del catálogo -> 422."""
    r = cliente.post(
        "/calcular_variables", json={"shop_id": 25, "item_id": 999999}
    )
    assert r.status_code == 422


def test_500_si_prediccion_infinita(
    cliente: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Si el modelo devuelve infinito, el API responde 500."""
    modelo = servicio_modelo._modelo
    monkeypatch.setattr(modelo, "predict", lambda df: np.full(len(df), np.inf))
    r = cliente.post("/predict_one_row", json=EJEMPLO)
    assert r.status_code == 500
    assert "infinito" in r.json()["detail"][0]


def test_log_registra_uuid_y_advertencias(cliente: TestClient) -> None:
    """El log guarda el uuid y la advertencia de valores imputados."""
    fila = dict(EJEMPLO, item_price_last=None, shop_id=70)
    uuid = cliente.post("/predict_one_row", json=fila).json()["uuid"]
    log = configuracion.ruta_log.read_text(encoding="utf-8")
    lineas = [ln for ln in log.splitlines() if uuid in ln]
    assert any("valores imputados" in ln for ln in lineas)
    assert any("no visto en el entrenamiento" in ln for ln in lineas)
