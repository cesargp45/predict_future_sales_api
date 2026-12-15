"""Obtiene ``models/full_pipeline.pkl`` del repositorio de entrenamiento.

El modelo ya viene incluido en este repositorio (24.6 MB). Este script
sirve para actualizarlo cuando se reentrene, de dos formas:

* Desde una copia local del repo de entrenamiento::

      python scripts/sincronizar_modelo.py --local "../Predict Future Sales"

* Descargándolo de GitHub (commit o rama del repo de entrenamiento)::

      python scripts/sincronizar_modelo.py --ref main

Después de actualizar el modelo conviene regenerar las estadísticas con
``scripts/generar_estadisticas.py``.
"""

import argparse
import shutil
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DESTINO = RAIZ / "models" / "full_pipeline.pkl"
REPO = "cesargp45/predict-future-sales"
URL = "https://github.com/{repo}/raw/{ref}/models/full_pipeline.pkl"


def copiar_local(repo_local: Path, destino: Path) -> None:
    """Copia el modelo desde una copia local del repo de entrenamiento.

    Args:
        repo_local: carpeta raíz del repo de entrenamiento.
        destino: ruta de destino del ``.pkl``.

    Raises:
        FileNotFoundError: si el repo no tiene el modelo.
    """
    origen = repo_local / "models" / "full_pipeline.pkl"
    if not origen.exists():
        raise FileNotFoundError(f"No existe {origen}")
    shutil.copy2(origen, destino)


def descargar(ref: str, destino: Path) -> None:
    """Descarga el modelo del repositorio público en GitHub.

    Args:
        ref: commit, rama o etiqueta del repo de entrenamiento.
        destino: ruta de destino del ``.pkl``.
    """
    url = URL.format(repo=REPO, ref=ref)
    temporal = destino.with_suffix(".descarga")
    with urllib.request.urlopen(url, timeout=120) as resp:
        temporal.write_bytes(resp.read())
    temporal.replace(destino)


def main() -> None:
    """Punto de entrada de la línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__)
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument("--local", type=Path, help="Repo de entrenamiento")
    grupo.add_argument("--ref", default="main", help="Commit o rama")
    args = parser.parse_args()
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    if args.local:
        copiar_local(args.local, DESTINO)
    else:
        descargar(args.ref, DESTINO)
    tamano = DESTINO.stat().st_size / 1e6
    print(f"Modelo listo en {DESTINO} ({tamano:.1f} MB)")


if __name__ == "__main__":
    main()
