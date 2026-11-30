"""Arma model.tar.gz con el paquete congelado, después de verificar sus huellas. El artefacto NO se versiona.

Uso: python -I empaquetar.py --paquete <carpeta del paquete> --salida <carpeta fuera de cualquier repositorio>
"""

import argparse
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve import HUELLAS, IntegrityError, verificar  # noqa: E402


def empaquetar(paquete, salida):
    paquete, salida = paquete.resolve(), salida.resolve()
    if any((carpeta / '.git').exists() for carpeta in (salida, *salida.parents)):
        raise SystemExit('La salida no puede estar dentro de un repositorio de git.')
    verificar(paquete)
    destino = salida / 'model.tar.gz'
    if destino.exists():
        raise SystemExit('Ya existe model.tar.gz en la salida.')
    salida.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destino, 'w:gz') as tar:
        # Solo los archivos con huella: nada más del paquete llega al servicio.
        for nombre in sorted(HUELLAS):
            tar.add(paquete / nombre, arcname=nombre)
    return destino


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paquete', required=True, type=Path)
    parser.add_argument('--salida', required=True, type=Path)
    argumentos = parser.parse_args()
    try:
        print(empaquetar(argumentos.paquete, argumentos.salida))
    except IntegrityError as error:
        raise SystemExit(f'No se empaqueta: {error}')
