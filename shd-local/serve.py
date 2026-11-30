"""Servicio local de inferencia SHD (contrato: medicia/specs/013-modelo-shd-local/contracts/shd-inference.md).

Usa el paquete del modelo sin modificarlo y verifica las huellas ANTES de importar su código. No registra cuerpos,
mediciones ni puntajes.

Local (solo loopback):  python -I -B serve.py --paquete <carpeta del paquete> [--port 18082]
En SageMaker:           la imagen ejecuta `serve.py --host 0.0.0.0 --port 8080 serve` y lee /opt/ml/model.
"""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

MODELO = 'shd-fusion'
OBJETIVO = 'shd_moderate_or_greater'
MAX_REQUEST = 2 * 1024 * 1024
DERIVACIONES = 12
MUESTRAS = 5000
HZ = 500
VERSION_EXTRACTOR = 2

MODEL_SHA = '4438484a85ab405cabd24e084791a88a7154436b2bda016df62c8c007f0c737b'
PREPROCESSING_SHA = 'f09ae6e7a16f25683d9ed754dc2caa38ead053ea3e264b2ceb2f06ed6d9c972e'
PROTOCOL_SHA = '39c513c29962a47ef2b210b4379d9ba7130ee789348e0e806c12f66a74747d64'
# Todo el código que este servicio ejecuta, más los pesos y sus parámetros. `candidato.json` no se fija a sí
# mismo, por eso las huellas están acá.
HUELLAS = {
    'fusion.pt': MODEL_SHA,
    'preprocesamiento.json': PREPROCESSING_SHA,
    'protocolo.json': PROTOCOL_SHA,
    'estudio.py': 'f9a9b8bec4b4afe55a3f52b679fbe13c5ed32794cfe82c42f77312080f0c7aaf',
    'shd01.py': 'd4b62062541721549aa7968d500d3ac2acf9c1031d13b7e1e4d1443a7fe47226',
    'entrega_predecir.py': '568b4d7cef806bbf444ed9f87bbacbdacb72f102aec9a7ae73f7c3f0e5693d9e',
    'modelo_hvi/formato_unico.py': '86c5d1a4bcc4c483d91a6bf4d5c042feb73957201f7594a12e3abca1a6cb1436',
    'modelo_hvi/adaptadores/instituto.py': '5078a1415cd4ff996c0ebe2f1c6249d75c2743b548b484cd2c0f1de11147bbdf',
    'modelo_hvi/adaptadores/echonext.py': '595027526b5152f68590154b2a52993d5d84709cbce96e6cac7ed4674ddaf028',
    'shd07.py': '6add4c615ef83d7c9ab4f3b193eec0ee7d9746d0a5073cd9010aaa011001d370',
    'candidato.json': 'b598201293b265af135b1b43b8ab2859113cd9c5dc29c267594ce490738ca294',
}
# Lo que Python podría importar. Si aparece uno sin huella, no se arranca.
EJECUTABLES = ('.py', '.so', '.pyd')

CAMPOS = ('age_at_ecg', 'sex', 'ventricular_rate', 'pr_interval', 'qrs_duration', 'qt_corrected')
# Límites incluidos (FR-013). La edad además tiene que ser mayor que 0.
RANGOS = {
    'age_at_ecg': (0, 120),
    'ventricular_rate': (15, 300),
    'pr_interval': (50, 500),
    'qrs_duration': (30, 300),
    'qt_corrected': (150, 800),
}


class IntegrityError(RuntimeError):
    pass


class Unscored(ValueError):
    pass


def verificar(paquete):
    for ruta in paquete.rglob('*'):
        if ruta.suffix in EJECUTABLES and '__pycache__' not in ruta.parts and ruta.relative_to(paquete).as_posix() not in HUELLAS:
            raise IntegrityError(f'El paquete trae código sin huella: {ruta.name}.')
    for nombre, esperada in HUELLAS.items():
        ruta = paquete / nombre
        if not ruta.is_file() or hashlib.sha256(ruta.read_bytes()).hexdigest() != esperada:
            raise IntegrityError(f'El archivo {nombre} del paquete falta o difiere.')


class Modelo:
    def __init__(self, paquete):
        paquete = Path(paquete).resolve()
        verificar(paquete)
        # Ignora los __pycache__ del paquete: solo se ejecutan las fuentes verificadas.
        sys.pycache_prefix = tempfile.mkdtemp(prefix='shd-pyc-')
        sys.path.append(str(paquete))
        import torch
        import entrega_predecir
        import estudio
        from modelo_hvi import formato_unico
        from modelo_hvi.adaptadores import instituto

        for modulo in (entrega_predecir, estudio, formato_unico, instituto):
            if not Path(modulo.__file__).resolve().is_relative_to(paquete):
                raise IntegrityError('Un módulo no proviene del paquete.')
        torch.set_num_threads(2)
        self.red, self.ajuste, _corte = entrega_predecir.cargar_candidato(paquete)
        self.estudio = estudio
        self.formato = formato_unico
        self.instituto = instituto

    def puntuar(self, onda, mascara, valores):
        try:
            senal, observada = self.instituto.AdaptadorInstituto().convertir_lote(
                onda[None], mascara[None], HZ, VERSION_EXTRACTOR)
        except self.instituto.ErrorContratoInstituto:
            raise Unscored('unsupported_layout') from None
        entrada = self.formato.armar_entrada(senal[0], observada[0])[None]
        x = np.array([[np.nan if valores[c] is None else valores[c] for c in CAMPOS]], dtype=np.float32)
        puntaje, = self.estudio.predecir(self.red, self.estudio.transformar(x, self.ajuste), entrada)
        return float(puntaje)


def es_numero(valor):
    if type(valor) not in (int, float):
        return False
    try:
        return math.isfinite(valor)
    except OverflowError:
        return False


def leer_pedido(raw):
    def sin_repetidos(pares):
        resultado = dict(pares)
        if len(resultado) != len(pares):
            raise ValueError()
        return resultado

    try:
        cuerpo = json.loads(raw.decode('utf-8'), object_pairs_hook=sin_repetidos)
    except (UnicodeError, ValueError, RecursionError):
        raise Unscored('invalid_request_fields') from None
    if not isinstance(cuerpo, dict) or set(cuerpo) != {'waveform_uv', 'observed', 'tabular'}:
        raise Unscored('invalid_request_fields')
    tabular = cuerpo['tabular']
    if not isinstance(tabular, dict) or set(tabular) != set(CAMPOS):
        raise Unscored('invalid_request_fields')
    if any(v is not None and not es_numero(v) for v in tabular.values()) or tabular['sex'] not in (None, 0, 1):
        raise Unscored('invalid_tabular_values')

    onda, mascara = cuerpo['waveform_uv'], cuerpo['observed']
    for matriz in (onda, mascara):
        if (not isinstance(matriz, list) or len(matriz) != DERIVACIONES
                or any(not isinstance(fila, list) or len(fila) != MUESTRAS for fila in matriz)):
            raise Unscored('invalid_shape')
    if any(type(v) is not bool for fila in mascara for v in fila) or not all(es_numero(v) for fila in onda for v in fila):
        raise Unscored('invalid_samples_or_mask')
    onda, mascara = np.array(onda, dtype=np.float64), np.array(mascara, dtype=bool)
    if not mascara.any() or np.any(onda[~mascara] != 0) or np.any(np.abs(onda) > np.finfo(np.float32).max):
        raise Unscored('invalid_samples_or_mask')
    return onda, mascara, tabular


def aplicar_rangos(tabular):
    """Un valor fisiológicamente imposible pasa a faltante; se informa solo su nombre."""
    valores = dict(tabular)
    for campo, (minimo, maximo) in RANGOS.items():
        valor = valores[campo]
        if valor is not None and not (minimo <= valor <= maximo and (campo != 'age_at_ecg' or valor > 0)):
            valores[campo] = None
    return valores, [campo for campo in CAMPOS if valores[campo] is None]


def responder_pedido(modelo, raw):
    try:
        onda, mascara, tabular = leer_pedido(raw)
        valores, faltantes = aplicar_rangos(tabular)
        puntaje = modelo.puntuar(onda, mascara, valores)
    except Unscored as error:
        return 422, {'status': 'unscored', 'reason': str(error)}
    if not (math.isfinite(puntaje) and 0 <= puntaje <= 1):
        raise ValueError('score_out_of_bounds')
    return 200, {'status': 'scored', 'model': MODELO, 'target': OBJETIVO, 'score': puntaje,
                 'missing_fields': faltantes, 'research_only': True, 'model_sha256': MODEL_SHA,
                 'preprocessing_sha256': PREPROCESSING_SHA, 'protocol_sha256': PROTOCOL_SHA}


class Server(HTTPServer):
    def __init__(self, direccion, modelo):
        super().__init__(direccion, Handler)
        self.modelo = modelo

    def handle_error(self, request, client_address):
        pass  # Nunca un traceback con datos externos.


class Handler(BaseHTTPRequestHandler):
    # Se aplica al socket antes de leer la línea de pedido: un cliente lento no traba al servidor de un solo hilo.
    timeout = 10

    def log_message(self, *_args):
        pass

    def responder(self, status, cuerpo):
        raw = json.dumps(cuerpo, allow_nan=False, separators=(',', ':')).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == '/ping':
            self.responder(200, {'status': 'ready', 'model': MODELO})
        else:
            self.responder(404, {'error': 'not_found'})

    def do_POST(self):
        if self.path != '/invocations':
            self.responder(404, {'error': 'not_found'})
            return
        largo = self.headers.get('Content-Length', '')
        if (self.headers.get('Transfer-Encoding') or self.headers.get('Content-Encoding')
                or not (largo.isascii() and largo.isdigit()) or len(largo) > 8 or not 0 < int(largo) <= MAX_REQUEST):
            self.responder(413, {'error': 'invalid_body_size'})
            return
        if self.headers.get('Content-Type', '').split(';')[0].strip().lower() != 'application/json':
            self.responder(415, {'error': 'json_required'})
            return
        try:
            raw = self.rfile.read(int(largo))
            if len(raw) != int(largo):
                self.responder(422, {'status': 'unscored', 'reason': 'invalid_request_fields'})
                return
            self.responder(*responder_pedido(self.server.modelo, raw))
        except Exception:
            self.responder(503, {'error': 'inference_unavailable'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paquete', type=Path, default=os.environ.get('MODEL_DIR'))
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18082)
    # SageMaker agrega "serve" al ejecutar el contenedor.
    parser.add_argument('modo', nargs='?', choices=['serve'])
    args = parser.parse_args()
    if args.paquete is None:
        parser.error('falta --paquete o la variable MODEL_DIR')
    try:
        modelo = Modelo(args.paquete)
    except IntegrityError as error:
        print(f'No se inicia: {error}', file=sys.stderr)
        return 1
    servidor = Server((args.host, args.port), modelo)
    print(f'{MODELO} listo en http://{args.host}:{args.port}', flush=True)
    servidor.serve_forever()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
