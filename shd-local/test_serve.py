"""Pruebas del servicio SHD con señal sintética.

Uso: set SHD_PAQUETE=<carpeta del paquete> && python -B -m unittest test_serve -v
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from urllib import request
from urllib.error import HTTPError

import numpy as np

import serve

PAQUETE = Path(os.environ['SHD_PAQUETE']).resolve()
VALORES = {'age_at_ecg': 60, 'sex': 1, 'ventricular_rate': 70, 'pr_interval': 160, 'qrs_duration': 90,
           'qt_corrected': 420}


def setUpModule():
    global MODELO, ONDA, MASCARA
    MODELO = serve.Modelo(PAQUETE)
    # Máscara 3x4 con tira V1 a 500 Hz y una señal inventada.
    MASCARA = np.repeat(MODELO.formato.mascara_esquema_pdf(), 2, axis=1)
    t = np.arange(serve.MUESTRAS) / serve.HZ
    ONDA = np.where(MASCARA, np.round(300 * np.sin(2 * np.pi * 1.2 * t) + np.arange(12)[:, None] * 10), 0)


def pedido(onda=None, mascara=None, **tabular):
    return json.dumps({
        'waveform_uv': (ONDA if onda is None else onda).tolist(),
        'observed': (MASCARA if mascara is None else mascara).tolist(),
        'tabular': {**VALORES, **tabular},
    }).encode()


class Puntaje(unittest.TestCase):
    def comparar_con_paquete(self, **tabular):
        status, cuerpo = serve.responder_pedido(MODELO, pedido(**tabular))
        self.assertEqual(status, 200)
        senal, observada = MODELO.instituto.AdaptadorInstituto().convertir_lote(
            ONDA[None].astype(float), MASCARA[None], 500, 2)
        valores, _ = serve.aplicar_rangos({**VALORES, **tabular})
        with tempfile.TemporaryDirectory() as temp:
            np.save(Path(temp) / 'ecg.npy', MODELO.formato.armar_entrada(senal[0], observada[0]))
            (Path(temp) / 'v.json').write_text(json.dumps(valores), encoding='utf-8')
            salida = subprocess.run(
                [sys.executable, '-E', '-s', '-B', str(PAQUETE / 'entrega_predecir.py'), '--ecg',
                 str(Path(temp) / 'ecg.npy'), '--tabular', str(Path(temp) / 'v.json'), '--adaptada'],
                capture_output=True, text=True, check=True, timeout=120)
        self.assertLess(abs(json.loads(salida.stdout)['puntaje'] - cuerpo['score']), 1e-4)
        return cuerpo

    def test_coincide_con_el_paquete(self):
        cuerpo = self.comparar_con_paquete()
        self.assertEqual(cuerpo['missing_fields'], [])

    def test_coincide_con_faltantes_y_fuera_de_rango(self):
        cuerpo = self.comparar_con_paquete(sex=None, qrs_duration=5)
        self.assertEqual(cuerpo['missing_fields'], ['sex', 'qrs_duration'])

    def test_informa_las_huellas_cargadas(self):
        _, cuerpo = serve.responder_pedido(MODELO, pedido())
        self.assertEqual((cuerpo['model_sha256'], cuerpo['preprocessing_sha256'], cuerpo['protocol_sha256']),
                         (serve.MODEL_SHA, serve.PREPROCESSING_SHA, serve.PROTOCOL_SHA))
        self.assertNotIn('umbral', json.dumps(cuerpo))


class Rangos(unittest.TestCase):
    def test_limites(self):
        for campo, (minimo, maximo) in serve.RANGOS.items():
            dentro = [maximo, 1 if campo == 'age_at_ecg' else minimo]
            fuera = [maximo + 1, 0 if campo == 'age_at_ecg' else minimo - 1]
            for valor in dentro:
                self.assertEqual(serve.aplicar_rangos({**VALORES, campo: valor})[1], [], (campo, valor))
            for valor in fuera:
                self.assertEqual(serve.aplicar_rangos({**VALORES, campo: valor})[1], [campo], (campo, valor))


class Rechazos(unittest.TestCase):
    def motivo(self, raw):
        status, cuerpo = serve.responder_pedido(MODELO, raw)
        self.assertEqual(status, 422)
        self.assertEqual(set(cuerpo), {'status', 'reason'})
        return cuerpo['reason']

    def test_campos(self):
        self.assertEqual(self.motivo(b'{'), 'invalid_request_fields')
        self.assertEqual(self.motivo(b'{"waveform_uv": []}'), 'invalid_request_fields')
        self.assertEqual(self.motivo(pedido(otro=1)), 'invalid_request_fields')

    def test_variables(self):
        for cambio in ({'sex': 2}, {'age_at_ecg': 'x'}, {'pr_interval': True}, {'qt_corrected': float('inf')}):
            self.assertEqual(self.motivo(pedido(**cambio)), 'invalid_tabular_values', cambio)

    def test_forma(self):
        self.assertEqual(self.motivo(pedido(onda=ONDA[:11])), 'invalid_shape')

    def test_muestras_y_mascara(self):
        sucia = ONDA.copy()
        sucia[~MASCARA] = 1
        self.assertEqual(self.motivo(pedido(onda=sucia)), 'invalid_samples_or_mask')
        self.assertEqual(self.motivo(pedido(mascara=MASCARA.astype(int))), 'invalid_samples_or_mask')

    def test_otra_disposicion(self):
        self.assertEqual(self.motivo(pedido(mascara=np.ones_like(MASCARA))), 'unsupported_layout')


class Http(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.servidor = serve.Server(('127.0.0.1', 0), MODELO)
        threading.Thread(target=cls.servidor.serve_forever, daemon=True).start()
        cls.url = f'http://127.0.0.1:{cls.servidor.server_port}'

    @classmethod
    def tearDownClass(cls):
        cls.servidor.shutdown()
        cls.servidor.server_close()

    def test_ping_y_puntaje(self):
        with request.urlopen(self.url + '/ping', timeout=10) as respuesta:
            self.assertEqual(json.load(respuesta), {'status': 'ready', 'model': 'shd-fusion'})
        envio = request.Request(self.url + '/invocations', data=pedido(), headers={'Content-Type': 'application/json'})
        with request.urlopen(envio, timeout=30) as respuesta:
            self.assertEqual(json.load(respuesta)['status'], 'scored')

    def test_rechazos_de_transporte(self):
        casos = [(self.url + '/otra', b'{}', 'application/json', 404),
                 (self.url + '/invocations', b'{}', 'text/plain', 415)]
        for url, datos, tipo, esperado in casos:
            with self.assertRaises(HTTPError) as error:
                request.urlopen(request.Request(url, data=datos, headers={'Content-Type': tipo}), timeout=10)
            self.assertEqual(error.exception.code, esperado)
            error.exception.close()


class Integridad(unittest.TestCase):
    def test_no_arranca_con_un_archivo_alterado(self):
        for nombre in ('preprocesamiento.json', 'shd01.py'):
            with tempfile.TemporaryDirectory() as temp:
                copia = Path(temp) / 'paquete'
                shutil.copytree(PAQUETE, copia, ignore=shutil.ignore_patterns('__pycache__'))
                with (copia / nombre).open('ab') as archivo:
                    archivo.write(b'\n')
                with self.assertRaises(serve.IntegrityError):
                    serve.verificar(copia)


    def test_no_arranca_con_codigo_sin_huella(self):
        with tempfile.TemporaryDirectory() as temp:
            copia = Path(temp) / 'paquete'
            shutil.copytree(PAQUETE, copia, ignore=shutil.ignore_patterns('__pycache__'))
            (copia / 'modelo_hvi' / '__init__.py').write_text('')
            with self.assertRaises(serve.IntegrityError):
                serve.verificar(copia)

if __name__ == '__main__':
    unittest.main()
