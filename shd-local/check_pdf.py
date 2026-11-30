"""Compuerta de compatibilidad: PDF -> extractor de MedicIA -> adaptador del paquete SHD.

Muestra solo formas, nombres de campos y aceptación o rechazo. Nunca imprime señal, mediciones ni texto del PDF.
Uso: python -I -B check_pdf.py <pdf> --medicia <repo> --paquete <paquete> [--export <carpeta fuera de los repositorios>]
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

CAMPOS = ('age_at_ecg', 'sex', 'ventricular_rate', 'pr_interval', 'qrs_duration', 'qt_corrected')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf', type=Path)
    parser.add_argument('--medicia', required=True, type=Path)
    parser.add_argument('--paquete', required=True, type=Path)
    parser.add_argument('--export', type=Path)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    sys.path.append(str(base / 'reader' / 'src'))
    sys.path.append(str(args.medicia.resolve() / 'runtime' / 'pdf-e022'))
    sys.path.append(str(args.paquete.resolve()))

    import extractor
    from modelo_hvi.adaptadores import instituto
    from modelo_hvi.formato_unico import DERIVACIONES, armar_entrada, mascara_esquema_pdf

    try:
        extraccion = extractor.extract(args.pdf.read_bytes())
    except extractor.Rejected as error:
        print(f'EXTRACTOR: rechazado ({error})')
        return 1
    leads = {lead['name']: lead for lead in extraccion['leads']}
    onda = np.array([leads[name]['samples'] for name in DERIVACIONES], dtype=np.float64)
    mascara = np.array([leads[name]['observed'] for name in DERIVACIONES], dtype=bool)
    medidas = extraccion['measurements']
    valores = {
        'age_at_ecg': medidas['age']['value'],
        'sex': {'female': 0, 'male': 1}.get(medidas['sex']),
        **{campo: medidas[campo]['value'] for campo in CAMPOS[2:]},
    }
    ausentes = [campo for campo in CAMPOS if valores[campo] is None]
    print(f"EXTRACTOR: aceptado, señal {onda.shape} a {extraccion['samplingHz']} Hz")
    print(f'EXTRACTOR: variables ausentes: {ausentes or "ninguna"}')

    try:
        senal, observada = instituto.AdaptadorInstituto().convertir_lote(
            onda[None], mascara[None], extraccion['samplingHz'], int(extraccion['extractorVersion']))
    except instituto.ErrorContratoInstituto as error:
        nominal = mascara_esquema_pdf()
        print(f'ADAPTADOR: rechazado ({type(error).__name__})')
        for indice, name in enumerate(DERIVACIONES):
            real, esperada = np.flatnonzero(mascara[indice, ::2]), np.flatnonzero(nominal[indice])
            rango = (int(real[0]), int(real[-1]), len(real)) if len(real) else None
            print(f'  {name}: observado {rango}, esperado {(int(esperada[0]), int(esperada[-1]), len(esperada))}')
        return 2
    entrada = armar_entrada(senal[0], observada[0])
    print(f'ADAPTADOR: aceptado, entrada {entrada.shape}, finita {bool(np.isfinite(entrada).all())}')

    if args.export:
        rangos = {'age_at_ecg': 'edad', 'ventricular_rate': 'frecuencia_ventricular', 'pr_interval': 'intervalo_pr',
                  'qrs_duration': 'duracion_qrs', 'qt_corrected': 'qt_corregido'}
        for campo, clave in rangos.items():
            minimo, maximo = instituto._RANGO_FISIOLOGICO_IMPOSIBLE[clave]
            valor = valores[campo]
            if valor is not None and not (minimo <= valor <= maximo and (campo != 'age_at_ecg' or valor > 0)):
                valores[campo] = None
        args.export.mkdir(parents=True, exist_ok=True)
        np.save(args.export / 'ecg_adaptada.npy', entrada)
        (args.export / 'variables.json').write_text(json.dumps(valores), encoding='utf-8')
        print(f'EXPORT: guardado en {args.export}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
