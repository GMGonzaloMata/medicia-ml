"""Prepare a Mortara PDF locally. Never send or store the original PDF."""
import re
from pathlib import Path
from io import BytesIO

import numpy as np

class Unscored(ValueError):
    pass

def number(value, qtc=False):
    if value is None: return None
    value=str(value)
    if qtc and '/' in value: value=value.split('/',1)[1]
    m=re.search(r'[+-]?\d+(?:[.,]\d+)?',value)
    return float(m[0].replace(',','.')) if m else None

def from_pdf(data):
    from anonimizacion.dominio.errores import ErrorParseo
    from anonimizacion.extraccion.texto_pymupdf import extraer_texto_de_flujo
    from anonimizacion.extraccion.trazos_pymupdf import capturar_trazos
    from anonimizacion.parseo.ecg_mortara import ParseadorEcgMortara
    try:
        d=ParseadorEcgMortara().parsear(extraer_texto_de_flujo(BytesIO(data),
           capturador_para=lambda _:capturar_trazos))
    except ErrorParseo:
        raise Unscored('pdf_reader_rejected') from None
    c=d.contenido
    sig=c.senal
    if sig is None or sig.frecuencia_hz!=500 or sig.version_extractor!=2:
        raise Unscored('unsupported_or_missing_waveform')
    w,mask=np.asarray(sig.muestras_uv),np.asarray(sig.mascara)
    if w.shape!=(12,5000) or mask.shape!=w.shape or mask.dtype!=bool or not mask.any():
        raise Unscored('invalid_reader_output')
    if not np.isfinite(w[mask]).all() or np.ptp(w[mask].astype(float))==0:
        raise Unscored('invalid_observed_signal')
    tab=dict(age_at_ecg=number(d.adicionales.get('edad')),sex={'Male':1,'Female':0}.get(d.adicionales.get('sexo')),
             ventricular_rate=number(c.vent_rate),pr_interval=number(c.pr_interval),
             qrs_duration=number(c.qrs_duration),qt_corrected=number(c.qt_qtc,True))
    return dict(waveform_uv=np.where(mask,w,0).tolist(),observed=mask.tolist(),tabular=tab)
