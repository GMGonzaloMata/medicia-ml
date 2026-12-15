"""Check the Linux server against the pre-existing E031 pipeline."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout, redirect_stderr
import urllib.request
import urllib.error

import numpy as np
from pdf_adapter import from_pdf, Unscored
from inference import prepare

ROOT=Path(__file__).resolve().parents[2]
PACKAGE=Path(__file__).resolve().parent
IMAGE='pfg-e022-sagemaker:pilot-1'

def check():
    import importlib.util
    spec=importlib.util.spec_from_file_location('reference_e031',ROOT/'fevi/E031/compare_pdf.py')
    reference=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    assert reference.load_module
    src=Path('D:/proyectos/anonimizacion/src')
    sys.path.insert(0,str(src))
    body=None
    docs=list(Path('D:/ejemplos_pdf').glob('*.pdf'))
    fingerprints={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in docs}
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        for p in docs:
            try:
                candidate=from_pdf(p.read_bytes())
            except Unscored:
                continue
            if body is not None:
                raise RuntimeError('Expected exactly one usable reference PDF.')
            body=candidate
        assert body is not None
        rt=reference.runtime()
        x,t=prepare(body)
        expected=float(rt[6]([(x[0],t[0])])[0])
    synth=dict(body,tabular=dict(body['tabular'],pr_interval=None))
    synth['waveform_uv']=np.tile(np.sin(np.linspace(0,50,5000)),(12,1)).tolist()
    synth['tabular']=dict(age_at_ecg=64,sex=1,ventricular_rate=70,pr_interval=None,qrs_duration=102,qt_corrected=410)
    xs,ts=prepare(synth)
    expected_synth=float(rt[6]([(xs[0],ts[0])])[0])
    with tempfile.TemporaryDirectory(prefix='pfg-e022-container-') as scratch:
        import tarfile
        with tarfile.open(PACKAGE/'model.tar.gz') as tf: tf.extractall(scratch,filter='data')
        token=subprocess.check_output(['docker','run','-d','--pull=never','-p','127.0.0.1::8080',
            '--mount',f'type=bind,source={scratch},target=/opt/ml/model,readonly',IMAGE,'serve'],text=True).strip()
        try:
            addr=subprocess.check_output(['docker','port',token,'8080/tcp'],text=True).strip()
            url='http://'+addr
            def call(route,body=None):
                req=urllib.request.Request(url+route,data=json.dumps(body,allow_nan=False).encode() if body is not None else None,
                       headers={'Content-Type':'application/json'})
                try:
                    with urllib.request.urlopen(req,timeout=4) as resp:
                        return resp.status,json.load(resp)
                except urllib.error.HTTPError as exc:
                    return exc.code,json.load(exc)
            start=time.monotonic()
            while True:
                try:
                    if call('/ping')==(200,{'status':'ready'}): break
                except (OSError,ValueError):
                    pass
                running=subprocess.check_output(['docker','inspect','--format','{{.State.Running}}',token],text=True).strip()
                if running!='true':
                    raise RuntimeError(subprocess.check_output(['docker','logs',token],stderr=subprocess.STDOUT,text=True)[-3000:])
                if time.monotonic()-start>75: raise RuntimeError('Linux container never became ready.')
                time.sleep(.75)
            checks={}
            for name,payload,reference_value in [('real_local_pdf',body,expected),('synthetic_missing_pr',synth,expected_synth)]:
                status,answer=call('/invocations',payload)
                assert status==200 and answer['status']=='scored' and answer['target']=='lvef_lte_45' and answer['research_only']
                delta=abs(answer['score']-reference_value)
                assert delta<1e-6
                checks[name]={'http':status,'parity_atol_1e_6':True}
            status,answer=call('/invocations',dict(body,observed=np.zeros((12,5000),bool).tolist()))
            assert status==422 and answer['status']=='unscored' and 'score' not in answer
            checks['unscored_contract']={'http':422,'score_present':False}
            status,answer=call('/missing')
            assert status==404
            checks['unknown_route']={'http':404}
            logs=subprocess.check_output(['docker','logs',token],stderr=subprocess.STDOUT)
            assert not logs.strip()
            checks['payload_scoring_logs_empty']=True
        finally:
            subprocess.run(['docker','rm','-f',token],check=True,stdout=subprocess.DEVNULL)
    assert fingerprints=={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in docs}
    print(json.dumps(dict(schema='e022-sagemaker-local-verification/v1',checks=checks,
        image_id=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',IMAGE],text=True).strip(),
        archive_sha256=hashlib.file_digest((PACKAGE/'model.tar.gz').open('rb'),'sha256').hexdigest(),
        aws_tested=False, originals_unchanged=True),indent=2))

if __name__=='__main__':
    check()
