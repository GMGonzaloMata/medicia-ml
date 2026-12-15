"""Export the trained HVI head and tabular statistics to a pickle-free .npz.

Weights are never versioned (see .gitignore). Run locally, then pin the printed SHA-256 in inference.py.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

CHECKPOINT_SHA256='2c66e44cabcf68fab1e6c395d4ecabb9f74fbf8a748b151c43cc328b8f694093'

def sha256(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def export(checkpoint,contract,output):
    import torch
    if sha256(checkpoint)!=CHECKPOINT_SHA256: raise SystemExit('Checkpoint SHA-256 mismatch.')
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state['arm']!='founder_probe' or state['epoch']!=9: raise SystemExit('Unexpected checkpoint arm/epoch.')
    m=state['model']
    stats=json.loads(contract.read_text(encoding='utf-8'))['tabular_stats']
    arrays=dict(tab_w=m['tabular.0.weight'],tab_b=m['tabular.0.bias'],w1=m['head.1.weight'],b1=m['head.1.bias'],
                w2=m['head.4.weight'],b2=m['head.4.bias'])
    arrays={k:v.detach().cpu().numpy().astype(np.float32) for k,v in arrays.items()}
    arrays.update(medians=np.array(stats['medians'],dtype=np.float64),mean=np.array(stats['mean'],dtype=np.float64),
                  scale=np.array(stats['scale'],dtype=np.float64),missing_columns=np.array(stats['missing_columns'],dtype=np.int64))
    with output.open('xb') as f: np.savez(f,**arrays)
    print(sha256(output))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--contract',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    export(a.checkpoint,a.contract,a.output)
