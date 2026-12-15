"""Parity: the NumPy head must reproduce the notebook's FounderHead (PyTorch) on the same checkpoint.

Needs torch and the pinned artifacts. Uses synthetic inputs only; no patient data.
"""
import argparse
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn

from inference import PINS, verified, load_head, head_score, tabular_features, normalize

class FounderHead(nn.Module):  # copied from E-018_ecgfounder_iteracion.ipynb (cell 9)
    def __init__(self):
        super().__init__()
        self.tabular = nn.Sequential(nn.Linear(8,32),nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(.3),nn.Linear(1024+12+32,64),nn.ReLU(),nn.Dropout(.3),nn.Linear(64,1))
    def forward(self, f, tabular):
        return self.head(torch.cat([f,self.tabular(tabular)],dim=1)).squeeze(1)

def main(artifacts, checkpoint, cases):
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)['model']
    ref=FounderHead(); ref.load_state_dict(state,strict=True); ref.eval()
    head=load_head(verified(artifacts,'hvi_model.npz'))
    rng=np.random.default_rng(0)
    worst=0.
    for i in range(cases):
        z=rng.normal(0,1,1024).astype(np.float32)*rng.uniform(.2,3)
        frac=np.where(rng.random(12)<.5,1.,rng.uniform(.1,.5,12))
        raw=np.array([rng.uniform(20,95),rng.integers(0,2),rng.uniform(40,140),rng.uniform(100,260),
                      rng.uniform(70,160),rng.uniform(360,520)])
        for col in rng.choice([0,2,3,4,5],size=rng.integers(0,3),replace=False): raw[col]=np.nan
        t8=tabular_features(raw,head).astype(np.float32)
        with torch.no_grad():
            p_ref=float(torch.sigmoid(ref(torch.from_numpy(np.concatenate([z,frac.astype(np.float32)]))[None],torch.from_numpy(t8)[None]))[0])
        p=head_score(z,frac,raw,head)
        worst=max(worst,abs(p-p_ref))
    print('head cases',cases,'max abs diff',worst)
    assert worst<1e-5
    # Full path with the real frozen backbone on a synthetic ECG.
    if importlib.util.find_spec('matplotlib') is None:  # net1d only imports it for plotting helpers
        stub=types.ModuleType('matplotlib'); stub.pyplot=types.ModuleType('matplotlib.pyplot')
        sys.modules.update({'matplotlib':stub,'matplotlib.pyplot':stub.pyplot})
    spec=importlib.util.spec_from_file_location('n',verified(artifacts,'net1d.py'))
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    net=mod.Net1D(in_channels=12,base_filters=64,ratio=1,filter_list=[64,160,160,400,400,1024,1024],
        m_blocks_list=[2,2,2,3,3,4,4],kernel_size=16,stride=2,groups_width=16,n_classes=150,
        use_bn=False,use_do=False,return_features=True)
    pk=torch.load(verified(artifacts,'12_lead_ECGFounder.pth'),map_location='cpu',weights_only=False)
    net.load_state_dict(pk['state_dict'],strict=True); net.dense=nn.Identity(); net.eval()
    t=np.arange(5000)/500.
    wave=np.stack([np.sin(2*np.pi*(1.1+.05*k)*t)*(1+.2*k)+.1*rng.normal(size=5000) for k in range(12)])
    mask=np.zeros((12,5000),bool)
    for idx,s in [([0,1,2],0),([3,4,5],1250),([7,8],2500),([9,10,11],3750)]: mask[idx,s:s+1238]=True
    mask[6]=True
    x=normalize(wave*mask,mask)
    with torch.no_grad():
        _,emb=net(torch.from_numpy(x))
        xm=torch.cat([torch.from_numpy(x),torch.from_numpy(np.repeat(mask[None],1,0).astype(np.float32))],dim=1)
        _,emb2=net(xm[:,:12])
        f=torch.cat([emb2,xm[:,12:].mean(-1)],dim=1)
        raw=np.array([64,1,73,np.nan,100,420.])
        t8=torch.from_numpy(tabular_features(raw,head).astype(np.float32))[None]
        p_ref=float(torch.sigmoid(ref(f,t8))[0])
    p=head_score(emb.numpy(),mask.astype(float).mean(axis=1),raw,head)
    print('full path',p,p_ref,abs(p-p_ref))
    assert abs(p-p_ref)<1e-5
    print('PARITY OK')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--artifacts',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--cases',type=int,default=200)
    a=ap.parse_args()
    main(a.artifacts,a.checkpoint,a.cases)
