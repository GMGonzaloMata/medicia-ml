"""Frozen HVI (E-018 combined) numeric inference contract.

Frozen ECGFounder backbone + small trained head. The head is evaluated in NumPy
from a pinned .npz file, so no pickled object is ever loaded.
"""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

FIELDS = ('age_at_ecg','sex','ventricular_rate','pr_interval','qrs_duration','qt_corrected')
SHAPE = (12,5000)
PINS = {
    'net1d.py':'832bf90e05e20e62db6f9c7007acf7f0b1f739938ab80fa9b2c1ad438e8da7f7',
    '12_lead_ECGFounder.pth':'ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997',
    'hvi_model.npz':'758ae9d9764104c963d783900514eb233d1573b55607fb92bd2de1d0bdd18e07',
}
HEAD_KEYS = ('tab_w','tab_b','w1','b1','w2','b2','medians','mean','scale','missing_columns')

class InputError(ValueError):
    """An input that cannot be scored."""

def normalize(wave,mask):
    if wave.shape!=SHAPE or mask.shape!=SHAPE or mask.dtype!=bool:
        raise InputError('invalid_shape')
    seen=wave[mask].astype(np.float64)
    if not len(seen) or not np.isfinite(seen).all():
        raise InputError('invalid_observed_signal')
    with np.errstate(over='ignore',invalid='ignore'):
        sigma=seen.std()
        if not np.isfinite(sigma) or sigma<1e-8:
            raise InputError('invalid_observed_signal')
        prepared=np.zeros((1,*SHAPE),dtype=np.float32)
        prepared[0,mask]=(seen-seen.mean())/sigma
    if not np.isfinite(prepared).all():
        raise InputError('invalid_observed_signal')
    return prepared

def prepare(body):
    """Validate the request. Returns (waveform (1,12,5000), observed fraction (12,), raw tabular (6,))."""
    if not isinstance(body,dict) or set(body)!={'waveform_uv','observed','tabular'}:
        raise InputError('invalid_request_fields')
    tab=body['tabular']
    if not isinstance(tab,dict) or set(tab)!=set(FIELDS):
        raise InputError('invalid_tabular_fields')
    try:
        if any(v is not None and (type(v) not in (int,float) or not np.isfinite(float(v))) for v in tab.values()):
            raise InputError('invalid_tabular_values')
    except OverflowError:
        raise InputError('invalid_tabular_values') from None
    if tab['sex'] not in (None,0,1):
        raise InputError('invalid_sex')
    if tab['sex'] is None:
        # The trained head has no missing-sex path: refuse instead of inventing a value.
        raise InputError('missing_sex')
    try:
        wave=np.asarray(body['waveform_uv'])
        mask=np.asarray(body['observed'])
        if wave.dtype.kind not in 'iuf' or mask.dtype.kind not in 'biu' or not np.isin(mask,[0,1]).all():
            raise InputError('invalid_samples_or_mask')
        raw=np.array([tab[k] if tab[k] is not None else np.nan for k in FIELDS],dtype=float)
        observed=mask.astype(bool)
        x=normalize(wave,observed)
        return x,observed.astype(np.float64).mean(axis=1),raw
    except (ValueError,OverflowError,TypeError) as exc:
        if isinstance(exc,InputError): raise
        raise InputError('invalid_samples_or_mask') from None

def tabular_features(raw,head):
    """Reproduce the E-018 ColumnTransformer: median impute + missing flags + standardize, sex passthrough."""
    cont=raw[[0,2,3,4,5]]
    missing=np.isnan(cont)
    imputed=np.where(missing,head['medians'],cont)
    flags=missing[head['missing_columns'].astype(int)].astype(np.float64)
    scaled=(np.concatenate([imputed,flags])-head['mean'])/head['scale']
    return np.concatenate([scaled,[raw[1]]])

def head_score(embedding,fraction,raw,head):
    """Forward pass of FounderHead (eval mode) in float64. Returns a probability-like score."""
    tab=np.maximum(tabular_features(raw,head)@head['tab_w'].T+head['tab_b'],0.)
    z=np.concatenate([np.asarray(embedding,dtype=np.float64).reshape(-1),fraction,tab])
    hidden=np.maximum(z@head['w1'].T+head['b1'],0.)
    logit=float(hidden@head['w2'].reshape(-1)+head['b2'].reshape(-1)[0])
    return float(0.5*(1.+np.tanh(logit/2.)))

def verified(root,name):
    path=root/name
    with path.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=PINS[name]: raise ValueError('Model artifact failed checksum verification.')
    return path

def load_head(path):
    with np.load(path,allow_pickle=False) as f:
        head={k:f[k].astype(np.float64) for k in HEAD_KEYS}
    expected={'tab_w':(32,8),'tab_b':(32,),'w1':(64,1068),'b1':(64,),'w2':(1,64),'b2':(1,),
              'medians':(5,),'mean':(7,),'scale':(7,),'missing_columns':(2,)}
    if any(head[k].shape!=s for k,s in expected.items()) or not all(np.isfinite(v).all() for v in head.values()):
        raise ValueError('Invalid head artifact.')
    return head

class Model:
    def __init__(self,root):
        import torch
        root=Path(root)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        source=verified(root,'net1d.py')
        weights=verified(root,'12_lead_ECGFounder.pth')
        head=verified(root,'hvi_model.npz')
        spec=importlib.util.spec_from_file_location('frozen_net1d',source)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        net=mod.Net1D(in_channels=12,base_filters=64,ratio=1,filter_list=[64,160,160,400,400,1024,1024],
            m_blocks_list=[2,2,2,3,3,4,4],kernel_size=16,stride=2,groups_width=16,n_classes=150,
            use_bn=False,use_do=False,return_features=True)
        scalar=__import__('numpy._core.multiarray',fromlist=['scalar']).scalar
        with torch.serialization.safe_globals([np.dtype,type(np.dtype('float64')),type(np.dtype('float32')),
                (scalar,'numpy.core.multiarray.scalar'),(scalar,'numpy._core.multiarray.scalar')]):
            state=torch.load(weights,map_location='cpu',weights_only=True)
        net.load_state_dict(state['state_dict'],strict=True)
        net.dense=torch.nn.Identity()
        self.net=net.eval().requires_grad_(False)
        self.head=load_head(head)

    def score(self,body):
        import torch
        x,fraction,raw=prepare(body)
        with torch.inference_mode(): _,z=self.net(torch.from_numpy(x))
        if z.shape!=(1,1024) or not torch.isfinite(z).all(): raise ValueError('Invalid embedding.')
        p=head_score(z.numpy(),fraction,raw,self.head)
        if not np.isfinite(p): raise ValueError('Invalid model score.')
        return p
