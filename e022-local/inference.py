"""Frozen E022 numeric inference contract."""
import hashlib
import importlib.util
from pathlib import Path
import re

import numpy as np

FIELDS = ('age_at_ecg','sex','ventricular_rate','pr_interval','qrs_duration','qt_corrected')
SHAPE = (12,5000)
PINS = {
    'net1d.py':'832bf90e05e20e62db6f9c7007acf7f0b1f739938ab80fa9b2c1ad438e8da7f7',
    '12_lead_ECGFounder.pth':'ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997',
    'e022_model.npz':'70a9d080cd64e8d5a8cb943e37a0fb1f0eccfe74d488239d7080de3430bceabf',
}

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
    try:
        wave=np.asarray(body['waveform_uv'])
        mask=np.asarray(body['observed'])
        if wave.dtype.kind not in 'iuf' or mask.dtype.kind not in 'biu' or not np.isin(mask,[0,1]).all():
            raise InputError('invalid_samples_or_mask')
        raw=np.array([[tab[k] for k in FIELDS]],dtype=float)
        return normalize(wave,mask.astype(bool)),raw
    except (ValueError,OverflowError,TypeError) as exc:
        if isinstance(exc,InputError): raise
        raise InputError('invalid_samples_or_mask') from None

def verified(root,name):
    path=root/name
    with path.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=PINS[name]: raise ValueError('Model artifact failed checksum verification.')
    return path

class Model:
    def __init__(self,root):
        import torch
        root=Path(root)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        source=verified(root,'net1d.py')
        weights=verified(root,'12_lead_ECGFounder.pth')
        head=verified(root,'e022_model.npz')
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
        with np.load(head,allow_pickle=False) as f: self.head=dict(f)

    def score(self,body):
        import torch
        from scipy.special import expit
        x,t=prepare(body)
        with torch.inference_mode(): _,z=self.net(torch.from_numpy(x))
        if z.shape!=(1,1024) or not torch.isfinite(z).all(): raise ValueError('Invalid embedding.')
        a=self.head
        missing=np.isnan(t)
        values=(np.where(missing,a['medians'],t)-a['mean'])/a['scale']
        features=np.concatenate([values,missing.astype(float),(z.numpy()-a['embedding_mean'])/a['embedding_scale']],axis=1)
        p=float(expit(features@a['augmented_coef'].reshape(-1)+float(a['augmented_intercept'][0]))[0])
        if not np.isfinite(p): raise ValueError('Invalid model score.')
        return p
