"""Read the synthetic reservoir snapshot without opening the capsule."""
from collections import Counter
from hashlib import file_digest
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import CONTROLS
from .m2_geometry import apply_control, case as synthetic_inputs

IDENTITY_STATS = {
    f'{name}_{moment}': value
    for name in ('Pini', 'Tini', 'qinj', 'Tinj', 'ppro', 'perm', 'poro', 'pres', 'temp')
    for moment, value in (('mean', 0.), ('std', 1.))
}
IDENTITY_STATS.update(global_mean=[0.]*4, global_std=[1.]*4, darts_well_units=True)


def partitions(root, expected=1200):
    snapshot = json.loads((root/'snapshot.json').read_text())
    cases = snapshot['cases']
    if snapshot['accepted'] != expected or len(cases) != expected:
        raise ValueError('Incomplete simulation snapshot')
    if len({c['geology_sha256'] for c in cases}) != expected or len({c['id'] for c in cases}) != expected:
        raise ValueError('Duplicate geology or case ID')
    if expected == 1200 and Counter(c['profile'] for c in cases) != {
        'constant': 600, 'three-stage': 240, 'dynamic': 360
    }:
        raise ValueError('Unexpected injection profile counts')
    split = {role: [] for role in ('fit','val','test')}
    for c in cases:
        if c['years'] != 20 or c.get('well_label_version') != 2:
            raise ValueError('Expected twenty simulation years and current exact heat reference')
        bin_ = int(c['geology_sha256'][:16],16)%10
        role = 'fit' if bin_<8 else ('val' if bin_==8 else 'test')
        if role != c['split']:
            raise ValueError('Split disagrees with geology digest')
        split[role].append(c)
    if not all(split.values()):
        raise ValueError('Empty fit, validation or test partition')
    return split


def read_case(root, case, verify=False):
    folder = root/f'm2-{case["id"]:04d}'
    if verify:
        required = {f'year-{i:02}.npy' for i in range(1,case['years']+1)} | {'well-labels.npz'}
        if set(case['checksums']) != required:
            raise ValueError('Unexpected artifact checksum set')
        for name, checksum in case['checksums'].items():
            with (folder/name).open('rb') as stream:
                if file_digest(stream,'sha256').hexdigest() != checksum:
                    raise ValueError(f'Checksum mismatch: {folder/name}')

    spatial, rock, initial = control_features(case)
    years = [np.load(folder/f'year-{i:02}.npy',allow_pickle=False) for i in range(1,case['years']+1)]
    target = torch.from_numpy(np.stack([initial,*years],axis=-2))
    return spatial,rock,target


def control_features(case,controls=None):
    """Construct model inputs from a manifest and optional control schedule."""
    fields, rock, schedule, geology, _ = synthetic_inputs(case["pattern"],case["seed"],case["profile"])
    if geology != case['geology_sha256'] or not np.array_equal(schedule,case['annual_rates_multiplier']):
        raise ValueError('Reconstructed geology or schedule disagrees with the snapshot')
    if controls is not None:
        fields,schedule=apply_control(fields,*controls)
    p,t,q,ti,pwf,k,phi = fields
    q *= np.r_[schedule[0],schedule]
    q /= np.maximum((q[...,0]!=0).sum(axis=2,keepdims=True)[...,None],1)
    shape = (*p.shape[:3],case["years"]+1)
    p,t,q,ti,pwf = (field[...,:shape[-1]] for field in (p,t,q,ti,pwf))
    spatial = np.empty((*shape,14),dtype=np.float32)
    spatial[...,:8] = np.stack(np.broadcast_arrays(p,t,(q>0).astype(np.float32)-(pwf<0),
                                                   q,ti,pwf,k,phi),axis=-1)
    x,y,z,year = np.ogrid[:shape[0],:shape[1],:shape[2],:shape[3]]
    for channel, mask in ((8,q),(9,pwf)):
        cells = np.argwhere(mask[...,0]!=0)
        distance = np.minimum.reduce([np.hypot(x[...,0]-i,y[...,0]-j) for i,j in np.unique(cells[:,:2],axis=0)])
        spatial[...,channel] = distance[...,None]/max(shape[:2])
    for channel, coords in enumerate((x,y,z,year),10):
        spatial[...,channel] = coords/max(shape[channel-10]-1,1)

    initial = np.stack((p[...,0]/1000,t[...,0]),axis=-1).astype(np.float32)
    return torch.from_numpy(spatial),torch.tensor(rock,dtype=torch.float32),initial


class DartCases(Dataset):
    def __init__(self, root, cases, normalizer=None,verify=False):
        self.root,self.cases,self.normalizer,self.verify = root,cases,normalizer,verify

    def __len__(self):
        return len(self.cases)

    def __getitem__(self,index):
        case = self.cases[index]
        x,g,y = read_case(self.root,case,self.verify)
        if self.normalizer is None:
            return x,g,y
        xm,xs,gm,gs,ym,ys,_ = self.normalizer
        normalized = (x-xm)/xs
        for ch in CONTROLS:
            normalized[...,ch].masked_fill_(x[...,ch]==0,0)
        with np.load(self.root/f'm2-{case["id"]:04d}'/'well-labels.npz',allow_pickle=False) as archive:
            wells = tuple(torch.from_numpy(archive[k]) for k in ('Temp_wh','Heat_wh','P_inj'))
        return dict(spatial=x,features=normalized,global_original=g,parameters=(g-gm)/gs,
                    target=(y-ym)/ys,wells=wells)
