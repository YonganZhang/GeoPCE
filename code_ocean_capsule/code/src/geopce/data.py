"""Case-level capsule adapters and frozen evaluation masks."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

SLICES = ('overall', 'near_well', 'high_perm_channel', 'late_breakthrough_y15_20')
CONTROLS = (3, 4, 5)
CONTINUOUS = (0, 1, 3, 4, 5, 6, 7)


def load_chunk(path):
    return torch.load(path, map_location='cpu', mmap=True, weights_only=True)


def freeze_split(root, manifest):
    groups = defaultdict(list)
    for path in sorted(root.glob('chunk_*.pt')):
        chunk = load_chunk(path)
        for i, x in enumerate(chunk['spatial_params']):
            geometry = x[..., 0, 6:8].contiguous()
            digest = sha256(geometry.numpy().tobytes()).hexdigest()
            groups[digest].append(dict(chunk=path.name, index=i, geology_sha256=digest))
    assert sum(map(len, groups.values())) == 24
    split = {role: [] for role in ('fit', 'val', 'test')}
    candidates = []
    for group in groups.values():
        # Task 04 used these samples in the first three optimizer steps.
        if any(case['chunk'] == 'chunk_06.pt' for case in group):
            split['fit'].extend(group)
        else:
            candidates.append(group)
    random.Random(240603).shuffle(candidates)
    for role in ('test', 'val'):
        while len(split[role]) < 4 and candidates:
            split[role].extend(candidates.pop())
    for group in candidates:
        split['fit'].extend(group)
    manifest.write_text(json.dumps({'seed': 240603, 'splits': split}, indent=2) + '\n')
    return split


def read_split(manifest):
    split = json.loads(manifest.read_text())['splits']
    seen, geology = set(), set()
    for role in ('fit', 'val', 'test'):
        cases = split[role]
        keys = {(c['chunk'], c['index']) for c in cases}
        hashes = {c['geology_sha256'] for c in cases}
        if not keys or len(keys) != len(cases) or keys & seen or hashes & geology:
            raise ValueError('Empty or overlapping capsule split')
        seen |= keys
        geology |= hashes
    if len(seen) != 24:
        raise ValueError('Expected 24 cases')
    return split


class CapsuleCases(Dataset):
    def __init__(self, root, cases, normalizer=None):
        self.cases = cases
        self.chunks = {name: load_chunk(root/name) for name in {c['chunk'] for c in cases}}
        self.normalizer = normalizer

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        case = self.cases[index]
        d, i = self.chunks[case['chunk']], case['index']
        spatial = d['spatial_params'][i]
        target = torch.stack((d['pres'][i], d['temp'][i]), -1)
        global_params = d['global_params'][i]
        if self.normalizer is None:
            return spatial, global_params, target
        xm, xs, gm, gs, ym, ys, _ = self.normalizer
        x = (spatial - xm) / xs
        for ch in CONTROLS:
            x[..., ch].masked_fill_(spatial[..., ch] == 0, 0)
        return dict(spatial=spatial, global_original=global_params, features=x,
                    parameters=(global_params-gm)/gs, target=(target-ym)/ys,
                    wells=tuple(d[k][i] for k in ('Temp_wh','Heat_wh','P_inj')))


def fit_normalizer(fit):
    moments = [[] for _ in range(14)]
    globals_, labels, permeability = [], [], []
    for spatial, params, target in fit:
        globals_.append(params)
        labels.append(torch.stack((target.mean((0,1,2,3)), target.square().mean((0,1,2,3)))))
        permeability.append(spatial[..., 0, 6].flatten().clone())
        for ch in CONTINUOUS:
            values = spatial[..., ch]
            if ch in CONTROLS:
                values = values[values != 0]
            moments[ch].append(torch.stack((values.sum(dtype=torch.float64), values.square().sum(dtype=torch.float64),
                                            values.new_tensor(values.numel(), dtype=torch.float64))))
    xm, xs = torch.zeros(14), torch.ones(14)
    for ch in CONTINUOUS:
        a,b,n = torch.stack(moments[ch]).sum(0)
        xm[ch], xs[ch] = a/n, (b/n-(a/n)**2).clamp_min(1e-12).sqrt()
    g = torch.stack(globals_)
    ym, y2 = torch.stack(labels).mean(0)
    return xm, xs, g.mean(0), g.std(0, correction=0).clamp_min(1e-6), ym, (y2-ym.square()).clamp_min(1e-12).sqrt(), torch.tensor(np.quantile(torch.cat(permeability).numpy(), .9, overwrite_input=True), dtype=xm.dtype)


def normalize_global(parameters, mean, scale):
    active = scale >= 1e-3
    safe_scale = torch.where(active, scale, torch.ones_like(scale))
    return torch.where(active, (parameters-mean)/safe_scale, 0.)


def evaluation_masks(spatial, threshold):
    well = spatial[..., 0, 2].ne(0).float().unsqueeze(1)
    near = F.max_pool3d(well, (5, 5, 3), stride=1, padding=(2, 2, 1)).squeeze(1).bool()
    year = torch.arange(spatial.size(-2), device=spatial.device)
    producing = year >= 1
    return (
        producing,
        near[..., None] & producing,
        (spatial[..., 0, 6] >= threshold)[..., None] & producing,
        (year >= 15) & (year <= 20),
    )


def slice_sums(prediction, target, masks):
    sq, rel, counts = [], [], []
    for mask in masks:
        active = mask[..., None] & torch.isfinite(target)
        if (~torch.isfinite(prediction) & active).any():
            raise ValueError('Nonfinite prediction in an evaluation slice')
        delta = torch.where(active, prediction-target, 0).double()
        denom = torch.where(active, target.abs().clamp_min(1e-8), 1)
        sq.append(delta.square().sum((0,1,2,3,4)))
        rel.append((delta.abs()/denom).sum((0,1,2,3,4)))
        counts.append(active.sum((0,1,2,3,4)).double())
    return torch.stack((torch.stack(sq), torch.stack(rel), torch.stack(counts)))
