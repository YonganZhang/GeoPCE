"""M2.5 diagnostics shared by validation and the paired continuation."""
import numpy as np
import torch


def set_direction(model, direction):
    if direction not in ('both','p2t','t2p','none'):
        raise ValueError('Invalid coupling direction')
    for bridge in model.bridges or ():
        bridge.direction = direction


def plateau(last_three):
    """Each column is a field's overall validation MRE in percent."""
    values = np.asarray(last_three,dtype=float)
    if values.shape != (3,2) or not np.isfinite(values).all() or (values<0).any():
        raise ValueError('Expected three finite validation epochs for both fields')
    averages = values.mean(axis=0)
    spans = np.divide(np.ptp(values,axis=0),averages,out=np.zeros(2),where=averages>0)
    return spans


def heat_samples(predictions, truths):
    return torch.cat([torch.stack((pred.reshape(-1),truth.to(pred).reshape(-1)),-1)
                      for pred,truth in zip(predictions,truths)]).detach().cpu().numpy()


def heat_summary(samples):
    pred,truth = np.asarray(samples,dtype=np.float64).T
    if not np.isfinite(samples).all() or len(truth)==0:
        raise ValueError('Expected finite production heat pairs')
    error = np.abs(pred-truth)
    scale = np.abs(truth)
    relative = error/(scale+1e-8)
    floor = np.quantile(scale,.1)
    tail = scale<=floor
    return {
        'count': len(truth),
        'min_abs_mw': float(scale.min()/1e6),
        'p10_abs_mw': float(floor/1e6),
        'median_abs_mw': float(np.median(scale)/1e6),
        'mae_mw': float(error.mean()/1e6),
        'rmse_mw': float(np.sqrt(np.mean(error**2))/1e6),
        'mape_percent': float(100*relative.mean()),
        'wape_percent': float(100*error.sum()/scale.sum()) if scale.sum() else None,
        'smallest_decile_error_share': float(relative[tail].sum()/relative.sum()) if relative.sum() else 0.,
    }
