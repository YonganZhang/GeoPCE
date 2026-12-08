import torch

from geopce.models import AsymmetricBridge, log_permeability_context


def test_zero_init_and_asymmetric_gradient():
    bridge=AsymmetricBridge(8)
    p,t=(torch.randn(1,8,4,4,3,2,requires_grad=True) for _ in range(2))
    context=log_permeability_context(torch.full_like(p[:,0],100),torch.zeros_like(p[:,0]))
    p2,t2=bridge(p,t,context.permute(0,5,1,2,3,4))
    assert torch.equal(p,p2) and torch.equal(t,t2)
    assert torch.isfinite(context).all()
    (p2.square().mean()+t2.square().mean()).backward()
    for layer in (bridge.temperature_from_pressure,bridge.pressure_from_temperature):
        grad=layer.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum()>0
    with torch.no_grad():
        bridge.temperature_from_pressure.weight.fill_(.01)
        bridge.pressure_from_temperature.weight.fill_(.01)
    p2,t2=bridge(p,t,context.permute(0,5,1,2,3,4))
    assert torch.autograd.grad(t2.sum(),p,allow_unused=True)[0] is None
    assert torch.autograd.grad(p2.sum(),t)[0].abs().sum()>0


def test_comparison_variants_preserve_grid_and_initial_state():
    from geopce.models import M2_PADDING, PairedPCNO, SpatialUNet, initial_residual

    x = torch.rand(1,8,8,5,21,14)
    g = torch.rand(1,4)
    context = log_permeability_context(torch.exp(x[...,6]),x[...,2])
    anchor = x[...,:1,:2]
    baseline = PairedPCNO(width=8,padding=M2_PADDING).eval()
    coupled = PairedPCNO(coupled=True,asymmetric=True,width=8,padding=M2_PADDING).eval()
    result = coupled.load_state_dict(baseline.state_dict(),strict=False)
    assert not result.unexpected_keys and all(k.startswith('bridges.') for k in result.missing_keys)
    with torch.no_grad():
        expected = baseline(x,g)
        torch.testing.assert_close(coupled(x,g,context),expected)
        spectral = PairedPCNO(spectral_only=True,width=8,padding=M2_PADDING).eval()
        spatial = SpatialUNet(width=8).eval()
        for model in (spectral,spatial):
            prediction = initial_residual(model(x,g),anchor)
            assert prediction.shape == (*x.shape[:-1],2)
            assert torch.isfinite(prediction).all()
            assert torch.equal(prediction[...,:1,:],anchor)


def test_m25_gate_and_direction():
    from geopce.m25 import heat_summary, plateau, set_direction
    from geopce.models import AsymmetricBridge
    import numpy as np

    bridge = AsymmetricBridge(8)
    with torch.no_grad():
        bridge.pressure_from_temperature.bias.fill_(1)
        bridge.temperature_from_pressure.bias.fill_(2)
    model = torch.nn.Module()
    model.bridges = torch.nn.ModuleList([bridge])
    p = torch.zeros(1,8,4,4,2,2,requires_grad=True)
    t = torch.zeros_like(p)
    context = torch.zeros(1,2,4,4,2,2)
    set_direction(model,'p2t')
    pp,tt = bridge(p,t,context)
    assert torch.equal(pp,p) and torch.equal(tt,torch.full_like(t,2))
    assert torch.autograd.grad(tt.sum(),p,allow_unused=True)[0] is None
    set_direction(model,'t2p')
    pp,tt = bridge(p,t,context)
    assert torch.equal(pp,torch.ones_like(p)) and torch.equal(tt,t)
    assert (plateau([[1,2],[1.002,2],[1.004,2.1]]) <= .01).tolist()==[True,False]
    audit=heat_summary(np.array([[2e6,1e6],[10e6,10e6]]))
    assert audit['mae_mw']==.5 and audit['smallest_decile_error_share']==1


def test_reservoir_projection_and_global_constant_guard():
    from geopce.data import normalize_global
    from geopce.physics import conservative_production

    rho = torch.tensor([1000.,1002.,1004.,1003.,1001.,1001.]).reshape(1,2,1,1,3)
    volume = torch.tensor([3.,5.]).reshape(1,2,1,1,1)
    injection = torch.tensor([12.,14.,8.,8.]).reshape(1,2,1,1,2)
    weights = torch.tensor([1.,1.,3.,3.]).reshape(1,2,1,1,2)
    production = conservative_production(rho,volume,injection,weights,10.)
    accumulation = (rho*volume).sum((1,2,3)).diff()/10.
    torch.testing.assert_close(production.sum((1,2,3)),injection.sum((1,2,3))-accumulation)
    torch.testing.assert_close(production[:,1],3*production[:,0])
    output = normalize_global(torch.tensor([[10.,30.]]),torch.tensor([2.,24.]),torch.tensor([1e-6,3.]))
    torch.testing.assert_close(output,torch.tensor([[0.,2.]]))
