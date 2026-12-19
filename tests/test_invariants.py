from pathlib import Path

import torch

from geopce.data import evaluation_masks, read_split, slice_sums
from geopce.models import PairedPCNO, initial_residual
from geopce.physics import mass_balance, water_viscosity, well_error
from geopce.wellbore import liquid_wellhead


def test_initial_parity_shape_finiteness_and_bridge_gradient():
    torch.manual_seed(15)
    base = PairedPCNO().eval()
    torch.manual_seed(15)
    model = PairedPCNO(coupled=True).eval()
    x, g = torch.randn(1,4,4,3,3,14), torch.randn(1,4)
    expected = base(x,g)
    actual = model(x,g,x[...,:2])
    assert actual.shape == (1,4,4,3,3,2)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert torch.isfinite(actual).all()
    actual.square().mean().backward()
    for bridge in model.bridges:
        grad = bridge.gate.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum()>0
    n = lambda net: sum(p.numel() for p in net.parameters())
    assert abs(n(model)/n(base)-1)<=.05
    ini = torch.randn(1,4,4,3,1,2)
    assert torch.equal(initial_residual(actual,ini)[...,0,:],ini.squeeze(-2))
    clone = PairedPCNO(coupled=True)
    clone.load_state_dict(model.state_dict(),strict=True)


def test_frozen_split_and_nan_safe_slice_totals():
    split = read_split(Path(__file__).resolve().parents[1] / 'code_ocean_capsule/experiments/capsule-split.json')
    assert {k:len(v) for k,v in split.items()} == {'fit':16,'val':4,'test':4}
    x = torch.zeros(1,5,5,3,21,14)
    x[:,2,2,1,:,2] = 1
    x[:,2,2,1,:,6] = 1
    masks = evaluation_masks(x, .5)
    y = torch.ones(*x.shape[:-1],2)
    p = 3*y
    y[:,2,2,1,20] = torch.nan
    p[:,2,2,1,20] = torch.nan
    sums = slice_sums(p,y,masks)
    assert torch.isfinite(sums).all()
    assert torch.all(sums[0] == 4*sums[2])
    assert torch.all(sums[1] == 2*sums[2])
    assert sums[2,2,0] == 19


def test_well_labels_match_prediction_dtype():
    p = torch.tensor([2.], dtype=torch.float64)
    label = torch.tensor([1.], dtype=torch.float32)
    result = well_error([p],[label],p)
    assert result.dtype == p.dtype and torch.allclose(result,p.new_tensor(1.))


def test_viscosity_si_values_and_piecewise_gradients():
    t = torch.tensor([40.,60.,100.],dtype=torch.float64,requires_grad=True)
    vis = water_viscosity(t)
    mid = (1+.015512*(t[:2]-20))
    expected = torch.cat((.001*mid.pow(-1.572),(.001*.02414*10**(247.8/(t[2:]+133.15)))))
    slopes = torch.cat((expected[:2]*(-1.572*.015512)/mid,
                        expected[2:]*(-247.8*torch.log(t.new_tensor(10)))/(t[2:]+133.15).square()))
    torch.testing.assert_close(vis,expected)
    torch.testing.assert_close(torch.autograd.grad(vis.sum(),t)[0],slopes)
    assert ((vis>1e-4)&(vis<1e-3)).all()


def test_closed_boundary_balanced_production_sink_sign():
    q=torch.tensor([4.,6.,1.])
    zero=torch.zeros_like(q)
    assert torch.equal(mass_balance(zero,zero,q,q),zero)
    assert torch.equal(mass_balance(zero,zero,zero,q),q)
    assert torch.equal(mass_balance(zero,zero,q,zero),-q)


def test_liquid_wellhead_gradients_and_no_flow():
    from geopce.wellbore import interpolate_cp
    table=torch.tensor([[4100.,4400.],[4150.,4500.]])
    t,p,q = [torch.tensor([v],requires_grad=True) for v in (150.,12.,40.)]
    head,loss=liquid_wellhead(t,p,q,torch.tensor(2200.),torch.tensor(.06),table)
    for grad in torch.autograd.grad(head.sum(),(t,p,q)):
        assert torch.isfinite(grad).all() and grad.abs().sum()>0
    assert torch.isfinite(loss).all()
    idle, idle_loss=liquid_wellhead(t,p,torch.zeros_like(q),torch.tensor(2200.),torch.tensor(.06),table)
    assert torch.equal(idle,t) and idle_loss.item()==0
    assert interpolate_cp(torch.tensor(1.),torch.tensor(.1),table)==4100
