from types import SimpleNamespace

import torch

from geopce.ema import CPUEMA
from geopce.models import PairedPCNO,M2_PADDING
from geopce.v31 import darcy,scheduled_lr


def test_v31_matches_base_and_temperature_heads_get_gradients():
    base=PairedPCNO(width=8,padding=M2_PADDING)
    new=PairedPCNO(width=8,padding=M2_PADDING,refinement=True,thermo_front=True)
    new.load_state_dict(base.state_dict(),strict=False)
    x=torch.rand(1,4,4,3,3,14)
    g=torch.rand(1,4)
    context=(x,torch.full_like(x[...,0],1e-11),5.,1e6)
    result=new(x,g,context)
    torch.testing.assert_close(base(x,g),result,rtol=0,atol=0)
    result[...,1].square().mean().backward()
    for head in (new.thermo_skip,new.front):
        grad=head.output.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum()>0
    assert all(p.grad is None or torch.count_nonzero(p.grad)==0 for p in new.pressure.parameters())
    assert darcy(x[...,0],context[1],5.)[0].shape==x[...,0].shape


def test_ema_retains_complex_weights_and_lr_stages():
    model=torch.nn.Module()
    model.register_parameter('complex_weight',torch.nn.Parameter(torch.tensor([1+2j])))
    cb=CPUEMA()
    cb.on_train_start(None,model)
    with torch.no_grad():
        model.complex_weight.fill_(3+4j)
    trainer=SimpleNamespace(global_step=1,state=SimpleNamespace(fn='fit'))
    cb.on_train_batch_end(trainer,model,None,None,0)
    cb.on_validation_start(trainer,model)
    assert model.complex_weight.imag.item()>2
    cb.on_validation_end(trainer,model)
    assert model.complex_weight.item()==3+4j
    assert [scheduled_lr(s,10) for s in (0,20,200)]==[3e-5,2.5e-4,2e-6]
