import torch

from geopce.models import LocalWellRefinement


def test_local_refinement_identity_gradient_and_distance():
    branch=LocalWellRefinement(8)
    x=torch.randn(1,8,4,4,3,2)
    near=torch.zeros_like(x[:,:1])
    head=torch.ones_like(near)
    update=branch(x,near,head)
    assert torch.equal(update,torch.zeros_like(x))
    update.sum().backward()
    assert torch.isfinite(branch.output.weight.grad).all()
    assert branch.output.weight.grad.abs().sum()>0
    with torch.no_grad():
        branch.output.weight.zero_()
        branch.output.bias.fill_(1)
        torch.testing.assert_close(branch(x,near,head),torch.ones_like(x))
        torch.testing.assert_close(branch(x,near+1,head),torch.full_like(x,.15))


def test_v3_starts_from_exact_paired_base():
    from geopce.models import M2_PADDING, PairedPCNO

    baseline=PairedPCNO(width=8,padding=M2_PADDING).eval()
    refined=PairedPCNO(width=8,padding=M2_PADDING,refinement=True).eval()
    missing,unexpected=refined.load_state_dict(baseline.state_dict(),strict=False)
    assert missing and all(key.startswith('refinement.') for key in missing)
    assert not unexpected
    fields=torch.randn(1,4,4,3,3,14)
    global_fields=torch.randn(1,4)
    distance=torch.rand(*fields.shape[:-1],2)
    with torch.no_grad():
        torch.testing.assert_close(refined(fields,global_fields,distance),baseline(fields,global_fields),
                                   rtol=0,atol=0)
