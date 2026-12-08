import numpy as np

from geopce.m4_control import cem, limits, value, YEARS
from geopce.market_backtest import Plant


def plant():
    return Plant(10,25,.5,.25,.75,990,.5,2e6,35000,.07)


def operations(schedules):
    shape = schedules.shape
    return np.stack((7*schedules,np.full(shape,130.),20*schedules,20*schedules,
                     30*schedules,np.full(shape,19.)),axis=-1)


def test_cem_keeps_committed_prefix_and_safe_constraints():
    chosen = np.ones(YEARS)
    fixed = [.8,.9,1.]
    chosen[:len(fixed)] = fixed
    prices = np.broadcast_to([60*8760, -20*100, 8760], (20,3))
    schedule,score,_ = cem(operations,2300,plant(),prices,10,np.random.default_rng(5),chosen,prefix=fixed)
    np.testing.assert_array_equal(schedule[:len(fixed)],fixed)
    assert np.all((schedule>=.7)&(schedule<=1.3))
    assert limits(operations(schedule[None,:]),10).item()
    assert score>=value(operations(chosen[None,:]),2300,plant(),prices)[0].item()


def test_negative_bypass_only_changes_negative_price_counterfactual():
    op = operations(np.ones((1,20)))
    prices = np.broadcast_to([60*8760,-20*100,8760],(20,3))
    guarded,loss = value(op,2300,plant(),prices)
    original,exposure = value(op,2300,plant(),prices,protect=False)
    assert guarded.item()>original.item()
    assert loss.item()==0<exposure.item()


def test_cumulative_envelope_preserves_committed_actions():
    from geopce.m4_control import respect_envelope

    actions = np.full((2,20),1.30)
    actions[:,:3] = .8
    envelope = np.full(20,.9).cumsum()
    restricted=respect_envelope(actions,envelope,3)
    np.testing.assert_array_equal(restricted[:,:3],actions[:,:3])
    assert (restricted.cumsum(1)<=envelope+1e-8).all()
    assert ((restricted>=.70)&(restricted<=1.30)).all()
