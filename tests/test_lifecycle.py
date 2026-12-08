
import numpy as np

from geopce.lifecycle import SafetyMargin, lifecycle, well_extrema
from geopce.m2_geometry import apply_control, case
from geopce.market_backtest import Plant


def test_wellwise_modifiers_preserve_geometry_and_scale_only_selected_wells():
    fields, _, _, _, _ = case("2+2", 3)
    scales = np.column_stack((np.full(20,.75),np.linspace(.9,1.25,20)))
    changed,factors = apply_control(fields,scales,np.zeros(20))
    q0,q1 = fields[2],changed[2]
    assert np.array_equal(factors,np.ones(20))
    for well,(x,y) in enumerate(((20,25),(20,55))):
        np.testing.assert_allclose(q1[x,y,:,1:],q0[x,y,:,1:]*scales[:,well])
        np.testing.assert_allclose(q1[x,y,:,0],q1[x,y,:,1])
    assert np.array_equal(q0!=0,q1!=0)
    assert np.array_equal(changed[4],fields[4])


def test_safety_margins_apply_to_the_worst_well_and_year():
    residuals=np.stack((np.arange(123)/100,np.arange(123)/200),axis=1)
    margin=SafetyMargin.calibrate(np.zeros_like(residuals),residuals)
    assert margin==SafetyMargin(1.11,.555)
    temp=np.array([[[150,150,150],[150,141,145]],[[140,140,140],[140,132,136]]])
    pressure=np.array([[[30,34,30]],[[30,34,30]]])
    assert np.array_equal(well_extrema(temp,pressure),[[9,34],[8,34]])
    assert margin.safe(temp,pressure).tolist()==[False,True]


def test_lifecycle_uses_well_specific_parasitic_pressure_and_fixed_prices():
    operation=np.array([[4,150,40,40,20,12],[4,150,40,40,20,12]])
    plant=Plant(8,25,.5,.25,.75,990,.5,2e6,35000,.07)
    wells=dict(injection_bhp_mpa=np.array([[20,20],[16,16]]),injection_kg_s=np.full((2,2),20),
               production_bhp_mpa=np.array([[12,12]]),production_kg_s=np.full((1,2),40),
               sweep=np.array([.1,.2]),initial_heat_j=1e16)
    def evaluate(**changes):
        return lifecycle(operation,{**wells,**changes},1500,plant,heat_price=35,electricity_price=60)
    baseline=evaluate()
    high_pump=evaluate(injection_bhp_mpa=np.full((2,2),20))
    assert high_pump["pump_ratio"]>baseline["pump_ratio"]
    assert high_pump["lcoh"]>baseline["lcoh"]
    assert high_pump["power_npv"]<baseline["power_npv"]
    assert baseline["heat_recovery"]==4*2*365*86400*1e6/1e16
