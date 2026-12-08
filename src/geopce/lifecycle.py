"""Fixed-price lifecycle accounting and one-sided validation safety margins."""
from dataclasses import dataclass
from math import ceil

import numpy as np

from .m4_control import SECONDS, power


def well_extrema(producer_c, injector_mpa):
    """Use the worst producer drawdown and worst injector pressure."""
    return np.stack(((producer_c[..., :1]-producer_c).max(axis=(-1,-2)),
                     injector_mpa.max(axis=(-1,-2))), axis=-1)


@dataclass(frozen=True)
class SafetyMargin:
    drawdown_c: float
    injector_mpa: float

    @classmethod
    def calibrate(cls, predicted, observed, coverage=.90):
        """Use the finite-sample upper order statistic per endpoint."""
        predicted,observed = np.asarray(predicted),np.asarray(observed)
        if (predicted.shape!=observed.shape or predicted.ndim!=2 or predicted.shape[1]!=2
                or not len(predicted) or not np.isfinite(predicted).all()
                or not np.isfinite(observed).all()
                or (coverage is not None and not 0<coverage<1)):
            raise ValueError("Expected finite paired drawdown and pressure extrema")
        residuals = observed-predicted
        rank = len(residuals) if coverage is None else ceil((len(residuals)+1)*coverage)
        if rank>len(residuals):
            raise ValueError("Too few calibration cases for the requested coverage")
        return cls(*map(float,np.maximum(0,np.sort(residuals,axis=0)[rank-1])))

    def safe(self, producer_c, injector_mpa):
        drawdown,pressure = np.moveaxis(well_extrema(producer_c,injector_mpa),-1,0)
        return ((drawdown+self.drawdown_c)<=10)&((pressure+self.injector_mpa)<=35)


def lifecycle(operation, wells, depth, plant, *, heat_price, electricity_price):
    """Separate heat-only and electricity-only cash flows at fixed prices per MWh."""
    gross,_ = power(operation,depth,plant)
    hydro = plant.density_kg_m3*9.81*depth/1e6
    delivery = plant.delivery_pressure_mpa
    injection = (wells["injection_bhp_mpa"]-hydro+delivery).clip(min=0)
    production = (hydro+delivery-wells["production_bhp_mpa"]).clip(min=0)
    pump = ((injection*wells["injection_kg_s"]).sum(axis=-2)
            +(production*wells["production_kg_s"]).sum(axis=-2)
            )/(plant.density_kg_m3*plant.pump_efficiency)
    discount = (1+plant.discount_rate)**-np.arange(1,operation.shape[-2]+1,dtype=float)
    hours = SECONDS/3600
    heat = operation[...,0]
    discounted_heat = hours*(heat*discount).sum(axis=-1)
    # Imported power during net-negative years is an expense, not negative sales.
    exported = np.maximum(gross-pump,0)
    imported = np.maximum(pump-gross,0)
    discounted_power = hours*(exported*discount).sum(axis=-1)
    costs = plant.capex+plant.annual_fixed_opex*discount.sum()
    heat_cost = costs+electricity_price*hours*(pump*discount).sum(axis=-1)
    power_cost = costs+electricity_price*hours*(imported*discount).sum(axis=-1)
    with np.errstate(divide="ignore",invalid="ignore"):
        return dict(
            thermal_sweep=wells["sweep"],
            heat_recovery=heat.sum(axis=-1)*SECONDS*1e6/wells["initial_heat_j"],
            heat_recovery_curve=heat.cumsum(axis=-1)*SECONDS*1e6/np.asarray(wells["initial_heat_j"])[...,None],
            pump_ratio=pump.sum(axis=-1)/gross.sum(axis=-1),
            annual_pump_ratio=pump/gross,
            lcoh=np.where(discounted_heat>0,heat_cost/discounted_heat,np.inf),
            lcoe=np.where(discounted_power>0,power_cost/discounted_power,np.inf),
            heat_npv=heat_price*discounted_heat-heat_cost,
            power_npv=electricity_price*discounted_power-power_cost,
        )
