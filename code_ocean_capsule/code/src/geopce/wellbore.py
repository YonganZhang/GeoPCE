"""A differentiable single-phase training approximation to the exact wellbore."""
from functools import lru_cache
import math

import torch
from iapws import IAPWS97


@lru_cache(maxsize=1)
def liquid_cp_table():
    """Specific heat (J/kg/K), with subcooled endpoint extension at saturation."""
    pressures = torch.linspace(1, 80, 40, dtype=torch.float64)
    temperatures = torch.linspace(0.1, 350, 71, dtype=torch.float64)
    table = []
    for pressure in pressures.tolist():
        limit = 350
        if pressure < 22.064:
            limit = min(limit, IAPWS97(P=pressure, x=0).T - 273.15 - 1)
        table.append([IAPWS97(P=pressure, T=min(temp, limit)+273.15).cp*1000
                      for temp in temperatures.tolist()])
    return torch.tensor(table)


def interpolate_cp(pressure, temperature, table):
    table = table.to(temperature)
    pressure = pressure.to(temperature)
    u = (pressure.clamp(1, 80)-1) * (table.shape[0]-1)/79
    v = (temperature.clamp(.1, 350)-.1) * (table.shape[1]-1)/349.9
    i = u.floor().long().clamp(max=table.shape[0]-2)
    j = v.floor().long().clamp(max=table.shape[1]-2)
    a, b = u-i, v-j
    return torch.lerp(torch.lerp(table[i,j], table[i,j+1], b),
                      torch.lerp(table[i+1,j], table[i+1,j+1], b), a)


def liquid_wellhead(bht, bhp, flow, depth, gradient, table):
    """Integrate plug flow against a linear formation profile at fixed cp.

    Conductance matches the t_days=0 capsule convention. Hydrostatic work
    contributes to the temperature change. Phase transitions and frictional
    acceleration are represented only by the exact evaluation solver.
    """
    cp = interpolate_cp(bhp, bht, table)
    flowing = flow > 0
    mass_rate = flow.clamp_min(.1)
    conductance = 2*math.pi  # 2 pi * outside radius 0.1 m * U = 10 W/m²/K
    attenuation = conductance/(mass_rate*cp)
    length = depth*attenuation
    decay = torch.exp(-length)
    offset = (gradient-9.80665/cp)/attenuation
    head = 15 + (bht-15-gradient*depth)*decay + offset*(-torch.expm1(-length))
    heat = mass_rate*(cp*(bht-head)-9.80665*depth)
    return torch.where(flowing,head,bht), torch.where(flowing,heat,0)


def training_wells(bht, bhp, flow, depth, initial_temperature, table):
    heads, losses = [], []
    for index, (t, p, q) in enumerate(zip(bht,bhp,flow)):
        length = depth[index]
        gradient = initial_temperature[index].max()/length
        h, loss = liquid_wellhead(t,p,q,length,gradient,table)
        heads.append(h)
        losses.append(loss)
    return heads, losses
