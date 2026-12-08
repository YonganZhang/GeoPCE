"""Offline fixed-control valuation against native historical settlements."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Plant:
    design_heat_mw: float
    sink_c: float
    carnot_fraction: float
    part_load_penalty: float
    pump_efficiency: float
    density_kg_m3: float
    delivery_pressure_mpa: float
    capex: float
    annual_fixed_opex: float
    discount_rate: float


def plant_power(annual,plant):
    u=annual.copy()
    tk = u.wellhead_c+273.15
    if (tk<=0).any() or plant.sink_c<=-273.15:
        raise ValueError('Invalid absolute temperatures')
    load = (u.heat_mw/plant.design_heat_mw).clip(0,1)
    eta = (1-(273.15+plant.sink_c)/tk).clip(0,1)*plant.carnot_fraction
    eta *= 1-plant.part_load_penalty*(1-load)**2
    u['gross_mw'] = u.heat_mw.clip(upper=plant.design_heat_mw)*eta
    hydro = plant.density_kg_m3*9.81*u.depth_m/1e6
    injection=(u.inj_bhp_mpa-hydro+plant.delivery_pressure_mpa).clip(lower=0)
    production=(hydro+plant.delivery_pressure_mpa-u.prod_bhp_mpa).clip(lower=0)
    u['pump_mw'] = (injection*u.inj_kg_s+production*u.prod_kg_s)/(plant.density_kg_m3*plant.pump_efficiency)

    return u


def settle(prices, annual, plant, start_year, *, partial_first_year=False, protect_negative=False):
    """Map end-of-simulation-year plant values to UTC calendar years by hold."""
    prices = prices.sort_values('interval_start_utc').reset_index(drop=True).copy()
    if not isinstance(prices.interval_start_utc.dtype,pd.DatetimeTZDtype):
        raise ValueError('Settlement timestamps must carry a timezone')
    p = prices.interval_start_utc.dt.tz_convert('UTC')
    minutes = prices.interval_minutes.to_numpy()
    if (prices.empty or p.isna().any() or not np.isfinite(prices.price_per_mwh).all()
        or not np.isin(minutes,[5,15,30,60]).all()
        or prices.currency.nunique()!=1 or prices.area.nunique()!=1):
        raise ValueError('Expected finite native prices for one area and one currency')
    end = p+pd.to_timedelta(minutes,unit='min')
    if not np.array_equal(end.iloc[:-1].array.asi8,p.iloc[1:].array.asi8):
        raise ValueError('Settlement intervals must join with no gaps or overlaps')
    if not (plant.design_heat_mw>0 and plant.density_kg_m3>0
            and 0<plant.pump_efficiency<=1 and 0<=plant.carnot_fraction<=1
            and 0<=plant.part_load_penalty<=1 and plant.discount_rate>=0
            and plant.capex>=0 and plant.annual_fixed_opex>=0):
        raise ValueError('Invalid plant assumptions')
    if (p.dt.year != (end-pd.Timedelta(nanoseconds=1)).dt.year).any():
        raise ValueError('Settlement interval crosses a UTC project-year boundary')
    first=pd.Timestamp(year=start_year,month=1,day=1,tz='UTC')
    last=pd.Timestamp(year=int(p.iloc[-1].year)+1,month=1,day=1,tz='UTC')
    if end.iloc[-1] != last or not (p.iloc[0] == first or
        partial_first_year and p.iloc[0].year == start_year):
        raise ValueError('Backtest requires complete UTC years after the permitted opening stub')
    required = ['heat_mw','wellhead_c','inj_kg_s','prod_kg_s','inj_bhp_mpa','prod_bhp_mpa','depth_m']
    expected=np.arange(1,last.year-start_year+1)
    u=annual.set_index('project_year',verify_integrity=True).reindex(expected)[required]
    if not np.isfinite(u).all().all() or (u.drop(columns='wellhead_c')<0).any().any():
        raise ValueError('Required annual operating data are missing or invalid')
    u = plant_power(u,plant)

    prices['project_year'] = p.dt.year-start_year+1
    prices = prices.join(u[['gross_mw','pump_mw']],on='project_year')
    hours = minutes/60
    prices['negative_hours'] = hours*(prices.price_per_mwh<0)
    if protect_negative:
        # Bypass surplus heat when export is uneconomic. Keep circulating and
        # retain enough generation for pump self-consumption when available.
        prices['gross_mw'] = prices.gross_mw.where(
            prices.price_per_mwh >= 0, prices.gross_mw.clip(upper=prices.pump_mw))
    prices['gross_mwh'] = prices.gross_mw*hours
    prices['pump_mwh'] = prices.pump_mw*hours
    prices['gross_revenue'] = prices.gross_mwh*prices.price_per_mwh
    prices['pump_opex'] = prices.pump_mwh*prices.price_per_mwh
    prices['negative_net_loss'] = (-(prices.gross_revenue-prices.pump_opex)).where(
        prices.price_per_mwh < 0, 0).clip(lower=0)
    prices['covered_hours'] = hours
    annual_cash = prices.groupby('project_year')[
        ['negative_hours','gross_mwh','pump_mwh','gross_revenue','pump_opex','negative_net_loss','covered_hours']].sum()
    fixed = plant.annual_fixed_opex
    if partial_first_year:
        full_hours = (pd.Timestamp(year=start_year+1, month=1, day=1, tz='UTC')-first).total_seconds()/3600
        fixed = pd.Series(fixed, index=annual_cash.index, dtype=float)
        fixed.iloc[0] *= annual_cash.covered_hours.iloc[0]/full_hours
    annual_cash['cashflow'] = annual_cash.gross_revenue-annual_cash.pump_opex-fixed
    annual_cash['discounted_cashflow'] = annual_cash.cashflow/(1+plant.discount_rate)**annual_cash.index
    return annual_cash,annual_cash.discounted_cashflow.sum()-plant.capex


def main():
    import json

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prices',type=Path,required=True)
    parser.add_argument('--annual',type=Path,required=True)
    parser.add_argument('--plant',type=Path,required=True)
    parser.add_argument('--area',required=True)
    parser.add_argument('--start-year',type=int,required=True)
    parser.add_argument('--end-year',type=int,required=True,help='Last UTC calendar year included')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    prices=pd.read_csv(args.prices)
    prices.interval_start_utc=pd.to_datetime(prices.interval_start_utc,utc=True)
    price_year=prices.interval_start_utc.dt.year
    prices=prices[prices.area.eq(args.area)&price_year.between(args.start_year,args.end_year)]
    if prices.empty or prices.interval_start_utc.dt.year.max()!=args.end_year:
        parser.error('Market data do not cover the requested final year')
    assumptions=json.loads(args.plant.read_text())
    if set(prices.currency)!={assumptions.pop('currency')}:
        parser.error('Market prices and plant assumptions must use the same currency')
    cash,npv=settle(prices,pd.read_csv(args.annual),Plant(**assumptions),args.start_year)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    cash.to_csv(args.output)
    print(json.dumps(dict(area=args.area,currency=prices.currency.iloc[0],start=args.start_year,
                          end=args.end_year,intervals=len(prices),npv=float(npv))))


if __name__=='__main__':
    main()
