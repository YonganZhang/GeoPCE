import numpy as np
import pandas as pd
import pytest

from geopce.market_backtest import Plant, settle


def test_fixed_control_settlement_and_signed_prices():
    day = pd.Timestamp('2021-10-01T00:00Z')
    starts = pd.date_range('2021-01-01T00:00Z',day,freq='30min',inclusive='left',tz='UTC').union(
        pd.date_range(day,'2022-01-01T00:00Z',freq='5min',inclusive='left',tz='UTC'))
    prices = pd.DataFrame(dict(interval_start_utc=starts,area='X',currency='EUR',
                               interval_minutes=np.where(starts<day,30,5),price_per_mwh=-10.))
    plant=Plant(10.,20.,.55,.2,.8,1000.,1.,5.,2.,.1)
    annual=pd.DataFrame(dict(project_year=[1],heat_mw=[5.],wellhead_c=[140.],inj_kg_s=[20.],
                             prod_kg_s=[15.],inj_bhp_mpa=[24.],prod_bhp_mpa=[19.],depth_m=[2000.]))
    report,npv=settle(prices,annual,plant,2021)
    row=report.iloc[0]
    assert row.negative_hours==pytest.approx(8760)
    assert row.gross_revenue==pytest.approx(-10*row.gross_mwh)
    assert row.pump_opex==pytest.approx(-10*row.pump_mwh)
    assert row.pump_opex<0
    assert npv==pytest.approx((row.gross_revenue-row.pump_opex-2.)/1.1-5.)
    with pytest.raises(ValueError,match='gaps or overlaps'):
        settle(prices.drop(index=1),annual,plant,2021)


def test_opening_stub_retains_negative_price_and_prorates_fixed_opex():
    starts = pd.date_range('2023-12-31T22:00Z', periods=2, freq='h')
    prices = pd.DataFrame(dict(interval_start_utc=starts, area='X', currency='EUR',
                               interval_minutes=60, price_per_mwh=[-10., 20.]))
    plant = Plant(10., 20., .55, .2, .8, 1000., 1., 5., 8760., .1)
    annual = pd.DataFrame(dict(project_year=[1], heat_mw=[5.], wellhead_c=[140.], inj_kg_s=[20.],
                               prod_kg_s=[15.], inj_bhp_mpa=[24.], prod_bhp_mpa=[19.], depth_m=[2000.]))
    with pytest.raises(ValueError, match='complete UTC years'):
        settle(prices, annual, plant, 2023)
    report, _ = settle(prices, annual, plant, 2023, partial_first_year=True)
    row = report.iloc[0]
    assert row.negative_hours == 1
    assert row.covered_hours == 2
    assert row.negative_net_loss == pytest.approx((row.gross_mwh-row.pump_mwh)*5.)
    assert row.cashflow == pytest.approx(row.gross_revenue-row.pump_opex-2.)


def test_negative_price_bypass_keeps_pumps_running_and_stops_net_export():
    starts = pd.date_range('2024-12-31T22:00Z', periods=2, freq='h')
    prices = pd.DataFrame(dict(interval_start_utc=starts, area='X', currency='EUR',
                               interval_minutes=60, price_per_mwh=[-30., 40.]))
    plant = Plant(10., 20., .55, .2, .8, 1000., 1., 5., 8760., .1)
    annual = pd.DataFrame(dict(project_year=[1], heat_mw=[5.], wellhead_c=[140.], inj_kg_s=[20.],
                               prod_kg_s=[15.], inj_bhp_mpa=[24.], prod_bhp_mpa=[19.], depth_m=[2000.]))
    gross, _ = settle(prices,annual,plant,2024,partial_first_year=True)
    protected, _ = settle(prices,annual,plant,2024,partial_first_year=True,protect_negative=True)
    assert gross.negative_net_loss.iloc[0] > 0
    assert protected.negative_net_loss.iloc[0] == pytest.approx(0.)
    assert protected.pump_mwh.iloc[0] == gross.pump_mwh.iloc[0]
    assert protected.gross_mwh.iloc[0] < gross.gross_mwh.iloc[0]
