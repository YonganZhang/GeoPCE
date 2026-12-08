import numpy as np
import torch, json, os
import pandas as pd

def ensure_column(arr):
    return np.array(arr).reshape(-1)

pred = torch.load("/data/Prob_Pred.pt")
raw = torch.load("/data/Prob_Data.pt")

with open('/data/stats.json', "r") as f:
    stats = json.load(f)

Temp_a = pred['Temp']
pres_a = pred['Pres']
Twh_a = pred['Twh']
Hwh_a = pred['Hwh']
Ewh_a = pred['Ewh']
Pinj_a = pred['Pinj']
qout_a = pred['Qout']
s_a = raw['spatial_params']
g_a = raw['global_params']

## Technical Results (Power Estimation and other key metrics)
def technical_results(qout, sp, gp, Twh_list, Hwh_list, Ewh_list, Pinj_list):
    B = qout.shape[0]

    Tpro_year, Tpro_avg = [], []
    Hpro_year, Hpro_avg = [], []
    Qpro_year, Pinj_year = [], []
    Enwh_avg = []
    well_num = []
    inj_depth_case_list, pro_depth_case_list = [], []
    well_map = sp[..., 2]

    for i in range(B):
        wm = well_map[i, ..., 0]
        inj_mask_xyz = (wm == 1)
        prod_mask_xyz = (wm == -1)
        inj_mask_xy = inj_mask_xyz.any(dim=2)
        prod_mask_xy = prod_mask_xyz.any(dim=2)

        num_inj = inj_mask_xy.sum().item()
        num_prod = prod_mask_xy.sum().item()
        well_num.append([num_inj, num_prod])

        depth = gp[i, 0] * stats['global_std'][0] + stats['global_mean'][0]
        dz = gp[i, 3] * stats['global_std'][3] + stats['global_mean'][3]
        dz_layer = dz / 5.0

        inj_mask_xyz_f = inj_mask_xyz.float()
        inj_z_count = inj_mask_xyz_f.sum(dim=2)
        inj_z_count = inj_z_count.clamp_min(1.0)

        prod_mask_xyz_f = prod_mask_xyz.float()
        prod_z_count = prod_mask_xyz_f.sum(dim=2)
        prod_z_count = prod_z_count.clamp_min(1.0)

        n_z_wells = prod_z_count[prod_mask_xy]
        well_depths = depth - dz_layer * (5.0 - n_z_wells)

        inj_depth_case_list.append(float(depth))
        pro_depth_case_list.append(float(well_depths.mean().item() if torch.is_tensor(well_depths) else well_depths.mean()))

        Twh_i = Twh_list[i]
        Hwh_i = Hwh_list[i] / 1e6
        Ewh_i = Ewh_list[i]
        Pinj_i = Pinj_list[i]

        def to_np(x):
            if isinstance(x, torch.Tensor):
                return x.detach().cpu().numpy()
            return np.asarray(x)

        Twh_i = to_np(Twh_i)
        Hwh_i = to_np(Hwh_i)
        Ewh_i = to_np(Ewh_i)
        Pinj_i = to_np(Pinj_i)

        T_vals, H_vals, E_vals, Q_vals, Pinj_vals = [], [], [], [], []

        for j in range(20):
            q_j = qout[i, ..., j]
            q_prod_xyz = q_j * prod_mask_xyz_f
            Q_xy_sum = q_prod_xyz.sum(dim=2)
            Q_xy_mean = Q_xy_sum / prod_z_count
            Qpro_wells = Q_xy_mean[prod_mask_xy]

            Q_vals.append(Qpro_wells.sum().item())
            T_vals.append(float(Twh_i[:, j].mean()))
            H_vals.append(float(Hwh_i[:, j].sum()))
            E_vals.append(float(Ewh_i[:, j].mean()))
            Pinj_vals.append(float(Pinj_i[:, j].mean()))

        Tpro_year.append(T_vals)
        Hpro_year.append(H_vals)
        Qpro_year.append(Q_vals)
        Pinj_year.append(Pinj_vals)
        Tpro_avg.append(float(np.mean(T_vals)))
        Hpro_avg.append(float(np.mean(H_vals)))
        Enwh_avg.append(float(np.mean(E_vals)))


    temp_year = np.array(Tpro_year)
    temp_avg = np.array(Tpro_avg).reshape(-1, 1)
    heat_year = np.array(Hpro_year)
    heat_avg = np.array(Hpro_avg).reshape(-1, 1)
    rate_year = np.array(Qpro_year)
    Enwh_avg = np.array(Enwh_avg)
    Pinj_year = np.array(Pinj_year)
    well_num = np.array(well_num, dtype=int)

    inj_depth_case = np.array(inj_depth_case_list).reshape(-1, 1)
    pro_depth_case = np.array(pro_depth_case_list).reshape(-1, 1)
    well_dep = np.concatenate([inj_depth_case, pro_depth_case], axis=1)

    return temp_year, temp_avg, heat_year, heat_avg, rate_year, Enwh_avg, Pinj_year, well_num, well_dep

def utilization_eff(Enthalpy):
        return 7.8795 * np.log(Enthalpy) - 45.651

## Economic Modules (LCOE + LCOH)
def cap_cost(depth, well_number, enthalpy, avg_heat, stimulation=None):
    def to_float(x):
        if torch.is_tensor(x):
            if x.numel() == 1:
                return x.item()
            return float(x.reshape(-1)[0])
        if isinstance(x, np.ndarray):
            if x.size == 1:
                return float(x.item())
            return float(x.reshape(-1)[0])
        return float(x)

    md_inj = to_float(depth[0])
    md_pro = to_float(depth[1])
    wn_inj = to_float(well_number[0])
    wn_pro = to_float(well_number[1])
    enthalpy = to_float(enthalpy)
    avg_heat = to_float(avg_heat)

    ue = utilization_eff(enthalpy)
    if ue > 0:
        avg_power = avg_heat * ue * 1e-2
    else:
        avg_power = 0
    avg_heat_kw = avg_heat * 1000
    avg_power_kw = avg_power * 1000

    c_well_inj = round((1.72e-7 * md_inj ** 2 + 2.3e-3 * md_inj - 0.62) * wn_inj, 2)
    c_well_pro = round((1.72e-7 * md_pro ** 2 + 2.3e-3 * md_pro - 0.62) * wn_pro, 2)
    c_well = c_well_inj + c_well_pro

    c_hp = round(avg_heat_kw * 150 * 1e-6, 2)
    c_pp = round(avg_power_kw * (2000 * np.exp(-0.0045 * (avg_power - 5))) * 1e-6, 2)

    c_stimulation = round(0.3 * c_well if stimulation else 0.0, 2)
    c_fluid_distribution = round(avg_heat_kw * 50 * 1e-6, 2)
    c_exploration = round(1.12 * (1 + 0.6 * c_well), 2)

    c_pp_t = round(c_well + c_pp + c_stimulation + c_fluid_distribution + c_exploration, 2)
    c_hp_t = round(c_well + c_hp + c_stimulation + c_fluid_distribution + c_exploration, 2)

    return c_pp_t, c_hp_t, c_well, c_pp, c_hp, c_stimulation, c_fluid_distribution, c_exploration

def ope_cost(y_temp, y_heat, y_fluid_rate, capital_plant, capital_pump, capital_well):
    y_power = y_heat * utilization_eff(y_temp)

    if y_heat < 12.5:
        labor_hp = 236
    else:
        labor_hp = 589 * np.log(y_heat / 5) - 304

    if y_power < 2.5:
        labor_pp = 236
    else:
        labor_pp = 589 * np.log(y_power) - 304

    o_pp = round(0.75 * labor_pp * 1e-3 + 0.015 * capital_plant, 2)
    o_hp = round(0.75 * labor_hp * 1e-3 + 0.015 * capital_pump, 2)
    o_well_pp = round(0.25 * labor_pp * 1e-3 + 0.010 * capital_well, 2)
    o_well_hp = round(0.25 * labor_hp * 1e-3 + 0.010 * capital_pump, 2)

    o_water_mu = round(y_fluid_rate * 24 * 3600 * 365 * 1e-3 * 0.66 * 1e-6, 2)

    o_year_pp = round(o_pp + o_well_pp, 2)
    o_year_hp = round(o_hp + o_well_hp, 2)

    return o_year_pp, o_year_hp, o_pp, o_hp, o_water_mu

def level_cost(temp_year, temp_avg, heat_year, heat_avg, enth_avg, rate_year, well_num, well_dep, T_threshold, CF):
    heat_total, power_total, LCOH, LCOE, power_year = [], [], [], [], []
    for i in range(temp_avg.shape[0]):
        cc_pp_t, cc_hp_t, cc_well, cc_pp, cc_hp, cc_sti, cc_flu, cc_exp = cap_cost(well_dep[i], well_num[i], enth_avg[i], heat_avg[i])

        om_all_pp = 0.0
        om_all_hp = 0.0
        for j in range(20):
            om_year_pp, om_year_hp, om_pp, om_hp, om_wat = ope_cost(temp_year[i, j], heat_year[i, j], rate_year[i, j], cc_pp, cc_hp, cc_well)

            om_ann_pp = om_year_pp / (1 + 0.1) ** j
            om_all_pp += om_ann_pp

            om_ann_hp = om_year_hp / (1 + 0.1) ** j
            om_all_hp += om_ann_hp

        om_pp = om_all_pp + om_wat * 20
        om_hp = om_all_hp + om_wat * 20
        c_pp_all = cc_pp_t + om_pp
        c_hp_all = cc_hp_t + om_hp

        heat_all, power_all = 0, 0
        heat_case = heat_year[i]
        temp_case = temp_year[i]
        heat_y0 = heat_case[0] * CF * 365 * 24 / 2

        ue = utilization_eff(enth_avg[i]) * 2.5e-2
        ue = ue if ue > 0 else 0.0
        power_case = []
        for y in range(20):
            p_case = heat_case[y] * ue
            power_case.append(p_case)

        power_case = np.array(power_case).reshape(-1, 1)
        power_year.append(power_case.flatten())
        power_y0 = power_case[0] * CF * 365 * 24 / 2

        for z in range(19):
            heat_prod_year = (heat_case[z] + heat_case[z + 1]) * CF * 365 * 24 / 2
            heat_prod_year = heat_prod_year / (1 + 0.1) ** z
            heat_all += heat_prod_year

            power_prod_year = (power_case[z] + power_case[z + 1]) * 365 * 24 / 2
            power_prod_year = power_prod_year / (1 + 0.1) ** z
            power_all += power_prod_year

        heat_all = heat_y0 + heat_all
        heat_total.append(heat_all)

        power_all = power_y0 + power_all
        power_total.append(power_all)

        lcoh = c_hp_all * 1e6 / heat_all
        LCOH.append(lcoh)

        if temp_year[i, -1] < T_threshold:
            LCOE.append(0)
        else:
            lcoe = c_pp_all * 1e6 / (power_all * 1e3)
            LCOE.append(float(np.asarray(lcoe).item()))

    LCOH = np.array(LCOH).reshape(-1, 1)
    LCOE = np.array(LCOE).reshape(-1, 1)
    heat_all = np.array(heat_total).reshape(-1, 1)
    power_all = np.array(power_total).reshape(-1, 1)
    power_year = np.array(power_year)

    return LCOH, LCOE, heat_all, power_all, power_year

## Optimization Score Function
def score_tech_econ(eco_para, tech_para, Pinj, P):
    eco_para = np.asarray(eco_para).reshape(-1)  # (B,)
    tech_para = np.asarray(tech_para).reshape(-1)  # (B,)
    Pinj_year = np.asarray(Pinj) / 1e6
    Pinj_max = Pinj_year.max(axis=1)

    eco_score = np.zeros_like(eco_para, dtype=float)
    tech_score = np.zeros_like(tech_para, dtype=float)

    eco_valid_mask = (eco_para > 0) & np.isfinite(eco_para)
    if eco_valid_mask.any():
        eco_valid = eco_para[eco_valid_mask]
        eco_min = eco_valid.min()
        eco_max = eco_valid.max()
        eco_range = eco_max - eco_min
        eco_score[eco_valid_mask] = 5.0 * (eco_max - eco_valid) / eco_range

    tech_valid_mask = (tech_para > 0) & np.isfinite(tech_para)
    if tech_valid_mask.any():
        tech_valid = tech_para[tech_valid_mask]
        tech_min = tech_valid.min()
        tech_max = tech_valid.max()
        tech_range = tech_max - tech_min
        tech_score[tech_valid_mask] = 5.0 * (tech_valid - tech_min) / tech_range

    ## Constraint (optional)
    # P_ini = float(P[0, ..., 4, 0].mean())
    # bad_pressure_mask = Pinj_max > 1.8 * P_ini
    # eco_score[bad_pressure_mask] = 0.0
    # tech_score[bad_pressure_mask] = 0.0

    eco_score = np.round(eco_score, 3)
    tech_score = np.round(tech_score, 3)

    return eco_score, tech_score


T_threshold = 75
CF = 0.85

T_y, T_a, H_y, H_a, q_y, E_a, P_y, N_w, D_w = technical_results(qout_a, s_a, g_a, Twh_a, Hwh_a, Ewh_a, Pinj_a)
LCOH_a, LCOE_a, heat_a, power_a, power_y_a = level_cost(T_y, T_a, H_y, H_a, E_a, q_y, N_w, D_w, T_threshold, CF)

power_avg_y_a = np.mean(power_y_a, axis=1, keepdims=True)

last_year_temp_a = T_y[:, -1].reshape(-1, 1)
temp_drop_a = (T_a[0, ..., 0].mean() - last_year_temp_a) / T_a[0, ..., 0].mean()

lcoh_score_a, heat_score_a = score_tech_econ(LCOH_a, heat_a, P_y, pres_a)
t_h_score_a = lcoh_score_a + heat_score_a

lcoe_score_a, power_score_a = score_tech_econ(LCOE_a, power_a, P_y, pres_a)
t_e_score_a = lcoe_score_a + power_score_a


df = pd.DataFrame({
    'LCOH': ensure_column(LCOH_a),
    'LCOH_score': ensure_column(lcoh_score_a),
    'Ava_Heat/MW': ensure_column(H_a),
    'Sum_Heat/GWh': ensure_column(heat_a) / 1000,
    'Heat_score': ensure_column(heat_score_a),
    'Total_Heat_score': ensure_column(t_h_score_a),
    'LCOE': ensure_column(LCOE_a),
    'LCOE_score': ensure_column(lcoe_score_a),
    'Ava_Power/MW': ensure_column(power_avg_y_a),
    'Sum_Power/GWh': ensure_column(power_a) / 1000,
    'Power_score': ensure_column(power_score_a),
    'Total_Power_score': ensure_column(t_e_score_a),
    'Temp_drop': ensure_column(temp_drop_a),
    'Pinj/MPa': ensure_column(P_y.mean(axis=1, keepdims=True) / 1e6),
    'Tpro/degC': ensure_column(T_a)
})

df = df.round(4)

out_dir = "/results"
os.makedirs(out_dir, exist_ok=True)
df.to_csv(f"{out_dir}/Tech_Eco_Result_{T_threshold}_{CF}.csv", index=True)

print('*'*150)
print('--- Calculation of Technical and Economic Performance Completed ---')