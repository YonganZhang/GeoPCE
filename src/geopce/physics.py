"""Upstream conservation and wellbore functions without editing the capsule."""
# SPDX-License-Identifier: GPL-3.0-only
# Reservoir stencil adapted from Xue et al., PCNO v1.0 (GPL-3.0).
# Exact source: https://git.codeocean.com/capsule-8000337.git
import math
from iapws import IAPWS97
import torch
from torch.nn import functional as F
from .wellbore import training_wells
from .models import ModelConfig, physical_loss, PDE_F, extract_wellData, process_wellResult


def well_error(predicted, actual, reference, floor=1e-8):
    if len(predicted) != len(actual):
        raise ValueError('Well case count mismatch')
    errors = []
    for prediction, target in zip(predicted, actual):
        target = target.to(prediction)
        if prediction.shape != target.shape:
            raise ValueError(f'Well target shape mismatch: {prediction.shape} and {target.shape}')
        if target.numel():
            errors.append(((prediction-target).abs()/(target.abs().clamp_min(floor) if floor>1e-8 else target.abs()+1e-8)).reshape(-1))
    return torch.cat(errors).mean() if errors else reference.new_zeros(())


def bounded_pde_inputs(fields):
    # Keep the inactive pieces of the upstream viscosity law inside their
    # mathematical domain even when untrained networks overshoot.
    return fields[..., 0].clamp(0.1, 100), fields[..., 1].clamp(0, 350)


def evaluate_physics(fields, phys, wells, table=None, heat_audit=None):
    p, t = bounded_pde_inputs(fields)
    mass, energy, temperature, heat, pressure, *_ = phys.phy_loss(p, t, table)
    if heat_audit is not None:
        heat_audit(heat,wells[1])
    floor=getattr(phys,'heat_floor',1e-8) if table is not None else 1e-8
    tasks = torch.stack([well_error(p,a,mass,limit) for p,a,limit in
                         zip((temperature,heat,pressure),wells,(1e-8,floor,1e-8))])
    return mass, energy, tasks


def physical_terms(fields, truth, batch, stats, use_cross_labels, table=None, heat_audit=None):
    p,t,qi,ti,pwf,k,phi,depth,cp,tc,dz = ModelConfig.decode_inputs(batch['spatial'], batch['global_original'], stats)
    phys = CorrectedPhysics(T_i=t,p_i=p,Cp_r=cp,lam_r=tc,dz=dz,q_inj=qi,T_inj=ti,pwf=pwf,k=k,phi=phi,depth=depth)
    phys.aggregate_perforations = stats.get('darts_well_units',False)
    phys.heat_floor = stats.get('training_heat_floor',1e-8)
    phys.use_well_boundary = stats.get('m25_well_boundary',False)
    if not use_cross_labels:
        return evaluate_physics(fields, phys, batch['wells'], table, heat_audit)
    p_fields = torch.stack((fields[...,0],truth[...,1]), -1)
    t_fields = torch.stack((truth[...,0],fields[...,1]), -1)
    mass, _, p_tasks = evaluate_physics(p_fields, phys, batch['wells'], table)
    _, energy, t_tasks = evaluate_physics(t_fields, phys, batch['wells'], table)
    return mass, energy, (p_tasks+t_tasks)/2


def water_viscosity(temperature):
    """Capsule correlations in mPa·s, converted once to Pa·s."""
    cold = temperature.clamp(0, 40)
    middle = temperature.clamp(40, 100)
    hot = temperature.clamp(100, 350)
    c = 1.787 * torch.exp(cold*(-.033+.0001962*cold))
    m = (1+.015512*(middle-20)).pow(-1.572)
    h = .02414 * 10**(247.8/(hot+133.15))
    return .001 * torch.where(temperature < 40, c, torch.where(temperature < 100, m, h))


def mass_balance(accumulation, face_inflow, injection, production):
    """Positive production is an outward sink."""
    return accumulation - face_inflow - injection + production


def conservative_production(rho, pore_volume, injection, weights, dt):
    """Close annual mass balance over a sealed reservoir, in kg/s."""
    axes = (1, 2, 3)
    storage = (rho.double()*pore_volume).sum(dim=axes, keepdim=True)
    total = injection.double().sum(dim=axes, keepdim=True)-storage.diff(dim=-1)/dt
    shares = weights / weights.sum(dim=axes, keepdim=True).clamp_min(1e-30)
    return (total*shares).to(injection.dtype)


class CorrectedPhysics(physical_loss):
    """Keep the upstream discretization and exact evaluator on read-only inputs."""
    def phy_loss(self, p_pred, T_pred, table=None):
        device = p_pred.device
        S_c = (slice(None), slice(1, -1), slice(1, -1), slice(1, -1), slice(1, None))

        def pad_3D(x, mode='replicate'):
            x = x.permute(0, 4, 3, 2, 1)
            x = F.pad(x, (1, 1, 1, 1, 1, 1), mode=mode)
            x = x.permute(0, 4, 3, 2, 1)
            return x

        p_pred = pad_3D(p_pred)
        T_pred = pad_3D(T_pred)
        k_pad = pad_3D(self.k)
        pwf_pad = pad_3D(self.pwf)
        q_inj_pad = pad_3D(self.q_inj.to(device))
        T_inj_pad = pad_3D(self.T_inj.to(device))

        p_Pa = p_pred * 1e6
        p_kPa = p_Pa / 1000.0
        rho = torch.clamp(PDE_F.den(p_kPa, T_pred), 500.0, 2000.0)
        mu = torch.clamp(water_viscosity(T_pred), 1e-4, 1e1)
        h = PDE_F.ent(T_pred)
        h = torch.nan_to_num(h, nan=0.0, posinf=1e7, neginf=-1e7).clamp(-1e6, 1e6)
        k = (k_pad * self.k_unit_conversion).to(device=device)

        T_c, p_c, rho_c, mu_c, h_c, k_c = T_pred[S_c], p_Pa[S_c], rho[S_c], mu[S_c], h[S_c], k[S_c]
        p_t, rho_t, mu_t, h_t, k_t = p_Pa[..., 1:], rho[..., 1:], mu[..., 1:], h[..., 1:], k[..., 1:]
        dz_b = self.dz.to(device=k_c.device, dtype=k_c.dtype).view(-1, 1, 1, 1, 1)

        pwf_local = (pwf_pad.to(device))[S_c] * (-1.0) * 1e3
        pwf_mask = (pwf_local != 0).to(p_c.dtype)

        q_inj = q_inj_pad[S_c] * 1001.7 / 24 / 3600
        H_inj = PDE_F.ent(T_inj_pad)[S_c]
        energy_inj = q_inj * H_inj

        aggregate = getattr(self,'aggregate_perforations',False)
        I = (2.0 * math.pi) * k_c * dz_b / self.log_re_rw

        inj_mask = (q_inj != 0).to(p_c.dtype)
        P_inj = q_inj / (I * (1.0 / mu_c)) / rho_c + p_c

        p_block = p_c * pwf_mask
        if aggregate:
            layer = torch.arange(k_c.size(3),device=device).view(1,1,1,-1,1)
            first = torch.where(pwf_mask.bool(),layer,k_c.size(3)).amin(3,keepdim=True)
            pwf_at_cell = pwf_local + (layer-first).clamp_min(0)*dz_b*9.81*rho_c*pwf_mask
        else:
            pwf_at_cell = pwf_local
        if getattr(self, 'project_production', False):
            weights = I*rho_c/mu_c*pwf_mask
            q_out = conservative_production(rho[:, 1:-1, 1:-1, 1:-1], self.fluid_v, q_inj, weights, self.dt)
        else:
            q_out = -(I * (1.0 / mu_c) * (pwf_at_cell - p_block) * rho_c)

        energy_out = q_out * h_c
        reference_enthalpy = PDE_F.ent(self.T_inj.to(device).amax((1,2,3),keepdim=True))[...,1:] if aggregate else H_inj
        heat_pro = q_out * (h_c - reference_enthalpy)

        fluid_v = self.fluid_v.to(device=device, dtype=k_c.dtype)[..., 1:]
        rock_v  = self.rock_v.to(device=device, dtype=k_c.dtype)[..., 1:]

        ### PDE Variance
        rho_next, rho_last = rho[:, 1:-1, 1:-1, 1:-1, 1:], rho[:, 1:-1, 1:-1, 1:-1, :-1]
        T_next, T_last = T_pred[:, 1:-1, 1:-1, 1:-1, 1:], T_pred[:, 1:-1, 1:-1, 1:-1, :-1]
        p_next, p_last = p_Pa[:, 1:-1, 1:-1, 1:-1, 1:], p_Pa[:, 1:-1, 1:-1, 1:-1, :-1]
        h_next, h_last = h[:, 1:-1, 1:-1, 1:-1, 1:], h[:, 1:-1, 1:-1, 1:-1, :-1]

        p_r, p_l = p_Pa[:, 2:,   1:-1, 1:-1, 1:], p_Pa[:, 0:-2, 1:-1, 1:-1, 1:]
        p_u, p_d = p_Pa[:, 1:-1, 0:-2, 1:-1, 1:], p_Pa[:, 1:-1, 2:,   1:-1, 1:]
        p_b, p_f = p_Pa[:, 1:-1, 1:-1, 0:-2, 1:], p_Pa[:, 1:-1, 1:-1, 2:,   1:]

        T_r, T_l = T_pred[:, 2:,   1:-1, 1:-1, 1:], T_pred[:, 0:-2, 1:-1, 1:-1, 1:]
        T_u, T_d = T_pred[:, 1:-1, 0:-2, 1:-1, 1:], T_pred[:, 1:-1, 2:,   1:-1, 1:]
        T_b, T_f = T_pred[:, 1:-1, 1:-1, 0:-2, 1:], T_pred[:, 1:-1, 1:-1, 2:,   1:]

        Ax, Ay, Az = self.dy * dz_b, self.dx * dz_b, self.dx * self.dy

        rho_r, rho_l = PDE_F.upstream_x(rho_t, p_t)
        rho_u, rho_d = PDE_F.upstream_y(rho_t, p_t)
        rho_f, rho_b = PDE_F.upstream_z(rho_t, p_t)

        mu_r, mu_l = PDE_F.upstream_x(mu_t, p_t)
        mu_u, mu_d = PDE_F.upstream_y(mu_t, p_t)
        mu_f, mu_b = PDE_F.upstream_z(mu_t, p_t)

        h_r, h_l = PDE_F.upstream_x(h_t, p_t)
        h_u, h_d = PDE_F.upstream_y(h_t, p_t)
        h_f, h_b = PDE_F.upstream_z(h_t, p_t)

        k_l, k_r = PDE_F.harmonic_mean_x(k_t)
        k_d, k_u = PDE_F.harmonic_mean_y(k_t)
        k_b, k_f = PDE_F.harmonic_mean_z(k_t)
        if aggregate:
            # Remove the hydrostatic head only on internal faces.
            lower = torch.ones_like(p_f[...,0:1])
            lower[:,:,:,-1] = 0
            upper = torch.ones_like(p_b[...,0:1])
            upper[:,:,:,0] = 0
            p_f = p_f-lower*9.81*dz_b*(rho_f+rho_c)*.5
            p_b = p_b+upper*9.81*dz_b*(rho_b+rho_c)*.5
            k_b,k_f = .1*k_b,.1*k_f

        # Mass Balance
        tx_r = (rho_r / mu_r) * k_r * (Ax / self.dx)
        tx_l = (rho_l / mu_l) * k_l * (Ax / self.dx)
        ty_u = (rho_u / mu_u) * k_u * (Ay / self.dy)
        ty_d = (rho_d / mu_d) * k_d * (Ay / self.dy)
        tz_b = (rho_b / mu_b) * k_b * (Az / self.dz)
        tz_f = (rho_f / mu_f) * k_f * (Az / self.dz)

        mass_flux = (tx_r * (p_r - p_c) + tx_l * (p_l - p_c) + ty_u * (p_u - p_c) + ty_d * (p_d - p_c) +
                     tz_f * (p_f - p_c) + tz_b * (p_b - p_c))
        mass_acc = (rho_next - rho_last) * fluid_v / self.dt
        mass_residual = mass_balance(mass_acc, mass_flux, q_inj, q_out)
        mse_mass = torch.mean(torch.abs(mass_residual)) * 5e-1

        # Energy Balance
        energy_acc = ((fluid_v * rho_next * (h_next - p_next / rho_next) + rock_v * (self.Cp_r * T_next)) -
                      (fluid_v * rho_last * (h_last - p_last / rho_last) + rock_v * (self.Cp_r * T_last))) / self.dt

        lam_r = (rho_r / mu_r) * h_r * k_r * (Ax / self.dx)
        lam_l = (rho_l / mu_l) * h_l * k_l * (Ax / self.dx)
        lam_u = (rho_u / mu_u) * h_u * k_u * (Ay / self.dy)
        lam_d = (rho_d / mu_d) * h_d * k_d * (Ay / self.dy)
        lam_b = (rho_b / mu_b) * h_b * k_b * (Az / self.dz)
        lam_f = (rho_f / mu_f) * h_f * k_f * (Az / self.dz)

        energy_conv = (lam_r * (p_r - p_c) + lam_l * (p_l - p_c) + lam_u * (p_u - p_c) + lam_d * (p_d - p_c) +
                       lam_f * (p_f - p_c) + lam_b * (p_b - p_c))

        energy_cond = self.lam_eff * ((T_r - T_c + T_l - T_c) * (Ax / self.dx) + (T_u - T_c + T_d - T_c) * (Ay / self.dy)
                                      + (T_f - T_c + T_b - T_c) * (Az / self.dz))

        energy_residual = energy_acc - energy_conv - energy_cond - (energy_inj - energy_out)
        mse_energy = torch.mean(torch.abs(energy_residual)) * 1e-8

        ### Wellbore

        T_out_map = T_c
        q_out_map = q_out
        use_well_boundary = getattr(self,"use_well_boundary",False)
        P_out_map = pwf_local if use_well_boundary else p_c
        heat_map = heat_pro
        Pinj_map = P_inj

        BHT_list = extract_wellData(T_out_map, pwf_mask)
        BHQ_list = extract_wellData(q_out_map, pwf_mask)
        BHP_list = extract_wellData(P_out_map / 1e6, pwf_mask)
        BHH_list = extract_wellData(heat_map, pwf_mask)
        if aggregate:
            perforations = pwf_mask.any(-1,keepdim=True).sum(3,keepdim=True)
            BHQ_list = extract_wellData(q_out_map*perforations,pwf_mask)
            BHH_list = extract_wellData(heat_map*perforations,pwf_mask)

        TC_list = self.lam_r
        Cp_list = self.Cp_r

        if table is None:
            dz_list = self.d.detach().cpu().tolist()
            grad_T_list = (self.T_i.flatten(1).max(1).values/self.d).detach().cpu().tolist()
            well_flow = [torch.where(q>0,q,1.) for q in BHQ_list] if use_well_boundary else BHQ_list
            Temp_wh, Q_loss, _, Enth_wh = process_wellResult(
                dz_list=dz_list,
                grad_T_list=grad_T_list,
                BHT_list=BHT_list,
                BHP_list=BHP_list,
                BHQ_list=well_flow,
                TC_list=TC_list,
                Cp_list=Cp_list
            )
        else:
            Temp_wh, Q_loss = training_wells(BHT_list, BHP_list, BHQ_list,
                                             self.d, self.T_i, table)
            Enth_wh = None

        Heat_wh = [a - b for a, b in zip(BHH_list, Q_loss)]
        if aggregate and table is None:
            inlet = self.T_inj.amax((1,2,3,4)).detach().cpu().tolist()
            Heat_wh = [flow*(enth-IAPWS97(P=10.,T=temp+273.15).h)*1000
                       for flow,enth,temp in zip(BHQ_list,Enth_wh,inlet)]
        if use_well_boundary:
            Heat_wh = [torch.where(q>0,heat,0.) for q,heat in zip(BHQ_list,Heat_wh)]
            Temp_wh = [torch.where(q>0,temp,0.) for q,temp in zip(BHQ_list,Temp_wh)]
        P_inj = extract_wellData(Pinj_map, inj_mask)

        return mse_mass, mse_energy, Temp_wh, Heat_wh, P_inj, Enth_wh, q_out
