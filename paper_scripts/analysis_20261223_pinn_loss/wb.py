"""Python port of HydroPINN daily water balance (models/daily_five_methods.h, simulateWaterBalance)
plus the physics residuals P1 / P2 of PINN_LOSS_ARM_PLAN_20261223.md.  Units: mm/day.
Parameter order: imperv, C, g, e0, e1, phi, kf, kp, ks."""
import math, numpy as np, torch

CS = 2 * math.pi / 365.25


def load_params(path):
    d = {}
    for line in open(path):
        if '=' in line:
            k, v = line.strip().split('=')
            d[k] = float(v)
    return [d[k] for k in ('imperv', 'C', 'g', 'e0', 'e1', 'phi', 'kf', 'kp', 'ks')]


def simulate(p, rain, doy, return_states=False):
    """Exact port. Returns q (mm/day); optionally the post-day states S, F, G and the
    ET actually taken and the intermediate post-rain store S1 (for tests)."""
    i, C, g, e0, e1, phi, kf, kp, ks = p
    S, F, G = .5 * C, 0., 0.
    n = len(rain)
    q = np.zeros(n); St = np.zeros(n); Ft = np.zeros(n); Gt = np.zeros(n); ET = np.zeros(n)
    for t in range(n):
        P = rain[t]; qi = i * P; Pp = P - qi
        R = Pp * (S / C) ** g
        S += Pp - R
        if S > C:
            R += S - C; S = C
        et = max(e0 + e1 * math.cos(CS * (doy[t] - phi)), 0.)
        et = min(et * S / C, S); S -= et
        L = kp * S; S -= L
        F += R; fq = kf * F; F -= fq
        G += L; gq = ks * G; G -= gq
        q[t] = qi + fq + gq
        St[t], Ft[t], Gt[t], ET[t] = S, F, G, et
    if return_states:
        return q, St, Ft, Gt, ET
    return q


# ---------------- torch one-step maps (differentiable) ----------------
def step_map(p, S0, F0, G0, P, doy):
    """Exact one-day map (S_{t-1},F_{t-1},G_{t-1},P_t) -> (S_t,F_t,G_t,Q_t,ET_t).  All tensors (B,)."""
    i, C, g, e0, e1, phi, kf, kp, ks = p
    qi = i * P; Pp = P - qi
    R = Pp * (S0 / C).clamp(min=0) ** g
    S = S0 + Pp - R
    over = (S - C).clamp(min=0)
    R = R + over; S = S - over
    etc = (e0 + e1 * torch.cos(CS * (doy - phi))).clamp(min=0)
    et = torch.minimum(etc * S / C, S)
    S = S - et
    L = kp * S; S = S - L
    F = F0 + R; fq = kf * F; F = F - fq
    G = G0 + L; gq = ks * G; G = G - gq
    return S, F, G, qi + fq + gq, et


def residual_P2(p, S0, F0, G0, S1, F1, G1, q1, P, doy):
    """Store-law residuals: network states/discharge at day t versus the exact process step from
    the network states at day t-1."""
    S, F, G, q, _ = step_map(p, S0, F0, G0, P, doy)
    return torch.stack([S1 - S, F1 - F, G1 - G, q1 - q], dim=-1)


def residual_P1(p, S0, F0, G0, S1, F1, G1, q1, P, doy, et_mode):
    """Total water balance: change in total storage minus (P - ET - Q).
    et_mode: 'prev' ET from S_{t-1}; 'curr' ET from S_t; 'mean' average."""
    i, C, g, e0, e1, phi, kf, kp, ks = p
    etc = (e0 + e1 * torch.cos(CS * (doy - phi))).clamp(min=0)
    def et_of(S):
        return torch.minimum(etc * S / C, S)
    if et_mode == 'prev': et = et_of(S0)
    elif et_mode == 'curr': et = et_of(S1)
    else: et = .5 * (et_of(S0) + et_of(S1))
    return (S1 + F1 + G1) - (S0 + F0 + G0) - (P - et - q1)
