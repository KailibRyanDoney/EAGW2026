import numpy as np

G = 6.674e-8
C = 2.998e10
MSUN = 1.989e33
PC = 3.086e18
MPC = 3.086e24
NU = C / 600e-7
BAND_LN = np.log(700 / 400)

DISC = {"R_pc": 3.3, "h": 0.004, "rho": 2e-16, "logM": 8.6}
JET = {"f_c": 10.0, "f_acc": 2.0, "theta0": 0.2, "f_corr": 3.0}
F_OP = 0.1
HOST_NU_L_NU = 0.06 * 1.26e38 * 10 ** DISC["logM"] / 5


def disc_values(disc=DISC):
    R = disc["R_pc"] * PC
    m_smbh = 10 ** disc["logM"] * MSUN
    H = disc["h"] * R
    omega = np.sqrt(G * m_smbh / R**3)
    return R, m_smbh, H, disc["rho"], omega, H * omega


def jet_properties(mf_msun, af, disc=DISC, jet=JET):
    R, m_smbh, H, rho, omega, cs = disc_values(disc)
    mf = np.asarray(mf_msun, dtype=float) * MSUN
    af = np.asarray(af, dtype=float)
    r_hill = R * (mf / (3 * m_smbh)) ** (1 / 3)
    r_w = r_hill.copy()
    for _ in range(30):
        v_sh = r_w * omega
        r_bhl = 2 * G * mf / (cs**2 + v_sh**2)
        r_w = np.minimum(r_bhl, r_hill)
    v_sh = r_w * omega
    r_h = np.minimum(r_w, H)
    mdot_bhl = jet["f_c"] * r_w * r_h * rho * np.sqrt(cs**2 + v_sh**2)
    mdot = jet["f_acc"] * mdot_bhl
    L_j = af**2 * mdot * C**2
    ell = L_j / (rho * H**2 * jet["theta0"] ** 4 * C**3)
    beta_h = ((35 / 18) ** 2 * ell / jet["f_corr"] ** 2) ** (1 / 3)
    return {"L_j": L_j, "beta_h": beta_h}


def weight(theta_v, beta):
    return np.cos(theta_v) * ((1 - beta) / (1 - beta * np.cos(theta_v))) ** 3


def ab_mag(nu_l_nu, dist):
    with np.errstate(divide="ignore", invalid="ignore"):
        return -2.5 * np.log10(nu_l_nu / (4 * np.pi * dist**2) / NU) - 48.60


def optical_mag(l_band, dist):
    return ab_mag(l_band / BAND_LN, dist)


def folded_angle(theta_jn):
    return np.minimum(theta_jn, np.pi - theta_jn)
