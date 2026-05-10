from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

PKG_DIR = Path(__file__).resolve().parent
IMAGE_DIR = PKG_DIR / "images"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family"    : "serif",
    "font.serif"     : ["Times New Roman", "DejaVu Serif"],
    "font.size"      : 12,
    "axes.labelsize" : 12,
    "axes.titlesize" : 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "lines.linewidth": 2.0,
    "axes.linewidth" : 1.0,
    "grid.linewidth" : 0.8,
    "grid.alpha"     : 0.45,
    "figure.dpi"     : 180,
    "savefig.dpi"    : 300,
    "savefig.bbox"   : "tight",
})

COLORS = {"mac": "#1f77b4", "air": "#d62728", "mr": "#2ca02c"}
LS     = {"mac": "-",       "air": "--",       "mr": "-."}

def style_axis(ax):
    ax.grid(True, which="major", linestyle="-", alpha=0.45)
    ax.grid(True, which="minor", linestyle=":", alpha=0.25)
    ax.minorticks_on()
    ax.legend(frameon=True, framealpha=0.95, edgecolor="#cccccc")

mc   = 300.0
c    = 2_000.0
G    = 9.81
phi  = np.arcsin(0.15 / 0.40)
cos2 = np.cos(phi) ** 2

k_mac    = 20_000.0
keff_mac = k_mac * cos2
om0_mac  = np.sqrt(keff_mac / mc)
zeta_mac = c * cos2 / (2 * mc * om0_mac)

gamma    = 1.4
P0       = 500_000.0
w_bel    = 0.13
r_bel    = 0.20
k_air    = gamma * P0 * np.pi * w_bel**2 / (4 * r_bel)
keff_air = k_air * cos2
om0_air  = np.sqrt(keff_air / mc)
zeta_air = c * cos2 / (2 * mc * om0_air)

om0_mr = om0_mac
c0     = 500.0
beta   = 800.0
I_max  = 4.0
I_min  = 0.0
K_N    = 0.012

c_crit   = 2 * mc * om0_mr / cos2
I_settle = np.sqrt((c_crit - c0) / beta)

def c_mr(I):    return c0 + beta * I**2
def zeta_mr(I): return c_mr(I) * cos2 / (2 * mc * om0_mr)

Hb, Ar, Hp, Tp = 0.05, 0.02, 0.04, 0.30
DT = 2e-3

def road_bump(t):
    t = np.asarray(t, float)
    return np.where(t >= 0, Hb, 0.0), np.zeros_like(t)

def road_pot(t):
    t    = np.asarray(t, float)
    mask = (t >= 0) & (t <= Tp)
    R    = np.where(mask, -Hp * np.sin(np.pi * t / Tp), 0.0)
    Rd   = np.where(mask, -Hp * (np.pi / Tp) * np.cos(np.pi * t / Tp), 0.0)
    return R, Rd


class LinearSuspension:
    def __init__(self, om0, zeta):
        self.om0  = om0
        self.zeta = zeta

    def run(self, road_fn, t_end):
        sol = solve_ivp(
            lambda t, Y: [
                Y[1],
                -self.om0**2 * (Y[0] - float(road_fn(t)[0]))
                - 2*self.zeta*self.om0 * (Y[1] - float(road_fn(t)[1]))
            ],
            (0., t_end), [0., 0.],
            t_eval=np.arange(0., t_end, DT),
            method="RK45", rtol=1e-6, atol=1e-8
        )
        t, x, v = sol.t, sol.y[0], sol.y[1]
        R, Rd   = road_fn(t)
        xdd     = -self.om0**2 * (x - R) - 2*self.zeta*self.om0 * (v - Rd)
        return t, x, xdd


class MRDamper:
    def __init__(self, mode):
        self.mode = mode

    def _current(self, v, xdd):
        if self.mode == "settle":
            return I_settle
        if self.mode == "comfort":
            arg = max(0., 2*mc**2 * K_N * abs(xdd) / cos2 - c0)
            return min(I_max, np.sqrt(arg / beta))
        if self.mode == "sport":
            return I_max if v * xdd > 0 else I_min

    def run(self, road_fn, t_end):
        t_arr         = np.arange(0., t_end, DT)
        R_arr, Rd_arr = road_fn(t_arr)
        n             = len(t_arr)
        x_arr         = np.zeros(n)
        v_arr         = np.zeros(n)
        xdd_arr       = np.zeros(n)
        I_cur         = I_settle

        for i in range(n - 1):
            x, v, R, Rd = x_arr[i], v_arr[i], R_arr[i], Rd_arr[i]
            h            = t_arr[i+1] - t_arr[i]

            xdd_est = -om0_mr**2*(x-R) - 2*zeta_mr(I_cur)*om0_mr*(v-Rd)
            I_cur   = self._current(v, xdd_est)
            z       = zeta_mr(I_cur)

            def f(xi, vi):
                return np.array([vi, -om0_mr**2*(xi-R) - 2*z*om0_mr*(vi-Rd)])

            k1 = f(x,            v)
            k2 = f(x+h/2*k1[0], v+h/2*k1[1])
            k3 = f(x+h/2*k2[0], v+h/2*k2[1])
            k4 = f(x+h*k3[0],   v+h*k3[1])

            step         = h/6 * (k1 + 2*k2 + 2*k3 + k4)
            x_arr[i+1]   = x + step[0]
            v_arr[i+1]   = v + step[1]
            xdd_arr[i]   = k1[1]

        xdd_arr[-1] = xdd_arr[-2]
        return t_arr, x_arr, xdd_arr


MacPherson = LinearSuspension(om0_mac, zeta_mac)
AirFixed   = LinearSuspension(om0_air, zeta_air)

def normal_force(xdd): return mc * (xdd + G)
def jerk(t, xdd):      return np.gradient(xdd, t)

def decay_time(zeta, om0):
    if   zeta <  1: return np.log(20) / (zeta * om0)
    elif zeta == 1: return 4.74 / om0
    else:           return np.log(20) / ((zeta - np.sqrt(zeta**2 - 1)) * om0)

def frf(om0, zeta, freqs):
    r = 2 * np.pi * np.asarray(freqs) / om0
    return np.sqrt((1 + (2*zeta*r)**2) / ((1 - r**2)**2 + (2*zeta*r)**2))


freqs = np.linspace(0.5, 15, 500)
om_r  = 2 * np.pi * freqs

S_mac = decay_time(zeta_mac, om0_mac)
S_air = decay_time(zeta_air, om0_air)
S_mr  = decay_time(1.0,      om0_mr)

TIME_CASES = [
    (road_bump, 8.0, "Step Bump"),
    (road_pot,  7.0, "Pothole"),
]


if __name__ == "__main__":
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle(r"Normal Force $N(t) = m_c\,(\ddot{x}_c + g)$  [N]", y=1.01)

    for ax, (road_fn, t_end, title) in zip(axes[:2], TIME_CASES):
        for key, system, label in [
            ("mac", MacPherson,          "MacPherson"),
            ("air", AirFixed,            "Air (fixed)"),
            ("mr",  MRDamper("comfort"), "MR (comfort)"),
        ]:
            t, x, xdd = system.run(road_fn, t_end)
            ax.plot(t, normal_force(xdd), color=COLORS[key], ls=LS[key], label=label)
        ax.axhline(mc * G, color="gray", ls=":", lw=0.9, label=f"Static {mc*G:.0f} N")
        ax.set(xlabel="Time [s]", ylabel=r"$N(t)$ [N]", title=title)
        style_axis(ax)

    for key, om0, zeta, label in [
        ("mac", om0_mac, zeta_mac,          "MacPherson"),
        ("air", om0_air, zeta_air,          "Air (fixed)"),
        ("mr",  om0_mr,  zeta_mr(I_max/2),  "MR (comfort)"),
    ]:
        axes[2].semilogy(freqs, mc * om_r**2 * Ar * frf(om0, zeta, freqs),
                         color=COLORS[key], ls=LS[key], label=label)
    axes[2].axhline(mc * G, color="gray", ls=":", lw=0.9, label=f"Static {mc*G:.0f} N")
    axes[2].set(xlabel="Frequency [Hz]", ylabel=r"$|\hat{N}|$ [N]",
                title="Sinusoidal Sweep (FRF)", xlim=(0.5, 15))
    axes[2].set_xscale("log")
    style_axis(axes[2])

    plt.tight_layout()
    out = IMAGE_DIR / "fig_normal_force.png"
    plt.savefig(out)
    plt.close()
    print(f"Saved {out}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle(r"Jerk $J(t) = \dddot{x}_c$  [m/s$^3$]", y=1.01)

    for ax, (road_fn, t_end, title) in zip(axes[:2], TIME_CASES):
        for key, system, label in [
            ("mac", MacPherson,       "MacPherson"),
            ("air", AirFixed,         "Air (fixed)"),
            ("mr",  MRDamper("sport"),"MR (sport)"),
        ]:
            t, x, xdd = system.run(road_fn, t_end)
            ax.plot(t, jerk(t, xdd), color=COLORS[key], ls=LS[key], label=label)
        ax.set(xlabel="Time [s]", ylabel=r"$J(t)$ [m/s$^3$]", title=title)
        style_axis(ax)

    for key, om0, zeta, label in [
        ("mac", om0_mac, zeta_mac,         "MacPherson"),
        ("air", om0_air, zeta_air,         "Air (fixed)"),
        ("mr",  om0_mr,  zeta_mr(I_max/2), "MR (sport)"),
    ]:
        axes[2].semilogy(freqs, mc * om_r**3 * Ar * frf(om0, zeta, freqs),
                         color=COLORS[key], ls=LS[key], label=label)
    axes[2].set(xlabel="Frequency [Hz]", ylabel=r"$|\hat{J}|$ [m/s$^3$]",
                title="Sinusoidal Sweep (FRF)", xlim=(0.5, 15))
    axes[2].set_xscale("log")
    style_axis(axes[2])

    plt.tight_layout()
    out = IMAGE_DIR / "fig_jerk.png"
    plt.savefig(out)
    plt.close()
    print(f"Saved {out}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle(r"Displacement $x_c(t)$ [mm] and Transmissibility $|H(\omega_r)|$",
                 y=1.01)

    for ax, (road_fn, t_end, title) in zip(axes[:2], TIME_CASES):
        for key, system, label in [
            ("mac", MacPherson,          f"MacPherson  $S={S_mac:.2f}$ s"),
            ("air", AirFixed,            f"Air (fixed) $S={S_air:.2f}$ s"),
            ("mr",  MRDamper("settle"),  f"MR (settle) $S={S_mr:.2f}$ s"),
        ]:
            t, x, xdd = system.run(road_fn, t_end)
            ax.plot(t, x * 1000, color=COLORS[key], ls=LS[key], label=label)
        t_road = np.linspace(0, t_end, 2000)
        R_road, _ = road_fn(t_road)
        ax.plot(t_road, R_road * 1000, color="gray", ls=":", lw=0.9, label=r"Road $R(t)$")
        ax.set(xlabel="Time [s]", ylabel=r"$x_c$ [mm]", title=title)
        style_axis(ax)

    for key, om0, zeta, label in [
        ("mac", om0_mac, zeta_mac, f"MacPherson  $S={S_mac:.2f}$ s"),
        ("air", om0_air, zeta_air, f"Air (fixed) $S={S_air:.2f}$ s"),
        ("mr",  om0_mr,  1.0,      f"MR (settle) $S={S_mr:.2f}$ s"),
    ]:
        axes[2].plot(freqs, frf(om0, zeta, freqs),
                     color=COLORS[key], ls=LS[key], label=label)
    axes[2].axhline(1.0, color="gray", ls=":", lw=0.9)
    axes[2].set(xlabel="Frequency [Hz]", ylabel=r"$|H(\omega_r)|$",
                title="Sinusoidal Sweep (FRF)", xlim=(0.5, 15))
    axes[2].set_xscale("log")
    style_axis(axes[2])

    plt.tight_layout()
    out = IMAGE_DIR / "fig_transient.png"
    plt.savefig(out)
    plt.close()
    print(f"Saved {out}")

    print(f"\n{'System':<18} {'om0':>10} {'f0 Hz':>8} {'zeta':>8} {'S s':>8}")
    for name, om0, z in [
        ("MacPherson",  om0_mac, zeta_mac),
        ("Air (fixed)", om0_air, zeta_air),
        ("MR settle",   om0_mr,  1.0),
    ]:
        print(f"{name:<18} {om0:>10.3f} {om0/(2*np.pi):>8.3f} {z:>8.4f} {decay_time(z,om0):>8.3f}")
    print(f"\nI_settle = {I_settle:.3f} A   zeta(I_settle) = {zeta_mr(I_settle):.4f}")
