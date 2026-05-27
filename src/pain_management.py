"""
Post-Surgery Pain Management Model
====================================
Mathematical model of a patient's subjective pain level as treated
pharmaceutically by three drugs, based on:

  Clifton et al., "Hybrid statistical and mechanistic mathematical model
  guides mobile health intervention for chronic pain",
  Journal of Computational Biology, 24(7):675-688, 2017.

Numerically solved using the Runge-Kutta 4th Order (RK4) method.

Author : Arka Ghosh
Course : P346 Computational Physics, NISER Bhubaneswar
Guide  : Dr. Colin Benjamin
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

u     = 8.01                  # Baseline unmitigated pain level
k0    = np.log(2) / 2         # Relaxation rate to baseline (no drugs)
k1    = 0.319                 # Impact of long-acting opioid  (D1)
k2    = 0.184                 # Impact of short-acting opioid (D2)
k3    = 0.201                 # Impact of non-opioid          (D3)
kD1   = np.log(0.5) / -10    # Elimination rate of D1 (half-life 10 h)
kD2   = np.log(0.5) / -4     # Elimination rate of D2 (half-life  4 h)
kD3   = np.log(0.5) / -4     # Elimination rate of D3 (half-life  4 h)

# Simulation window
T_MAX = 7 * 24               # 1 week in hours
DT    = 0.1                  # time step (hours)

# ---------------------------------------------------------------------------
# Dose schedules
# ---------------------------------------------------------------------------

DOSE_D1 = np.arange(2,  T_MAX + 1, 24)   # long-acting opioid  every 24 h
DOSE_D2 = np.arange(0,  T_MAX + 1, 12)   # short-acting opioid every 12 h
DOSE_D3 = np.arange(24, T_MAX + 1, 48)   # non-opioid          every 48 h

# ---------------------------------------------------------------------------
# ODE right-hand sides
# ---------------------------------------------------------------------------

def f_D1(D1):      return -kD1 * D1
def f_D2(D2):      return -kD2 * D2
def f_D3(D3):      return -kD3 * D3

def f_P(P, D1, D2, D3, u_val):
    decay = k0 + k1*D1 + k2*D2 + k3*D3
    return -decay * P + k0 * u_val

def f_u(u_val, r, u_inf):
    """Exponential decay of unmitigated pain toward equilibrium u_inf."""
    return -r * (u_val - u_inf)

# ---------------------------------------------------------------------------
# RK4 helper (single scalar ODE step)
# ---------------------------------------------------------------------------

def rk4_scalar(f_val, dt):
    """One RK4 step for dY/dt = f evaluated at current Y."""
    k1 = f_val
    k2 = k1          # linear ODEs: f doesn't depend on t explicitly
    k3 = k2
    k4 = k3
    return (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)

# ---------------------------------------------------------------------------
# Dose application  (Dirac delta → instantaneous unit dose)
# ---------------------------------------------------------------------------

def apply_dose(D, dose_times, t):
    return D + 1 if t in dose_times else D

# ---------------------------------------------------------------------------
# Core simulation engine
# ---------------------------------------------------------------------------

def simulate(P0=3.0, dose_d1=DOSE_D1, dose_d2=DOSE_D2, dose_d3=DOSE_D3,
             dynamic_u=False, r_u=0.219, u_inf=3.0, u0=8.01):
    """
    Run the pain-management simulation for one week.

    Parameters
    ----------
    P0        : initial pain level
    dose_d1/2/3 : arrays of dose times (hours); pass [] to skip a drug
    dynamic_u : if True, unmitigated pain u decays toward u_inf
    r_u       : decay rate for u  (only used when dynamic_u=True)
    u_inf     : equilibrium unmitigated pain
    u0        : initial unmitigated pain

    Returns
    -------
    t, P, D1, D2, D3, U  — all as numpy arrays over the simulation window
    """
    t_pts = np.arange(0, T_MAX + DT, DT)
    n     = len(t_pts)

    P  = np.zeros(n);  P[0]  = P0
    D1 = np.zeros(n)
    D2 = np.zeros(n)
    D3 = np.zeros(n)
    U  = np.zeros(n);  U[0]  = u0

    dose_d1 = set(np.round(dose_d1, 6))
    dose_d2 = set(np.round(dose_d2, 6))
    dose_d3 = set(np.round(dose_d3, 6))

    for i in range(1, n):
        t = round(t_pts[i], 6)

        # --- apply instantaneous doses at this time step ---
        D1[i-1] = apply_dose(D1[i-1], dose_d1, t)
        D2[i-1] = apply_dose(D2[i-1], dose_d2, t)
        D3[i-1] = apply_dose(D3[i-1], dose_d3, t)

        # --- RK4 for D1 ---
        k1_ = DT * f_D1(D1[i-1])
        k2_ = DT * f_D1(D1[i-1] + 0.5*k1_)
        k3_ = DT * f_D1(D1[i-1] + 0.5*k2_)
        k4_ = DT * f_D1(D1[i-1] + k3_)
        D1[i] = D1[i-1] + (k1_ + 2*k2_ + 2*k3_ + k4_) / 6

        # --- RK4 for D2 ---
        k1_ = DT * f_D2(D2[i-1])
        k2_ = DT * f_D2(D2[i-1] + 0.5*k1_)
        k3_ = DT * f_D2(D2[i-1] + 0.5*k2_)
        k4_ = DT * f_D2(D2[i-1] + k3_)
        D2[i] = D2[i-1] + (k1_ + 2*k2_ + 2*k3_ + k4_) / 6

        # --- RK4 for D3 ---
        k1_ = DT * f_D3(D3[i-1])
        k2_ = DT * f_D3(D3[i-1] + 0.5*k1_)
        k3_ = DT * f_D3(D3[i-1] + 0.5*k2_)
        k4_ = DT * f_D3(D3[i-1] + k3_)
        D3[i] = D3[i-1] + (k1_ + 2*k2_ + 2*k3_ + k4_) / 6

        # --- RK4 for u (if dynamic) ---
        u_cur = U[i-1]
        if dynamic_u:
            k1_ = DT * f_u(u_cur,              r_u, u_inf)
            k2_ = DT * f_u(u_cur + 0.5*k1_,   r_u, u_inf)
            k3_ = DT * f_u(u_cur + 0.5*k2_,   r_u, u_inf)
            k4_ = DT * f_u(u_cur + k3_,        r_u, u_inf)
            U[i] = u_cur + (k1_ + 2*k2_ + 2*k3_ + k4_) / 6
        else:
            U[i] = u_cur

        # --- RK4 for P ---
        k1_ = DT * f_P(P[i-1],             D1[i-1], D2[i-1], D3[i-1], u_cur)
        k2_ = DT * f_P(P[i-1] + 0.5*k1_,  D1[i-1], D2[i-1], D3[i-1], u_cur)
        k3_ = DT * f_P(P[i-1] + 0.5*k2_,  D1[i-1], D2[i-1], D3[i-1], u_cur)
        k4_ = DT * f_P(P[i-1] + k3_,       D1[i-1], D2[i-1], D3[i-1], u_cur)
        P[i] = P[i-1] + (k1_ + 2*k2_ + 2*k3_ + k4_) / 6

    return t_pts, P, D1, D2, D3, U

# ---------------------------------------------------------------------------
# Plotting helper
# ---------------------------------------------------------------------------

def plot_result(t, P, D1, D2, D3, title, save_path,
                show_D1=True, show_D2=True, show_D3=True):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))

    ax1.plot(t, P, color='r', label='Pain Level (P)')
    ax1.set_title(title)
    ax1.set_ylabel('Pain Level (0–10 scale)')
    ax1.set_ylim(0, 10)
    ax1.legend(); ax1.grid(True)

    if show_D1: ax2.plot(t, D1, color='b',      label='Long-acting Opioid (D1)')
    if show_D2: ax2.plot(t, D2, color='g',      label='Short-acting Opioid (D2)')
    if show_D3: ax2.plot(t, D3, color='purple', label='Non-opioid (D3)')
    ax2.set_xlabel('Time (hours)')
    ax2.set_ylabel('Drug Concentration')
    ax2.legend(); ax2.grid(True)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {save_path}")

# ---------------------------------------------------------------------------
# All scenarios
# ---------------------------------------------------------------------------

def run_all(save_dir="images"):
    os.makedirs(save_dir, exist_ok=True)

    # Q1 — Standard dosing schedule
    print("Q1: Standard medication schedule")
    t, P, D1, D2, D3, _ = simulate()
    plot_result(t, P, D1, D2, D3,
                "Pain Level & Drug Concentrations — Standard Schedule",
                f"{save_dir}/q1_standard_schedule.png")

    # Q2 — Forget the non-opioid (D3 skipped)
    print("Q2: Non-opioid (D3) skipped")
    t, P, D1, D2, D3, _ = simulate(dose_d3=[])
    plot_result(t, P, D1, D2, D3,
                "Pain Level & Drug Concentrations — No Non-Opioid (D3 Skipped)",
                f"{save_dir}/q2_no_D3.png")

    # Q3 — Bad reaction to opioids; only non-opioid taken
    print("Q3: Only non-opioid (D3) taken")
    t, P, D1, D2, D3, _ = simulate(dose_d1=[], dose_d2=[])
    plot_result(t, P, D1, D2, D3,
                "Pain Level & Drug Concentrations — Only Non-Opioid (D3)",
                f"{save_dir}/q3_only_D3.png",
                show_D1=False, show_D2=False)

    # Q4 — Initial pain P0 = 10
    print("Q4: Initial pain P0 = 10")
    t, P, D1, D2, D3, _ = simulate(P0=10)
    plot_result(t, P, D1, D2, D3,
                "Pain Level & Drug Concentrations — Initial Pain P₀ = 10",
                f"{save_dir}/q4_P0_10.png")

    # Q5 — Dynamic unmitigated pain u(t) decaying to equilibrium 3
    print("Q5: Dynamic unmitigated pain u(t) → equilibrium 3")
    t, P, D1, D2, D3, U = simulate(dynamic_u=True)

    # Pain plot with u(t) overlay
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 10))
    ax1.plot(t, P,  color='r',      label='Pain Level (P)');  ax1.set_ylabel('Pain Level'); ax1.set_ylim(0, 6)
    ax1.set_title("Pain Level, Drug Concentrations & Dynamic Unmitigated Pain u(t)")
    ax1.legend(); ax1.grid(True)
    ax2.plot(t, D1, color='b',      label='Long-acting Opioid (D1)')
    ax2.plot(t, D2, color='g',      label='Short-acting Opioid (D2)')
    ax2.plot(t, D3, color='purple', label='Non-opioid (D3)')
    ax2.set_ylabel('Drug Concentration'); ax2.legend(); ax2.grid(True)
    ax3.plot(t, U,  color='darkorange', label='Unmitigated Pain u(t)')
    ax3.axhline(3, color='k', linestyle='--', linewidth=0.8, label='Equilibrium u∞ = 3')
    ax3.set_xlabel('Time (hours)'); ax3.set_ylabel('u(t)'); ax3.legend(); ax3.grid(True)
    fig.tight_layout()
    fig.savefig(f"{save_dir}/q5_dynamic_u.png", dpi=150)
    plt.close(fig)
    print(f"  Saved → {save_dir}/q5_dynamic_u.png")

    print("\nAll plots saved.")


if __name__ == "__main__":
    run_all()
