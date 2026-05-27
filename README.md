# Post-Surgery Pain Management — RK4 Numerical Simulation

> **P346 Computational Physics Project** · NISER Bhubaneswar, December 2024  
> Author: **Arka Ghosh** · Guide: **Dr. Colin Benjamin**

---

## Overview

This repository implements a **pharmacokinetic pain management model** for a
post-surgery patient treated with three drugs simultaneously:

| Symbol | Drug |
|--------|------|
| **D1** | Long-acting opioid  (half-life 10 h, dosed every 24 h) |
| **D2** | Short-acting opioid (half-life  4 h, dosed every 12 h) |
| **D3** | Non-opioid          (half-life  4 h, dosed every 48 h) |

Subjective pain **P** (0–10 scale) is driven by the drug concentrations in the
bloodstream. The full system is solved using a hand-written **RK4** integrator.

Based on:
> Clifton *et al.*, "Hybrid statistical and mechanistic mathematical model
> guides mobile health intervention for chronic pain,"
> *Journal of Computational Biology*, 24(7):675–688, 2017.

---

## Repository Structure

```
pain-management-rk4/
├── README.md
├── images/          # Output plots (auto-generated)
├── report/          # Full P346 project report (PDF)
└── src/
    └── pain_management.py
```

---

## Model Equations

$$\frac{dP}{dt} = -(k_0 + k_1 D_1 + k_2 D_2 + k_3 D_3)\,P + k_0 u$$

$$\frac{dD_i}{dt} = -k_{D_i} D_i + \sum_{j=1}^{N_i} \delta(t - \tau_{i,j})$$

The Dirac delta terms model instantaneous unit doses at scheduled times.

### Parameters

| Parameter | Value | Meaning |
|-----------|-------|---------|
| u | 8.01 | Baseline unmitigated pain |
| k₀ | ln(2)/2 | Relaxation rate without drugs |
| k₁ | 0.319 | D1 pain impact |
| k₂ | 0.184 | D2 pain impact |
| k₃ | 0.201 | D3 pain impact |
| k_D1 | ln(2)/10 | D1 elimination rate |
| k_D2 | ln(2)/4 | D2 elimination rate |
| k_D3 | ln(2)/4 | D3 elimination rate |

### Dynamic Unmitigated Pain (Q5)

$$\frac{du}{dt} = -r\,(u - u_\infty), \quad u_\infty = 3,\quad u(0) = 8.01$$

Condition $u(120\,\text{h}) = 5$ gives $r \approx 0.219\,\text{h}^{-1}$.

---

## Scenarios Simulated

| File | Scenario |
|------|----------|
| `q1_standard_schedule.png` | All three drugs on schedule |
| `q2_no_D3.png` | Patient forgets non-opioid (D3 skipped) |
| `q3_only_D3.png` | Bad reaction to opioids — only D3 taken |
| `q4_P0_10.png` | Severe initial pain P₀ = 10 |
| `q5_dynamic_u.png` | Unmitigated pain u(t) decays over time |

---

## Getting Started

### Prerequisites

```bash
pip install numpy matplotlib
```

### Run all scenarios

```bash
cd src
python pain_management.py
```

Plots are saved to `images/`.

---

## Key Observations

- **Standard schedule**: pain oscillates between ~3.5–5.5, well below the
  unmitigated baseline of 8.01. The long-acting opioid (D1) provides a
  sustained floor that prevents large rebounds.
- **No D3**: pain peaks are slightly higher (~5.5–6.0) but the two opioids
  still maintain reasonable control.
- **Only D3**: pain spikes to ~7–8 between doses — the non-opioid alone is
  insufficient for post-surgery pain.
- **P₀ = 10**: the combined drug regimen rapidly pulls pain down within the
  first few hours, converging to the same oscillatory pattern as Q1.
- **Dynamic u(t)**: the most realistic scenario — as the patient heals, the
  pain envelope gradually decreases toward 1–2 by end of week.

---

## Numerical Method

RK4 with time step $h = 0.1$ h over a 168-hour (1-week) window.
Dirac delta doses are applied as instantaneous unit increments at the
scheduled time points.

$$y_{n+1} = y_n + \frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4) + \mathcal{O}(h^5)$$

---

## References

1. S. M. Clifton *et al.*, *Journal of Computational Biology*, 24(7):675–688, 2017.
2. E. Sullivan, *Numerical Methods: An Inquiry-Based Approach With Python*,
   Cambridge University Press, 2022.
3. A. Gezerlis, *Numerical Methods in Physics with Python*,
   Cambridge University Press, 2023.

---

## License

MIT — free to use, modify, and distribute with attribution.
