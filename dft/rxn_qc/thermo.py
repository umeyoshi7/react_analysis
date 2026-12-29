"""振動数から熱補正と Cp を求める (理想気体・剛体回転・調和振動)."""
from __future__ import annotations

import math

R_KJ = 8.31446261815324e-3      # kJ/mol/K
CM_TO_K = 1.438776877           # hc/k_B [cm K]


def h_corr_kJ(freqs_cm: list[float], n_atoms: int, linear: bool, scale: float, T: float) -> float:
    """H(T) − E_el (kJ/mol). ゼロ点振動を含む. 対称数は H に影響しない."""
    if n_atoms == 1:
        return 2.5 * R_KJ * T
    vib = 0.0
    for f in freqs_cm:
        theta = f * scale * CM_TO_K
        vib += 0.5 * theta + theta / math.expm1(theta / T)
    return R_KJ * (vib + T * (3.5 if linear else 4.0))


def cp_J(freqs_cm: list[float], n_atoms: int, linear: bool, scale: float, T: float) -> float:
    """理想気体の Cp(T) (J/mol/K)."""
    if n_atoms == 1:
        return 2.5 * R_KJ * 1000
    vib = 0.0
    for f in freqs_cm:
        x = f * scale * CM_TO_K / T
        vib += x * x * math.exp(-x) / (1 - math.exp(-x)) ** 2
    return R_KJ * 1000 * (vib + (3.5 if linear else 4.0))
