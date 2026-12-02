"""Standalone verifier for The magnetic Neumann disk under deformation (Daniel Duncan, 2026).

Run single-threaded in Python isolated mode from this directory:
  OMP_NUM_THREADS=1 python -B -I verify_all_independent.py

Dependencies: Python >= 3.11 and python-flint (Arb ball arithmetic).
Uses only the Python standard library and python-flint (no numpy/scipy).
"""
from __future__ import annotations

from fractions import Fraction
import gzip
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

from flint import arb, ctx

_HERE = os.path.dirname(os.path.abspath(__file__))
CERT_DIR = os.path.join(_HERE, "certificates")
VEC_DEN = 1000000


# ===========================================================================
# 0. Standalone Arb & Exact Rational Primitives (zero local imports)
# ===========================================================================

def f2a(fr: Fraction) -> arb:
    return arb(fr.numerator) / arb(fr.denominator)


def box_ball(lo: Fraction, hi: Fraction) -> arb:
    assert lo <= hi
    return f2a(lo).union(f2a(hi))


def pair_to_frac(p: List[int]) -> Fraction:
    return Fraction(int(p[0]), int(p[1]))


def arb_poly_mul(p: List[arb], q: List[arb]) -> List[arb]:
    out = [arb(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] = out[i + j] + a * b
    return out


def dtn_pos_series_arb(m: int, lam: arb, B: arb, eps_exp: int = -28) -> arb:
    """Exact positive-term Kummer power series DtN D_m(lam; B) for m >= 0, 0 < lam < B."""
    a = (arb(1) - lam / B) / arb(2)
    z = B / arb(2)
    b = arb(m + 1)
    assert m >= 0 and a > arb(0) and z > arb(0)
    t = arb(1); S0 = arb(1); S1 = arb(0); n = 0
    eps_stop = arb(10) ** eps_exp
    while True:
        rho = (a + arb(n)) * z / ((b + arb(n)) * arb(n + 1))
        t = t * rho
        n += 1
        S0 = S0 + t
        S1 = S1 + arb(n) * t
        if n * (n + 1) >= m + 1 and rho < arb(85) / arb(100) and t < S0 * eps_stop:
            break
        assert n < 6000
    rho_next = (a + arb(n)) * z / ((b + arb(n)) * arb(n + 1))
    assert n * (n + 1) >= m + 1 and rho_next < arb(1)
    t_next = t * rho_next
    om = arb(1) - rho_next
    tail0 = arb(0).union(t_next / om)
    tail1 = arb(0).union(t_next * (arb(n + 1) * om + rho_next) / (om * om))
    return arb(m) - z + arb(2) * (S1 + tail1) / (S0 + tail0)


def secular_arb(lam: arb, B: arb, ell: int) -> arb:
    z0 = B / arb(2)
    al = abs(ell)
    a = arb(1 + al - ell) / arb(2) - lam / (arb(2) * B)
    b = arb(al + 1)
    return (arb(al) - z0) * z0.hypgeom_1f1(a, b) + (arb(2) * a * z0 / b) * z0.hypgeom_1f1(a + arb(1), b + arb(1))


def dtn_general_arb(ell: int, lam: arb, B: arb) -> arb:
    if ell >= 0 and lam > arb(0) and lam < B:
        return dtn_pos_series_arb(ell, lam, B, eps_exp=-32)
    z0 = B / arb(2)
    al = abs(ell)
    a = arb(1 + al - ell) / arb(2) - lam / (arb(2) * B)
    b = arb(al + 1)
    m1 = z0.hypgeom_1f1(a, b)
    m2 = z0.hypgeom_1f1(a + arb(1), b + arb(1))
    return (arb(al) - z0) + (arb(2) * a * z0 / b) * (m2 / m1)


def certify_M_positive(a: arb, b_int: int, z0: arb, splits: int = 8) -> bool:
    if a > arb(0):
        return True
    b = arb(b_int)
    for j in range(splits):
        zl = z0 * arb(j) / arb(splits)
        zr = z0 * arb(j + 1) / arb(splits)
        if not (zl.union(zr).hypgeom_1f1(a, b) > arb(0)):
            if splits < 128:
                return certify_M_positive(a, b_int, z0, splits * 2)
            return False
    return True


_PT_CACHE: Dict[Tuple[Fraction, int], arb] = {}


def certify_sector_eig_pt(B_fr: Fraction, ell: int, dps: int = 60, tol_bits: int = 75) -> arb:
    """Standalone Arb bisection certifier for lam_{1,ell}^N(B_fr) (zero SciPy!)."""
    key = (B_fr, ell)
    if key in _PT_CACHE:
        v = _PT_CACHE[key]
        if v.rad() <= arb(2) ** (-(tol_bits - 12)) * max(arb(1), abs(v.mid())):
            return v
    old = ctx.dps
    ctx.dps = dps
    try:
        B_a = f2a(B_fr)
        Bf = float(B_fr)
        # Bracket first root below Dirichlet eigenvalue
        use_pos = False
        if ell >= 0:
            # Test if eigenvalue < B via positive series at (1 - 1e-6)*B
            lam_top = B_a * (arb(999999) / arb(1000000))
            if dtn_pos_series_arb(ell, lam_top, B_a, eps_exp=-20) < arb(0):
                lo = arb(0)
                hi = lam_top
                use_pos = True
        if not use_pos:
            # Find bracket below first zero of M(a, |ell|+1, B/2)
            al = abs(ell)
            z0 = B_a / arb(2)
            b_par = arb(al + 1)
            lo = arb(0)
            step = max(arb(1) / arb(4), B_a / arb(4))
            hi = step
            while True:
                a_h = arb(1 + al - ell) / arb(2) - hi / (arb(2) * B_a)
                if not certify_M_positive(a_h, al + 1, z0):
                    # Back off to stay strictly below Dirichlet eigenvalue
                    hi_d = hi
                    lo_d = lo
                    for _ in range(40):
                        mid = (lo_d + hi_d) / arb(2)
                        a_m = arb(1 + al - ell) / arb(2) - mid / (arb(2) * B_a)
                        if certify_M_positive(a_m, al + 1, z0):
                            lo_d = mid
                        else:
                            hi_d = mid
                    hi = lo_d
                    assert secular_arb(hi, B_a, ell) < arb(0)
                    break
                if secular_arb(hi, B_a, ell) < arb(0):
                    break
                lo = hi
                step = step * arb(3) / arb(2)
                hi = lo + step

        def ev(la: arb) -> arb:
            if use_pos and la >= arb(0) and la < B_a:
                return dtn_pos_series_arb(ell, la, B_a, eps_exp=-min(dps - 10, 36))
            return secular_arb(la, B_a, ell)

        assert ev(lo) > arb(0) and ev(hi) < arb(0)
        target = arb(2) ** (-tol_bits) * max(arb(1), hi)
        for _ in range(180):
            if hi - lo <= target:
                break
            mid = (lo + hi) / arb(2)
            fm = ev(mid)
            if fm > arb(0):
                lo = mid
            elif fm < arb(0):
                hi = mid
            else:
                break
        if not use_pos:
            a_hi = arb(1 + abs(ell) - ell) / arb(2) - hi / (arb(2) * B_a)
            assert certify_M_positive(a_hi, abs(ell) + 1, B_a / arb(2))
        res = lo.union(hi)
        _PT_CACHE[key] = res
        return res
    finally:
        ctx.dps = old


def enclose_sector_fh(B_L: Fraction, B_R: Fraction, m: int, dps: int) -> arb:
    old = ctx.dps; ctx.dps = dps
    try:
        lL = certify_sector_eig_pt(B_L, m, dps=dps)
        lR = certify_sector_eig_pt(B_R, m, dps=dps)
        if m == 0:
            return lL.union(lR)
        h = f2a(B_R - B_L)
        Mm = arb(m)
        Mp = f2a(max(Fraction(0), B_R / 2 - m))
        den = Mm + Mp
        lo_b = (Mp * lL + Mm * lR - Mm * Mp * h) / den
        hi_b = (Mm * lL + Mp * lR + Mm * Mp * h) / den
        return max(arb(0), lo_b.lower()).union(hi_b.upper())
    finally:
        ctx.dps = old


def lower_sector_semiconcave(B_L: Fraction, B_R: Fraction, ell: int, dps: int) -> arb:
    old = ctx.dps; ctx.dps = dps
    try:
        lL = certify_sector_eig_pt(B_L, ell, dps=dps)
        if ell <= 0:
            return lL.lower()
        lR = certify_sector_eig_pt(B_R, ell, dps=dps)
        h = f2a(B_R - B_L)
        mn = lL.lower() if lL.lower() <= lR.lower() else lR.lower()
        return mn - (h * h) / arb(16)
    finally:
        ctx.dps = old


def exclude_inactive_sectors(B_L: Fraction, B_R: Fraction, active: List[int], lam_upper: arb, dps: int) -> bool:
    old = ctx.dps; ctx.dps = dps
    try:
        B_mid = f2a((B_L + B_R) / 2)
        delta = f2a((B_R - B_L) / 2)
        ell_max = math.floor(B_R / 2)
        aset = set(active)
        for ell in range(0, ell_max + 1):
            if ell in aset:
                continue
            L_ell = f2a(max(ell, B_R / 2 - ell))
            lam_t = lam_upper + L_ell * delta
            if not (lam_t < B_mid):
                return False
            if not (dtn_pos_series_arb(ell, lam_t, B_mid, eps_exp=-24) > arb(0)):
                return False
        return True
    finally:
        ctx.dps = old


def S2_mobius_arb(B: arb, m: int, lam0: arb) -> Tuple[arb, arb, arb]:
    x = B / arb(2) - arb(m)
    w = B / arb(2) + arb(m)
    dp = lam0 - x * (x - arb(1))
    dm = x * (x + arb(1)) - lam0
    Qp = (w + arb(1)) * dp + w * (x - arb(1))
    Qm = (w - arb(1)) * dm + w * (x + arb(1))
    Dp2 = arb(2) * Qp / (w * (w + arb(1)) - dp)
    Dm2 = arb(2) * Qm / (w * (w - arb(1)) + dm)
    S2 = x * w - ((x + dp) ** 2) / (arb(2) * Dp2) - ((dm + x) ** 2) / (arb(2) * Dm2)
    return S2, Dp2, Dm2


def S2_poly_arb(B: arb, m: int, lam0: arb) -> arb:
    """Polynomial formula for the elliptic mode S_2(B, m) when m >= 1."""
    x = B / arb(2) - arb(m)
    w = B / arb(2) + arb(m)
    assert x > arb(0)
    tau = (lam0 - x * x) / x
    dp_n = lam0 - x * (x - arb(1))
    dm_n = x * (x + arb(1)) - lam0
    Qp = (w + arb(1)) * dp_n + w * (x - arb(1))
    Qm = (w - arb(1)) * dm_n + w * (x + arb(1))
    Wp = w * (w + arb(1)) - dp_n
    Wm = w * (w - arb(1)) + dm_n
    assert Qp > arb(0) and Qm > arb(0) and Wp > arb(0) and Wm > arb(0)
    tau2 = tau * tau
    P_simp = (
        arb(4) * w * w + arb(2) * x * tau2 * w
        + arb(6) * (x ** 3) * tau * (tau2 - arb(4))
        - arb(4) * x * x * (arb(2) * tau2 + arb(3))
    )
    P_val = w * P_simp + arb(2) * (x ** 3) * (arb(1) - tau2) * (tau2 + arb(4))
    res = (-(x * P_val) / (arb(4) * Qp)) / Qm
    assert res.is_finite()
    return res


def radial_moments_arb(gamma: int, m_max: int, k_max: int, dps: int = 35) -> List[List[arb]]:
    old = ctx.dps; ctx.dps = dps
    try:
        alpha = arb(2 * gamma)
        M_top = max(m_max + k_max + 100, int(1.8 * 2 * gamma) + 140)
        assert M_top + 1 > 2 * gamma
        E_a: List[Optional[List[arb]]] = [None] * (M_top + 2)
        E_a[M_top + 1] = [
            arb(0).union(arb(math.factorial(k)) / ((arb(M_top + 1) - alpha) ** (k + 1)))
            for k in range(k_max + 1)
        ]
        for m in range(M_top, -1, -1):
            nxt = E_a[m + 1]
            inv = arb(1) / arb(m + 1)
            row = [arb(0)] * (k_max + 1)
            row[0] = (arb(1) + alpha * nxt[0]) * inv
            for k in range(1, k_max + 1):
                row[k] = (arb(k) * nxt[k - 1] + alpha * nxt[k]) * inv
            E_a[m] = row
        return E_a[:m_max + 1]
    finally:
        ctx.dps = old


def eval_collapsed_7_arb(
    l_list: List[int], dr: int, gamma: int, c_int: List[int], vec_den: int, E_a: List[List[arb]]
) -> Tuple[arb, arb, arb, arb, arb, arb, arb]:
    p_d: Dict[int, List[arb]] = {}; x0_d: Dict[int, List[arb]] = {}; x1_d: Dict[int, List[arb]] = {}
    y0_d: Dict[int, List[arb]] = {}; y1_d: Dict[int, List[arb]] = {}
    deg_len = dr + 2

    def add_a(d, l, k, val):
        if l not in d:
            d[l] = [arb(0)] * deg_len
        d[l][k] = d[l][k] + val

    ga = arb(gamma); q4 = arb(1) / arb(4); vd = arb(vec_den)
    idx = 0
    for l in l_list:
        El_row = E_a[abs(l)]
        for j in range(dr + 1):
            cv = c_int[idx]; idx += 1
            if cv == 0:
                continue
            sc = (arb(cv) / vd) / El_row[2 * j].sqrt()
            add_a(p_d, l, j, sc)
            q_sc = sc * q4
            if l >= 1:
                if j > 0:
                    mj = -arb(j) * sc
                    add_a(x0_d, l - 1, j - 1, mj); add_a(y0_d, l - 1, j - 1, mj)
                    add_a(x0_d, l + 1, j - 1, mj); add_a(y0_d, l + 1, j - 1, arb(j) * sc)
                tlj = (arb(l + j) - ga) * sc
                add_a(x0_d, l - 1, j, tlj); add_a(y0_d, l - 1, j, tlj)
                add_a(x0_d, l - 1, j + 1, ga * sc); add_a(y0_d, l - 1, j + 1, ga * sc)
                add_a(x0_d, l + 1, j, -ga * sc); add_a(y0_d, l + 1, j, ga * sc)
                add_a(x1_d, l + 1, j, q_sc); add_a(y1_d, l + 1, j, -q_sc)
                add_a(x1_d, l - 1, j, -q_sc); add_a(y1_d, l - 1, j, -q_sc)
                add_a(x1_d, l - 1, j + 1, q_sc); add_a(y1_d, l - 1, j + 1, q_sc)
            elif l == 0:
                if j > 0:
                    mj = -arb(j) * sc
                    add_a(x0_d, -1, j - 1, mj); add_a(y0_d, -1, j - 1, mj)
                    add_a(x0_d, 1, j - 1, mj); add_a(y0_d, 1, j - 1, arb(j) * sc)
                add_a(x0_d, -1, j, -ga * sc); add_a(y0_d, -1, j, -ga * sc)
                add_a(x0_d, 1, j, -ga * sc); add_a(y0_d, 1, j, ga * sc)
                add_a(x1_d, 1, j, q_sc); add_a(y1_d, 1, j, -q_sc)
                add_a(x1_d, -1, j, -q_sc); add_a(y1_d, -1, j, -q_sc)
            else:
                m = -l
                if j > 0:
                    mj = -arb(j) * sc
                    add_a(x0_d, l - 1, j - 1, mj); add_a(y0_d, l - 1, j - 1, mj)
                    add_a(x0_d, l + 1, j - 1, mj); add_a(y0_d, l + 1, j - 1, arb(j) * sc)
                add_a(x0_d, l - 1, j, -ga * sc); add_a(y0_d, l - 1, j, -ga * sc)
                tmj = (arb(m + j) - ga) * sc
                add_a(x0_d, l + 1, j, tmj); add_a(y0_d, l + 1, j, -tmj)
                add_a(x0_d, l + 1, j + 1, ga * sc); add_a(y0_d, l + 1, j + 1, -ga * sc)
                add_a(x1_d, l + 1, j, q_sc); add_a(y1_d, l + 1, j, -q_sc)
                add_a(x1_d, l + 1, j + 1, -q_sc); add_a(y1_d, l + 1, j + 1, q_sc)
                add_a(x1_d, l - 1, j, -q_sc); add_a(y1_d, l - 1, j, -q_sc)

    def ip(d1, d2):
        tot = arb(0)
        for l, c1 in d1.items():
            c2 = d2.get(l)
            if c2 is None:
                continue
            El = E_a[abs(l)]
            for k1, v1 in enumerate(c1):
                if v1 == 0: continue
                for k2, v2 in enumerate(c2):
                    if v2 != 0:
                        tot = tot + v1 * v2 * El[k1 + k2]
        return tot

    return (
        ip(p_d, p_d),
        ip(x0_d, x0_d), arb(2) * ip(x0_d, x1_d), ip(x1_d, x1_d),
        ip(y0_d, y0_d), arb(2) * ip(y0_d, y1_d), ip(y1_d, y1_d),
    )


def verify_gaussian4_upper(B_min: int, tL_fr: Fraction, tR_fr: Fraction, cap_fr: Fraction) -> arb:
    old = ctx.dps; ctx.dps = 55
    try:
        assert 0 <= tL_fr < tR_fr and B_min * tR_fr**2 == 1
        gamma = arb(3) / arb(4)
        g_p = [arb(1), arb(33) / arb(1000), arb(242) / arb(1000), arb(-66) / arb(1000)]
        gp_p = [arb(0)] * 5
        for k in range(1, 4): gp_p[k - 1] = gp_p[k - 1] + arb(k) * g_p[k]
        for k in range(4): gp_p[k + 1] = gp_p[k + 1] - gamma * g_p[k]
        N_I = 12
        I_full = [arb(0)] * N_I
        I_full[0] = (arb.pi() / gamma).sqrt() / arb(2)
        I_full[1] = arb(1) / (arb(2) * gamma)
        for n in range(2, N_I): I_full[n] = arb(n - 1) / (arb(2) * gamma) * I_full[n - 2]
        g2 = arb_poly_mul(g_p, g_p); gp2 = arb_poly_mul(gp_p, gp_p); ggp = arb_poly_mul(g_p, gp_p)
        xi_s = sum((c * I_full[k + 1] for k, c in enumerate(g2)), arb(0)) / sum((c * I_full[k] for k, c in enumerate(g2)), arb(0))
        assert xi_s < arb(1) and arb(B_min) / arb(2) - xi_s * arb(B_min).sqrt() > arb(2)
        U_m = arb(B_min).sqrt() / arb(2)
        # Strict > N_I check (not loose > 5!)
        assert arb(2) * gamma * U_m * U_m > arb(N_I)
        eg = (-gamma * U_m * U_m).exp()
        Tub = [arb(0)] * N_I
        Tub[0] = eg / (arb(2) * gamma * U_m); Tub[1] = eg / (arb(2) * gamma)
        for n in range(2, N_I):
            Tub[n] = (U_m ** (n - 1)) * eg / (arb(2) * gamma) + arb(n - 1) / (arb(2) * gamma) * Tub[n - 2]
        IU = [(I_full[n] - Tub[n]).union(I_full[n]) for n in range(N_I)]
        def iU(cs): return sum((c * IU[k] for k, c in enumerate(cs)), arb(0))
        d0 = iU(g2); d1 = iU([arb(0)] + g2); k0 = iU(gp2)
        k1 = arb(-4) * iU([arb(0)] + gp2) - arb(2) * iU(ggp)
        k2 = arb(4) * iU([arb(0), arb(0)] + gp2) + arb(4) * iU([arb(0)] + ggp) + d0
        v0 = iU(arb_poly_mul([xi_s * xi_s, arb(-2) * xi_s, arb(1)], g2))
        lt = sum((abs(c) * Tub[k] for k, c in enumerate(arb_poly_mul([-xi_s, arb(1)], g2))), arb(0))
        th_hi = arb(0); N_sub = 48
        for j in range(N_sub):
            tb = box_ball(tL_fr + (tR_fr - tL_fr) * j / N_sub, tL_fr + (tR_fr - tL_fr) * (j + 1) / N_sub)
            Dj = d0 - arb(2) * tb * d1
            assert Dj > arb(0)
            rat = (k0 + v0 + tb * (k1 + lt) + (tb * tb) * (k2 + d0 / arb(4))) / Dj
            assert rat.is_finite()
            if rat.upper() > th_hi: th_hi = rat.upper()
        assert th_hi < f2a(cap_fr)
        return th_hi
    finally:
        ctx.dps = old


def verify_rational_riccati_lower(
    B_min: int, a_fr: Fraction, b_fr: Fraction, c_fr: Fraction, s_cut_fr: Fraction,
    xi_top_fr: Fraction, target_fr: Fraction, two_over_sqB_fr: Fraction,
) -> arb:
    # Exact Fraction precondition (zero slack!)
    assert Fraction(B_min) * (two_over_sqB_fr ** 2) >= Fraction(4)
    old = ctx.dps; ctx.dps = 55
    try:
        a, b, c = f2a(a_fr), f2a(b_fr), f2a(c_fr)
        target, t_fac = f2a(target_fr), f2a(two_over_sqB_fr)
        min_lb = [arb(10)]

        def p1(sL, sR, xL, xR, depth):
            s, xi = box_ball(sL, sR), box_ball(xL, xR)
            den = arb(1) + s * (a + b * s); dden = a + arb(2) * b * s
            qn = arb(1) - c * s * s; dqn = arb(-2) * c * s
            if den > arb(0):
                q = qn / den; dq = (dqn * den - qn * dden) / (den * den)
                q_fac = arb(1) - (arb(1) - q) ** 2; p_lo = arb(1) - t_fac * s
                if p_lo > arb(0):
                    vals = []; ok = True
                    for pe in (arb(1), p_lo):
                        As = q_fac / pe; Bs = dq - arb(2) * s * q / pe
                        vd = arb(1) + xi * (Bs + As * xi); vu = vd; ok_e = (vd > target)
                        if (not ok_e) and (As > arb(0)):
                            vg = arb(1) - (Bs * Bs) / (arb(4) * As)
                            if vg > target: ok_e = True; vu = vg
                        if not ok_e: ok = False; break
                        vals.append(vu.lower())
                    if ok:
                        lo = vals[0] if vals[0] <= vals[1] else vals[1]
                        if lo < min_lb[0]: min_lb[0] = lo
                        return
            assert depth < 26
            if (sR - sL) >= (xR - xL) / 4:
                m = (sL + sR) / 2; p1(sL, m, xL, xR, depth + 1); p1(m, sR, xL, xR, depth + 1)
            else:
                m = (xL + xR) / 2; p1(sL, sR, xL, m, depth + 1); p1(sL, sR, m, xR, depth + 1)

        p1(Fraction(0), s_cut_fr, Fraction(0), xi_top_fr, 0)

        def p2(tL, tR, xL, xR, depth):
            t, xi = box_ball(tL, tR), box_ball(xL, xR)
            Q = b + t * (a + t); dQ = a + arb(2) * t
            P = c - t * t; dP = arb(-2) * t
            H = P / Q; dH = (dP * Q - P * dQ) / (Q * Q)
            pf = arb(2) - arb(2) * xi * t - xi * t * H
            dw = arb(1) + xi * (t * t) * dH
            if Q > arb(0) and P > arb(0) and pf > arb(0) and dw > target:
                if dw.lower() < min_lb[0]: min_lb[0] = dw.lower()
                return
            assert depth < 14
            if (tR - tL) >= (xR - xL):
                m = (tL + tR) / 2; p2(tL, m, xL, xR, depth + 1); p2(m, tR, xL, xR, depth + 1)
            else:
                m = (xL + xR) / 2; p2(tL, tR, xL, m, depth + 1); p2(tL, tR, m, xR, depth + 1)

        p2(Fraction(0), Fraction(1) / s_cut_fr, Fraction(0), xi_top_fr, 0)
        assert min_lb[0] > target
        return min_lb[0]
    finally:
        ctx.dps = old


# ===========================================================================
# Section 1: Pure Algebra & Analytic Foundations
# ===========================================================================

def verify_section1_pure_algebra() -> None:
    t0 = time.perf_counter()
    print("[Section 1] Shape variation, radial algebra, and weak-field inequalities...")

    # 1.1 Exact polynomial identity -4*Q+*Q-*S2/x == P(w, x, tau) and S1 == 0
    for B, m, lam in [
        (Fraction(10, 1), 3, Fraction(47, 10)),
        (Fraction(25, 1), 9, Fraction(131, 10)),
        (Fraction(100, 1), 42, Fraction(579, 10)),
        (Fraction(4, 1), 1, Fraction(17, 10)),
    ]:
        x = B / 2 - m; w = B / 2 + m; tau = (lam - x * x) / x
        dp = lam - x * (x - 1); dm = x * (x + 1) - lam
        # Check S_1 == 0 via 1-step Mobius D_{m+1} = dp/w, D_{m-1} = dm/w
        Dp1 = dp / w; Dm1 = dm / w
        Np1 = -x * (1 + tau); Nm1 = x * (1 - tau)
        S1 = x * w - (Np1 * Np1) / (2 * Dp1) - (Nm1 * Nm1) / (2 * Dm1)
        assert S1 == 0
        # Check 2-step exact polynomial P(w, x, tau)
        Qp = (w + 1) * dp + w * (x - 1); Qm = (w - 1) * dm + w * (x + 1)
        Dp2 = 2 * Qp / (w * (w + 1) - dp); Dm2 = 2 * Qm / (w * (w - 1) + dm)
        Np2 = -x * (2 + tau); Nm2 = x * (2 - tau)
        S2 = x * w - (Np2 * Np2) / (2 * Dp2) - (Nm2 * Nm2) / (2 * Dm2)
        P_simp = 4 * w * w + 2 * x * tau * tau * w + 6 * (x ** 3) * tau * (tau * tau - 4) - 4 * x * x * (2 * tau * tau + 3)
        P_val = w * P_simp + 2 * (x ** 3) * (1 - tau * tau) * (tau * tau + 4)
        assert -4 * Qp * Qm * S2 == x * P_val

    # 1.2 Full exact-Fraction verification of pure-algebra Theorem 1 (m = 0, m >= 2, m = 1)
    #     and the Riccati identity q_+^2 - (1 - g)^2 == 2m - 1.
    def P_exact(w: Fraction, x: Fraction, tau: Fraction) -> Fraction:
        Ps = 4 * w * w + 2 * x * tau * tau * w + 6 * (x ** 3) * tau * (tau * tau - 4) - 4 * x * x * (2 * tau * tau + 3)
        return w * Ps + 2 * (x ** 3) * (1 - tau * tau) * (tau * tau + 4)

    def pmul(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
        r = [Fraction(0)] * (len(a) + len(b) - 1)
        for i, va in enumerate(a):
            for j, vb in enumerate(b):
                r[i + j] += va * vb
        return r

    def padd(a: List[Fraction], b: List[Fraction], s: int = 1) -> List[Fraction]:
        r = [Fraction(0)] * max(len(a), len(b))
        for i, v in enumerate(a): r[i] += v
        for i, v in enumerate(b): r[i] += s * v
        return r

    def peval(p: List[Fraction], t: Fraction) -> Fraction:
        acc = Fraction(0)
        for v in reversed(p):
            acc = acc * t + v
        return acc

    def bernstein(p: List[Fraction], deg: int) -> List[Fraction]:
        pp = p + [Fraction(0)] * (deg + 1 - len(p))
        return [sum(pp[j] * Fraction(math.comb(k, j), math.comb(deg, j)) for j in range(k + 1)) for k in range(deg + 1)]

    # Case 1 (m = 0): exact Q_- and P(x, x, -s) factorization
    for x in (Fraction(1, 5), Fraction(1, 2), Fraction(1), Fraction(7, 5), Fraction(2)):
        for s in (Fraction(1, 7), Fraction(1, 3), Fraction(1, 2), Fraction(3, 4), Fraction(1)):
            assert (x - 1) * x * (1 + s) + x * (x + 1) == x * ((2 + s) * x - s)
            assert P_exact(x, x, -s) == 2 * (x ** 3) * s * (3 * x * (4 - s * s) - 6 * s - s ** 3)

    # Case 2 (m >= 2): tau in [-1, 0] and exact Bernstein positivity on tau in [0, 1]
    assert 4 * Fraction(7, 3) ** 2 - 20 == Fraction(16, 9) > 0
    A_p = [Fraction(-2), Fraction(-20), Fraction(5, 2), Fraction(15, 2)]
    q2_p = padd([Fraction(284), Fraction(-40), Fraction(-110), Fraction(50)], pmul(A_p, A_p), -1)
    q1_p = [Fraction(-116), Fraction(-200), Fraction(145), Fraction(195)]
    disc_p = padd([348 * v for v in q2_p], pmul(q1_p, q1_p), -1)
    for x in (Fraction(1, 3), Fraction(1), Fraction(7, 4), Fraction(3), Fraction(5)):
        for t in (Fraction(0), Fraction(1, 5), Fraction(1, 2), Fraction(3, 4), Fraction(1), Fraction(6, 5), Fraction(7, 5)):
            w0 = Fraction(8, 5) + (t - Fraction(1, 5)) * x + x * x
            Psimp_v = 4 * w0 * w0 + 2 * x * t * t * w0 + 6 * (x ** 3) * t * (t * t - 4) - 4 * x * x * (2 * t * t + 3)
            assert 25 * Psimp_v == (10 * x * x + peval(A_p, t) * x - 13) ** 2 + peval(q2_p, t) * x * x + peval(q1_p, t) * x + 87
    assert min(bernstein(q2_p, 6)) == Fraction(85, 3) > 0
    assert min(bernstein(disc_p, 8)) == Fraction(29538, 7) > 0

    # Case 3 (m = 1): exact polynomials for tau <= 0, x <= 1, and x >= 1 + shifted cubic
    for x in (Fraction(1, 3), Fraction(1), Fraction(7, 5), Fraction(12, 5)):
        for s in (Fraction(0), Fraction(1, 3), Fraction(2, 3), Fraction(1)):
            assert P_exact(2 + x, x, -s) == 32 + 8 * x * (6 - x * s * s) + 8 * x * s * s + 2 * (x ** 3) * s * (24 - 6 * s - 6 * s * s - s ** 3) + 6 * (x ** 4) * s * (4 - s * s)
    for x in (Fraction(1, 3), Fraction(1), Fraction(3, 2), Fraction(2), Fraction(5, 2)):
        for t in (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1)):
            assert P_exact(2 + x, x, t) == 32 + 48 * x * (1 - x * x * t) + 8 * x * (1 - x) * t * t - 12 * (x ** 3) * t * t * (1 - t) - 2 * (x ** 3) * (t ** 4) - 6 * (x ** 4) * t * (4 - t * t)
            assert Fraction(4, 27) - t * t * (1 - t) == ((t - Fraction(2, 3)) ** 2) * (t + Fraction(1, 3))
    for x in (Fraction(1), Fraction(101, 100), Fraction(3, 2), Fraction(2), Fraction(5, 2)):
        assert P_exact(2 + x, x, Fraction(1)) == 32 + 56 * x - 8 * x * x - 50 * (x ** 3) - 18 * (x ** 4)
    assert P_exact(Fraction(301, 100), Fraction(101, 100), Fraction(1)) > 10
    Px = [Fraction(1), Fraction(1)]
    Pu = [Fraction(102, 100), Fraction(-99, 100), Fraction(-1)]
    def ppow(p: List[Fraction], k: int) -> List[Fraction]:
        r = [Fraction(1)]
        for _ in range(k): r = pmul(r, p)
        return r
    g_y = [Fraction(0)]
    for coeff, kx, ku in [
        (32, 1, 0), (48, 2, 0), (8, 0, 2), (-8, 1, 2),
        (-48, 3, 1), (-12, 2, 2), (12, 1, 3), (-2, 0, 4), (-24, 4, 1), (6, 2, 3),
    ]:
        g_y = padd(g_y, [Fraction(coeff) * v for v in pmul(ppow(Px, kx), ppow(Pu, ku))])
    for y in [Fraction(k, 10) for k in range(10)]:
        x = 1 + y
        u = Fraction(101, 100) * (1 + x) - x * x
        assert peval(g_y, y) == x * P_exact(2 + x, x, u / x)
    assert peval(Pu, Fraction(63, 100)) == Fraction(-3, 5000) < 0
    for y in (Fraction(1, 100), Fraction(1, 5), Fraction(1, 2), Fraction(63, 100)):
        assert (1 + y) - peval(Pu, y) == (y - Fraction(1, 100)) * (y + 2)
    assert g_y[0] > 11 and g_y[1] > -77 and g_y[2] > 54 and g_y[3] > 465
    assert g_y[4] > 0 and g_y[5] > 0 and g_y[6] < 0 and g_y[7] < 0 and g_y[8] < 0
    assert (g_y[4] + g_y[6] + g_y[7] + g_y[8]) > 338
    for z in (Fraction(-1, 5), Fraction(0), Fraction(1, 5), Fraction(1, 2)):
        y = Fraction(1, 5) + z
        assert 11 - 77 * y + 54 * y * y + 465 * (y ** 3) == Fraction(37, 25) + Fraction(2, 5) * z + 333 * z * z + 465 * (z ** 3)
    assert 333 - Fraction(465, 5) == 240 and Fraction(2, 5) ** 2 - 4 * Fraction(37, 25) * 240 < 0

    # Riccati gradient bound: q_+(r)^2 - (1 - g)^2 == 2m - 1.
    for m_v in (1, 2, 3, 10, 50):
        for B_v in (Fraction(40), Fraction(100), Fraction(1600)):
            for r_v in (Fraction(1, 10), Fraction(1, 2), Fraction(1)):
                g_v = m_v - B_v * r_v * r_v / 2
                assert (g_v * g_v + B_v * r_v * r_v) - (1 - g_v) ** 2 == 2 * m_v - 1

    # Check exact Theorem 2 Regime A constant:
    val_A = Fraction(1, 4) - Fraction(49, 256) - Fraction(4, 1) / (Fraction(8, 1) * (Fraction(2, 1) + Fraction(17, 64)))
    assert val_A == Fraction(-6017, 37120) and val_A < 0

    # 1.3 Weak-field ellipse comparison on (0, 1/2]
    B_max = Fraction(1, 2)
    assert (Fraction(1) - B_max / 2) ** 2 > B_max ** 2 / 8  # m=0 uniqueness
    ctx.dps = 40
    assert arb(2).log() / arb(4) < arb(1) / arb(4)  # radial Poincare ||g||^2 <= (1/4) T_0
    c_cs = Fraction(1, 8) * (Fraction(1, 8) - Fraction(2, 6) + Fraction(1, 4))
    assert c_cs == Fraction(1, 192)
    c_fac = Fraction(1) - B_max ** 2 / 32
    lam_rel_lb = Fraction(1) - B_max ** 2 / (384 * c_fac)
    T_rel_ub = B_max ** 2 / (96 * c_fac * c_fac)
    V_over_T_lb = lam_rel_lb / T_rel_ub - Fraction(1)
    assert V_over_T_lb > Fraction(1) / lam_rel_lb  # 376.8 > 1.000657

    # 1.4 Exact virial identity, slope cancellation, and quadratic curvature remainder
    for B, m, lam, f12 in [
        (Fraction(100), Fraction(42), Fraction(58), Fraction(7)),
        (Fraction(1600), Fraction(769), Fraction(934), Fraction(29)),
    ]:
        sqB = int(round(math.sqrt(int(B))))
        t = Fraction(1, sqB); x = B / 2 - m; w = B / 2 + m
        xi = x * t; th = lam * t * t; tau = (lam - x * x) / x; fh = f12 * t
        M = {0: Fraction(1)}
        for n in range(7):
            rhs = (x * x - lam - 2 * n * n) * f12 + 2 * (2 * n + 1) * (m * B + lam) * M[n]
            if n > 0: rhs += 4 * n * (n * n - m * m) * M[n - 1]
            M[n + 1] = rhs / ((n + 1) * B * B)
        J = [sum(((-1) ** j) * math.comb(k, j) * M[j] for j in range(k + 1)) for k in range(7)]
        aJ, bJ = [Fraction(1)], [Fraction(0)]
        for k in range(6):
            am1 = aJ[k - 1] if k >= 1 else 0; bm1 = bJ[k - 1] if k >= 1 else 0
            am2 = aJ[k - 2] if k >= 2 else 0; bm2 = bJ[k - 2] if k >= 2 else 0
            am3 = aJ[k - 3] if k >= 3 else 0; bm3 = bJ[k - 3] if k >= 3 else 0
            bhat = t * xi * tau if k == 0 else (-2 * t if k == 1 else (Fraction(4) if k == 2 else 0))
            an = (2 * (2 * k + 1) * (xi - t * th) * aJ[k] + 4 * k * (t * xi * tau + t * t * k * k) * am1 - 4 * t * k * (k - 1) * (2 * k - 1) * am2 + 4 * k * (k - 1) * (k - 2) * am3) / (k + 1)
            bn = (2 * (2 * k + 1) * (xi - t * th) * bJ[k] + 4 * k * (t * xi * tau + t * t * k * k) * bm1 - 4 * t * k * (k - 1) * (2 * k - 1) * bm2 + 4 * k * (k - 1) * (k - 2) * bm3 + bhat) / (k + 1)
            aJ.append(an); bJ.append(bn)
            assert an + bn * fh == J[k + 1] * (sqB ** (k + 1))
        E_dir = ((lam - x * x) * f12 + B * w - 2 * m * w * sum(J)) * t
        w_s = 1 - xi * t; m_s = Fraction(1, 2) - xi * t; t2 = t * t; mw2 = 2 * m_s * w_s
        c1 = (th + 2 * xi * xi - 32 * t2) / 3
        c2 = -xi / 3 + (10 * th / 3 - 2 * xi * xi) * t
        c3_t = 3 * xi - 2 * xi * xi * t
        d0 = xi - th * t
        c12_t = 2 * d0 * xi * (tau / 3 + th) - Fraction(32, 3) * t * aJ[1] + (10 * th / 3 - 2 * xi * xi) * (6 * d0 * d0) + c2 * 2 * (tau * xi + t)
        A_E = t * (6 + c12_t + c3_t * aJ[3] - mw2 * (aJ[4] + t * aJ[5] + t2 * aJ[6]))
        b1_t = tau * xi; b2_t = 3 * d0 * b1_t - 1
        B_E = Fraction(-1, 3) + t * (c1 * b1_t + c2 * b2_t + c3_t * bJ[3] - mw2 * (bJ[4] + t * bJ[5] + t2 * bJ[6]))
        assert A_E + B_E * fh == E_dir
        for kap, tc in [(Fraction(7, 5), Fraction(1, 20)), (Fraction(3, 1), Fraction(1, 10))]:
            A0 = -x + B * tc - B * tc * tc / 2
            lhs = ((A0 - B * (kap - 1) * tc * tc / 2) ** 2) / (1 - kap * tc) - (A0 ** 2) / (1 - tc) - (kap - 1) * (tc * (A0 ** 2) / ((1 - tc) ** 2) - B * tc * tc * A0 / (1 - tc))
            rhs = ((kap - 1) ** 2) * (tc ** 2) * ((-x + B * tc / 2) ** 2) / (((1 - tc) ** 2) * (1 - kap * tc))
            assert lhs == rhs

    print(f"  PASS Section 1 ({time.perf_counter() - t0:.2f}s)")


# ===========================================================================
# Section 2: Disk Crossings (disk_crossings.json.gz)
# ===========================================================================

def verify_section2_crossings() -> Dict:
    t0 = time.perf_counter()
    print("[Section 2] Verifying certificates/disk_crossings.json.gz (m = 0..25)...")
    with gzip.open(os.path.join(CERT_DIR, "disk_crossings.json.gz"), "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    crossings = data["crossings"]
    assert len(crossings) == 26
    for idx, rec in enumerate(crossings):
        m = int(rec["m"])
        assert m == idx
        bL = Fraction(rec["B_lo_frac"]); bR = Fraction(rec["B_hi_frac"])
        assert bL < bR
        dps = int(rec["dps"])
        ctx.dps = dps
        # Verify strict sign change of lam_m - lam_{m+1}
        assert certify_sector_eig_pt(bL, m, dps=dps) < certify_sector_eig_pt(bL, m + 1, dps=dps)
        assert certify_sector_eig_pt(bR, m, dps=dps) > certify_sector_eig_pt(bR, m + 1, dps=dps)
        # Verify Saint-James crossing relation lam == x*(x - 1) inside Arb ball
        lam_m = enclose_sector_fh(bL, bR, m, dps=dps)
        lam_m1 = enclose_sector_fh(bL, bR, m + 1, dps=dps)
        assert lam_m.overlaps(lam_m1)
        B_b = box_ball(bL, bR)
        x_b = B_b / arb(2) - arb(m)
        assert (lam_m.union(lam_m1) - x_b * (x_b - arb(1))).contains(arb(0))
    print(f"  PASS Section 2: 26 crossings verified ({time.perf_counter() - t0:.2f}s)")
    return data


# ===========================================================================
# Section 3: Theorem 1 (thm1_local_ellipses.json.gz)
# ===========================================================================

def _verify_rational_poly_upper(m: int, coeffs: List[Fraction], B_L: Fraction, B_R: Fraction, theta: Fraction) -> None:
    def beta_f(a: int, b: int) -> Fraction:
        return Fraction(math.factorial(a - 1) * math.factorial(b - 1), math.factorial(a + b - 1))
    M_ex = K_ex = P_ex = Fraction(0)
    for j in range(len(coeffs)):
        for k in range(len(coeffs)):
            cjk = coeffs[j] * coeffs[k]
            M_ex += cjk * Fraction(1, 2) * beta_f(m + 1, j + k + 1)
            kv = 2 * m * m * beta_f(m, j + k + 1)
            if j + k > 0: kv -= 2 * m * (j + k) * beta_f(m + 1, j + k)
            if j + k > 1: kv += 4 * j * k * beta_f(m + 2, j + k - 1)
            K_ex += cjk * Fraction(1, 2) * kv
            P_ex += cjk * Fraction(1, 8) * beta_f(m + 2, j + k + 1)
    assert M_ex > 0 and K_ex > 0
    # Convexity of B -> K_ex/(B*M_ex) - m + (P_ex/M_ex)*B on [B_L, B_R]: check both endpoints!
    for Be in (B_L, B_R):
        rq_over_B = (K_ex - m * Be * M_ex + Be * Be * P_ex) / (Be * M_ex)
        assert rq_over_B < theta, f"Poly trial failed at m={m}, B={float(Be)}: {float(rq_over_B)} >= {float(theta)}"


def verify_section3_theorem1() -> None:
    t0 = time.perf_counter()
    print("[Section 3] Verifying certificates/thm1_local_ellipses.json.gz...")
    with gzip.open(os.path.join(CERT_DIR, "thm1_local_ellipses.json.gz"), "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    # 3.1 Two m=1 window polynomials (< 101/200)
    m1_polys = data["m1_window_polys"]
    assert [(int(p["m"]), Fraction(p["B_L"]), Fraction(p["B_R"]), Fraction(p["theta"])) for p in m1_polys] == [
        (1, Fraction(94, 25), Fraction(34, 5), Fraction(101, 200)),
        (2, Fraction(164, 25), Fraction(443, 50), Fraction(101, 200)),
    ]
    for p in m1_polys:
        _verify_rational_poly_upper(
            int(p["m"]), [Fraction(c) for c in p["coeffs"]],
            Fraction(p["B_L"]), Fraction(p["B_R"]), Fraction(p["theta"])
        )
    # 3.2 The 15 polynomials extend the constant trial's bound on (0, 24/5) to (0, 42.2].
    polys = data["self_contained_35_polys"]
    assert len(polys) == 15
    covered_to = Fraction(24, 5)  # m=0 constant trial gives B^2/8 < (3/5) B on (0, 4.8)
    for p in polys:
        bL, bR = Fraction(p["B_L"]), Fraction(p["B_R"])
        assert 0 < bL < covered_to < bR and int(p["m"]) >= 1
        _verify_rational_poly_upper(int(p["m"]), [Fraction(c) for c in p["coeffs"]], bL, bR, Fraction(3, 5))
        if bR > covered_to:
            covered_to = bR
    assert covered_to == Fraction(211, 5)  # overlaps the [40, +inf) bound

    # 3.3 Pinpoint vortex-entry softening jump & strict local-maximum bracket
    vs = data["vortex_entry_softening"]
    ctx.dps = 60
    b01L, b01R = Fraction(vs["B01_lo_frac"]), Fraction(vs["B01_hi_frac"])
    assert certify_sector_eig_pt(b01L, 0, dps=60) < certify_sector_eig_pt(b01L, 1, dps=60)
    assert certify_sector_eig_pt(b01R, 0, dps=60) > certify_sector_eig_pt(b01R, 1, dps=60)
    B01_b = box_ball(b01L, b01R)
    l01_b = enclose_sector_fh(b01L, b01R, 0, dps=60).union(enclose_sector_fh(b01L, b01R, 1, dps=60))
    s2_m0, _, _ = S2_mobius_arb(B01_b, 0, l01_b)
    s2_m1, _, _ = S2_mobius_arb(B01_b, 1, l01_b)
    jump_ratio = s2_m0 / s2_m1
    assert jump_ratio > arb(3039) / arb(100) and jump_ratio < arb(3040) / arb(100)

    B_pk = Fraction(vs["B_peak_frac"])
    eps_pk = Fraction(vs["local_max_bracket_eps"])
    lp_c = certify_sector_eig_pt(B_pk, 1, dps=60)
    lp_l = certify_sector_eig_pt(B_pk - eps_pk, 1, dps=60)
    lp_r = certify_sector_eig_pt(B_pk + eps_pk, 1, dps=60)
    s2_pk_c, _, _ = S2_mobius_arb(f2a(B_pk), 1, lp_c)
    s2_pk_l, _, _ = S2_mobius_arb(f2a(B_pk - eps_pk), 1, lp_l)
    s2_pk_r, _, _ = S2_mobius_arb(f2a(B_pk + eps_pk), 1, lp_r)
    assert s2_pk_l < s2_pk_c and s2_pk_r < s2_pk_c and s2_pk_c < arb(0)
    assert (s2_m0 / s2_pk_c) > arb(3522) / arb(100)
    print(f"  PASS Section 3: 15 polys cover (0, {float(covered_to):.2f}], jump={float(jump_ratio.mid()):.5f}x, local peak bracket verified ({time.perf_counter() - t0:.2f}s)")


# ===========================================================================
# Section 4: Theorem 2 Core [1/2, 40] (thm2_local_all_k_core.json.gz)
# ===========================================================================

def _solve_linear_pure(A: List[List[float]], b: List[float]) -> Optional[List[float]]:
    """Tiny pure-Python Gaussian elimination with partial pivoting (zero numpy/scipy)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-18:
            return None
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        for r in range(col + 1, n):
            fac = M[r][col] / diag
            if fac != 0.0:
                for c in range(col, n + 1):
                    M[r][c] -= fac * M[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / M[r][r]
    return x


def _poly_dtn_upper_arb(ell: int, B_L: Fraction, B_R: Fraction, lam_lo: arb, B_mid_f: float, lam_mid_f: float, deg: int, dps: int) -> arb:
    """Pure-Python + Arb variational upper bound on D_ell(lam; B) over [B_L, B_R] (convex in B, decreasing in lam)."""
    n = deg + 1
    a = abs(ell)
    Q = [[0.0] * (n + 1) for _ in range(n + 1)]
    diag_max = 1.0
    for i in range(n):
        p = a + 2 * i
        for j in range(n):
            q = a + 2 * j
            s = p + q
            t_ij = 0.0 if s == 0 else (p * q + a * a) / float(s)
            m_ij = 1.0 / float(s + 2)
            r_ij = 1.0 / float(s + 4)
            v = t_ij - (B_mid_f * ell + lam_mid_f) * m_ij + (0.25 * B_mid_f * B_mid_f) * r_ij
            Q[i][j] = v
            if i == j and abs(v) > diag_max:
                diag_max = abs(v)
        Q[i][n] = 1.0
        Q[n][i] = 1.0
    reg = 1e-13 * diag_max
    for i in range(n):
        Q[i][i] += reg
    rhs = [0.0] * n + [1.0]
    sol = _solve_linear_pure(Q, rhs)
    if sol is None or not all(math.isfinite(v) for v in sol[:n]):
        c_f = [1.0] + [0.0] * (n - 1)
    else:
        c_f = sol[:n]
    DEN = 1000000
    c_rat = [Fraction(0)] * n
    s_rest = Fraction(0)
    for j in range(1, n):
        c_rat[j] = Fraction(int(round(c_f[j] * DEN)), DEN)
        s_rest += c_rat[j]
    c_rat[0] = Fraction(1) - s_rest
    assert sum(c_rat) == Fraction(1)
    old = ctx.dps; ctx.dps = dps
    try:
        c_arb = [f2a(fr) for fr in c_rat]
        A0 = AM = AR = arb(0)
        for i in range(n):
            ci = c_arb[i]
            if ci == arb(0): continue
            p = a + 2 * i
            for j in range(n):
                cj = c_arb[j]
                if cj == arb(0): continue
                cij = ci * cj
                s = p + a + 2 * j
                if s > 0:
                    A0 = A0 + cij * arb(p * (a + 2 * j) + a * a) / arb(s)
                AM = AM + cij / arb(s + 2)
                AR = AR + cij / arb(s + 4)
        assert AM > arb(0) and AR > arb(0)
        aL, aR = f2a(B_L), f2a(B_R)
        vL = A0 - lam_lo * AM - aL * arb(ell) * AM + (aL * aL) * AR / arb(4)
        vR = A0 - lam_lo * AM - aR * arb(ell) * AM + (aR * aR) * AR / arb(4)
        uL, uR = vL.upper(), vR.upper()
        return uL if uL >= uR else uR
    finally:
        ctx.dps = old


def _verify_Sk_neg_interval(bL: Fraction, bR: Fraction, B_ball: arb, lam_b: arb, m: int, k: int, dps: int) -> arb:
    """Verify S_k(B, m) < 0 on [bL, bR] via exact Mobius recursion, falling back to variational polynomial DtN upper bound."""
    x = B_ball / arb(2) - arb(m)
    w = B_ball / arb(2) + arb(m)
    v0 = -x
    np2 = ((v0 + arb(k)) * v0 - lam_b) ** 2
    nm2 = ((v0 - arb(k)) * v0 - lam_b) ** 2
    np2_lo = arb(0) if np2.lower() < arb(0) else np2.lower()
    nm2_lo = arb(0) if nm2.lower() < arb(0) else nm2.lower()
    geom_hi = (x * w).upper()

    # Fast path: exact Mobius recursion starting from D_m = 0
    Dp = arb(0); Dm = arb(0); ok_mob = True
    for i in range(k):
        wp = w + arb(i); vp = arb(i) - x
        den_p = wp - Dp
        wm = w - arb(i); vm = arb(-i) - x
        den_m = wm + Dm
        if not (den_p > arb(0) and den_m > arb(0)):
            ok_mob = False; break
        Dp = ((wp + arb(1)) * Dp + lam_b - vp * (vp + arb(1))) / den_p
        Dm = ((wm - arb(1)) * Dm + vm * (vm - arb(1)) - lam_b) / den_m
    if ok_mob and Dp > arb(0) and Dm > arb(0):
        sk = geom_hi - np2_lo / (arb(2) * Dp.upper()) - nm2_lo / (arb(2) * Dm.upper())
        if sk < arb(0) and sk.is_finite():
            return sk

    # Variational polynomial DtN upper bound (zero interval wrapping in B!)
    lam_lo = lam_b.lower()
    B_mid_f = 0.5 * (float(bL) + float(bR))
    lam_mid_f = float(lam_b.mid())
    for d_try in (5, 7):
        Up = _poly_dtn_upper_arb(m + k, bL, bR, lam_lo, B_mid_f, lam_mid_f, d_try, dps)
        Um = _poly_dtn_upper_arb(m - k, bL, bR, lam_lo, B_mid_f, lam_mid_f, d_try, dps)
        if Up > arb(0) and Um > arb(0):
            sk_ub = geom_hi - np2_lo / (arb(2) * Up) - nm2_lo / (arb(2) * Um)
            if sk_ub < arb(0) and sk_ub.is_finite():
                return sk_ub
    raise AssertionError(f"S_k not negative at [{float(bL)}, {float(bR)}], m={m}, k={k}")


def verify_section4_theorem2_core() -> None:
    t0 = time.perf_counter()
    print("[Section 4] Verifying certificates/thm2_local_all_k_core.json.gz ([1/2, 40], all k >= 3; k=2 proved in Section 1)...")
    with gzip.open(os.path.join(CERT_DIR, "thm2_local_all_k_core.json.gz"), "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    ivs = data["intervals"]
    assert Fraction(ivs[0]["B_L_frac"]) == Fraction(1, 2)
    assert Fraction(ivs[-1]["B_R_frac"]) == Fraction(40, 1)
    worst_slope = -1e9
    for idx, r in enumerate(ivs):
        bL = Fraction(r["B_L_frac"]); bR = Fraction(r["B_R_frac"])
        if idx > 0:
            assert bL == Fraction(ivs[idx - 1]["B_R_frac"])
        active = [int(m) for m in r["active"]]
        assert 0 < bL < bR and 1 <= len(active) <= 2
        assert active == list(range(min(active), max(active) + 1)) and 0 <= min(active) <= max(active) < bL / 2
        dps = int(r["dps"])
        ctx.dps = dps
        B_ball = box_ball(bL, bR)
        aL = f2a(bL); aR = f2a(bR)
        lam_hi_all = arb(0)
        eigs = {}
        for m in active:
            eb = enclose_sector_fh(bL, bR, m, dps=dps)
            eigs[m] = eb
            if eb.upper() > lam_hi_all: lam_hi_all = eb.upper()
        assert exclude_inactive_sectors(bL, bR, active, lam_hi_all, dps=dps)
        for m in active:
            lam_b = eigs[m]
            # Tail k >= K_tail
            K_tail = int(r["K_tail"][str(m)])
            assert K_tail >= max(m, 3)
            aK = arb(K_tail)
            xL = aL / arb(2) - arb(m); xH = aR / arb(2) - arb(m); wH = aR / arb(2) + arb(m)
            assert xL > arb(0)
            Cp = arb(m) - aL * arb(m + K_tail) / arb(2 * (m + K_tail + 1)) + (aR * aR) / arb(8 * (m + K_tail + 2))
            Cm = xH + (aR * aR) / arb(8 * (K_tail - m + 2))
            assert aK + Cp > arb(0) and (Cp + arb(2)) * aK + Cp > arb(0)
            assert aK + Cm > arb(0) and (Cm + arb(2)) * aK + Cm > arb(0)
            sl = (xH * wH) / aK - (xL * xL) * ((aK - arb(1)) ** 2) / (arb(2) * aK * (aK + Cp)) - (xL * xL) * ((aK - arb(1)) ** 2) / (arb(2) * aK * (aK + Cm))
            assert sl < arb(0)
            worst_slope = max(worst_slope, float(sl.upper()))
            # Finite k in [3, K_tail - 1]
            for k in range(3, K_tail):
                sk = _verify_Sk_neg_interval(bL, bR, B_ball, lam_b, m, k, dps)
                worst_slope = max(worst_slope, float((sk / arb(k)).upper()))
    print(f"  PASS Section 4: {len(ivs)} leaves verified, max S_k/k <= {worst_slope:.6e} ({time.perf_counter() - t0:.2f}s)")


# ===========================================================================
# Section 5: Theorem 2 Tail [40, +inf) (Kummer-free!)
# ===========================================================================

def verify_section5_theorem2_tail() -> None:
    t0 = time.perf_counter()
    print("[Section 5] Higher Fourier modes ([40, +inf), all k >= 3, Kummer-free)...")
    ctx.dps = 55
    # Disk upper & lower bounds (exact Fraction preconditions)
    ub_144_inf = verify_gaussian4_upper(144, Fraction(0), Fraction(1, 12), Fraction(594, 1000))
    assert (arb(1) / arb(10) + (arb(1) / arb(100) + arb(4) * arb(597) / arb(1000)).sqrt()) / arb(2) < arb(83) / arb(100)
    lb_100 = verify_rational_riccati_lower(100, Fraction(133, 100), Fraction(74, 100), Fraction(15, 100), Fraction(27, 10), Fraction(83, 100), Fraction(54, 100), Fraction(1, 5))
    assert (arb(159) / arb(1000) + ((arb(159) / arb(1000)) ** 2 + arb(4) * arb(64) / arb(100)).sqrt()) / arb(2) < arb(89) / arb(100)
    lb_40 = verify_rational_riccati_lower(40, Fraction(27, 20), Fraction(81, 100), Fraction(9, 50), Fraction(5, 2), Fraction(89, 100), Fraction(5179, 10000), Fraction(317, 1000))
    assert arb(1) / ((arb(-1) + arb(217).sqrt()) / arb(2)) < arb(146) / arb(1000)

    # 5.1-5.3 Picard super-solution, Riccati Euler-Maclaurin, and monomial tail on B >= 100
    c2_a, c3_a = arb(23) / arb(20), arb(11) / arb(500)
    eps_max = Fraction(146, 1000)
    B_min_100 = 100
    bands = [(Fraction(540, 1000), Fraction(570, 1000), Fraction(155, 100)), (Fraction(570, 1000), Fraction(597, 1000), Fraction(142, 100))]
    assert arb(1) / (arb(1) - arb(2) * (arb(83) / arb(917)) / arb(92)) < c2_a

    def below_Bmin(eL: Fraction, thL: Fraction, tR: Fraction) -> bool:
        return eL > 0 and (1 + tR * eL) < B_min_100 * thL * eL * eL

    def PR_h(s: arb, q: arb, tau: arb) -> arb:
        q2 = q * q
        return (arb(1) - q2) * (
            (arb(3) - arb(2) * q2) / arb(15) + tau * q / arb(2) + tau * tau * q2 / arb(3)
            - s * (arb(2) - arb(5) * q2) / arb(18) - s * tau * q * (arb(2) - arb(3) * q2) / arb(15)
            + s * s * (arb(5) - arb(23) * q2 + arb(12) * q2 * q2) / arb(315)
        )

    b_sup = [0]; b_ric = [0]; b_mon = [0]; b_mob = [0]; b_m40 = [0]

    def rec_sup(sL, sR, qL, qR, thL, thR, tL, tR, depth):
        if sL * qL > eps_max or below_Bmin(sL * qL, thL, tR): return
        s, q, th, tau = box_ball(sL, sR), box_ball(qL, qR), box_ball(thL, thR), box_ball(tL, tR)
        eps = box_ball(sL * qL, min(sR * qR, eps_max))
        rho = th / (arb(1) + (tau - th) * eps)
        A_xj = arb(2) - s + (arb(1) + tau - s) * q
        Sh = arb(1) + tau * q - s * (arb(1) - q * q) / arb(3)
        Shn = Sh + q * A_xj
        if A_xj > arb(0) and Sh > arb(0) and Shn > arb(0):
            r2s3 = (rho * rho) * (s ** 3)
            rt = c2_a * r2s3 * PR_h(s, q, tau) + c3_a * (r2s3 * r2s3)
            Uj = (Sh + rt) * (rho * rho) * (s * s) * eps
            if Uj < arb(1) / arb(2):
                d8 = arb(8) + q * (arb(28) + q * (arb(56) + q * (arb(70) + q * (arb(56) + q * (arb(28) + q * (arb(8) + q))))))
                omU = arb(1) - Uj
                if (c2_a * omU - arb(1)) * Sh * Shn + c3_a * omU * r2s3 * d8 - rt * (Sh + Shn + rt) > arb(0):
                    b_sup[0] += 1; return
        assert depth < 24
        dim = max([(float(sR - sL) / 0.8, 0), (float(qR - qL) / 0.4, 1), (float(thR - thL) / 0.05, 2), (float(tR - tL) / 2.2, 3)])[1]
        if dim == 0: m = (sL + sR) / 2; rec_sup(sL, m, qL, qR, thL, thR, tL, tR, depth + 1); rec_sup(m, sR, qL, qR, thL, thR, tL, tR, depth + 1)
        elif dim == 1: m = (qL + qR) / 2; rec_sup(sL, sR, qL, m, thL, thR, tL, tR, depth + 1); rec_sup(sL, sR, m, qR, thL, thR, tL, tR, depth + 1)
        elif dim == 2: m = (thL + thR) / 2; rec_sup(sL, sR, qL, qR, thL, m, tL, tR, depth + 1); rec_sup(sL, sR, qL, qR, m, thR, tL, tR, depth + 1)
        else: m = (tL + tR) / 2; rec_sup(sL, sR, qL, qR, thL, thR, tL, m, depth + 1); rec_sup(sL, sR, qL, qR, thL, thR, m, tR, depth + 1)

    def rec_ric(sL, sR, qL, qR, thL, thR, tL, tR, depth):
        if sL * qL > eps_max or below_Bmin(sL * qL, thL, tR): return
        s, q, th, tau = box_ball(sL, sR), box_ball(qL, qR), box_ball(thL, thR), box_ball(tL, tR)
        eps = box_ball(sL * qL, min(sR * qR, eps_max))
        rho = th / (arb(1) + (tau - th) * eps); v = rho * eps; usq = rho * s * eps
        if usq < arb(1) / arb(2):
            r2 = rho * rho; cF = rho * q * (arb(1) - q * q) / arb(3)
            Fpr = (arb(1) + v) * rho * s * (q ** 3) / (arb(6) * (arb(1) + usq)) - arb(2) * (arb(1) + v) * rho * s * q / arb(3) - arb(2) * (arb(1) + usq) * (arb(1) + v) * rho * s * q * (arb(-1) / arb(4) + usq / arb(5)) - (arb(1) + usq) * (c2_a * r2 * s * PR_h(s, q, tau) + c3_a * (r2 * r2) * (s ** 4))
            Fmr = -(arb(1) + v) * rho * s * (q ** 3) / (arb(6) * (arb(1) - usq)) + arb(2) * (arb(1) + v) * rho * s * q / arb(3) + arb(2) * (arb(1) - usq) * (arb(1) + v) * rho * s * q * (arb(-1) / arb(4) - usq / arb(5)) + (arb(1) + v) * r2 * (s ** 3) * (q ** 6) / (arb(3) * ((arb(1) - usq) ** 4))
            c3t = (arb(1) - q * q) / arb(3)
            ep, em = c3t + s * (cF + Fpr), c3t + s * (cF + Fmr)
            A, Bs = arb(1) + tau * q, arb(1) - tau * q
            Dp, Dm = A - s * ep, Bs + s * em
            if Dp > arb(0) and Dm > arb(0) and (A * Bs * (Fmr - Fpr) - arb(2) * ep * em) < arb(0):
                b_ric[0] += 1; return
        assert depth < 24
        dim = max([(float(sR - sL) / 0.8, 0), (float(qR - qL) / 0.34, 1), (float(thR - thL) / 0.05, 2), (float(tR - tL) / 2.2, 3)])[1]
        if dim == 0: m = (sL + sR) / 2; rec_ric(sL, m, qL, qR, thL, thR, tL, tR, depth + 1); rec_ric(m, sR, qL, qR, thL, thR, tL, tR, depth + 1)
        elif dim == 1: m = (qL + qR) / 2; rec_ric(sL, sR, qL, m, thL, thR, tL, tR, depth + 1); rec_ric(sL, sR, m, qR, thL, thR, tL, tR, depth + 1)
        elif dim == 2: m = (thL + thR) / 2; rec_ric(sL, sR, qL, qR, thL, m, tL, tR, depth + 1); rec_ric(sL, sR, qL, qR, m, thR, tL, tR, depth + 1)
        else: m = (tL + tR) / 2; rec_ric(sL, sR, qL, qR, thL, thR, tL, m, depth + 1); rec_ric(sL, sR, qL, qR, thL, thR, m, tR, depth + 1)

    cp_a = arb(21) / arb(20); cm_a = arb(7) / arb(10)
    def rec_mon(uL, uR, eL, eR, thL, thR, tL, tR, depth):
        if below_Bmin(eL, thL, tR): return
        u, eps, th, tau = box_ball(uL, uR), box_ball(eL, eR), box_ball(thL, thR), box_ball(tL, tR)
        q = u * eps
        ls = arb(1) + tau * eps; gam = ls / th; ws = gam - eps
        vp = arb(1) - u; vm = -(arb(1) + u)
        Up = cp_a / arb(2) + (vp * vp - ls * u * u) / (arb(2) * cp_a) + (gam * u * u * vp + ls * (u ** 3) * eps) / (arb(2) * cp_a * (cp_a + q)) + (gam * gam) * (u ** 4) / (arb(4) * cp_a * (cp_a + q) * (cp_a + arb(2) * q))
        Um = cm_a / arb(2) + (vm * vm - ls * u * u) / (arb(2) * cm_a) + (gam * u * u * vm + ls * (u ** 3) * eps) / (arb(2) * cm_a * (cm_a + q)) + (gam * gam) * (u ** 4) / (arb(4) * cm_a * (cm_a + q) * (cm_a + arb(2) * q))
        if Up > arb(0) and Um > arb(0) and ws * u - ((arb(1) + tau * q) ** 2) / (arb(2) * Up) - ((arb(1) - tau * q) ** 2) / (arb(2) * Um) < arb(0):
            b_mon[0] += 1; return
        assert depth < 24
        dim = max([(float(uR - uL) / 0.35, 0), (float(eR - eL) / float(eps_max), 1), (float(thR - thL) / 0.05, 2), (float(tR - tL) / 2.2, 3)])[1]
        if dim == 0: m = (uL + uR) / 2; rec_mon(uL, m, eL, eR, thL, thR, tL, tR, depth + 1); rec_mon(m, uR, eL, eR, thL, thR, tL, tR, depth + 1)
        elif dim == 1: m = (eL + eR) / 2; rec_mon(uL, uR, eL, m, thL, thR, tL, tR, depth + 1); rec_mon(uL, uR, m, eR, thL, thR, tL, tR, depth + 1)
        elif dim == 2: m = (thL + thR) / 2; rec_mon(uL, uR, eL, eR, thL, m, tL, tR, depth + 1); rec_mon(uL, uR, eL, eR, m, thR, tL, tR, depth + 1)
        else: m = (tL + tR) / 2; rec_mon(uL, uR, eL, eR, thL, thR, tL, m, depth + 1); rec_mon(uL, uR, eL, eR, thL, thR, m, tR, depth + 1)

    for thL_b, thR_b, s_cut_b in bands:
        rec_sup(Fraction(0), s_cut_b, Fraction(0), Fraction(1, 2), thL_b, thR_b, Fraction(-1), Fraction(1), 0)
        rec_ric(Fraction(0), s_cut_b, Fraction(0), Fraction(1, 3), thL_b, thR_b, Fraction(-1), Fraction(1), 0)
        rec_mon(Fraction(0), Fraction(1) / s_cut_b, Fraction(0), eps_max, thL_b, thR_b, Fraction(-1), Fraction(1), 0)

    # 5.4 [40, 100] Kummer-free scale-free Mobius + monomial bridge
    thL40, thR40 = Fraction(51, 100), Fraction(64, 100)
    for BL, BR, K_cut in [(Fraction(40), Fraction(65), 12), (Fraction(65), Fraction(100), 15)]:
        def rec_mob(bL, bR, thL, thR, tL, tR, k, depth):
            B, th, tau = box_ball(bL, bR), box_ball(thL, thR), box_ball(tL, tR)
            x = (-tau + (tau * tau + arb(4) * th * B).sqrt()) / arb(2); w = B - x
            iw, ix = arb(1) / w, arb(1) / x; xw2 = x * iw * iw
            Yp = arb(0); Ym = arb(0); ok = True
            for i in range(k):
                dp = arb(1) + arb(i) * iw - xw2 * Yp
                dm = arb(1) - arb(i) * iw + xw2 * Ym
                if not (dp > arb(0) and dm > arb(0)): ok = False; break
                Yp = ((arb(1) + arb(i + 1) * iw) * Yp + (arb(2 * i + 1) + tau) - arb(i * (i + 1)) * ix) / dp
                Ym = ((arb(1) - arb(i + 1) * iw) * Ym + (arb(2 * i + 1) - tau) + arb(i * (i + 1)) * ix) / dm
            if ok and Yp > arb(0) and Ym > arb(0) and arb(1) - ((arb(k) + tau) ** 2) / (arb(2) * Yp) - ((arb(k) - tau) ** 2) / (arb(2) * Ym) < arb(0):
                b_mob[0] += 1; return
            assert depth < 26
            dim = max([(float(bR - bL) / float(BR - BL), 0), (float(thR - thL) / 0.13, 1), (float(tR - tL) / 2.0, 2)])[1]
            if dim == 0: m = (bL + bR) / 2; rec_mob(bL, m, thL, thR, tL, tR, k, depth + 1); rec_mob(m, bR, thL, thR, tL, tR, k, depth + 1)
            elif dim == 1: m = (thL + thR) / 2; rec_mob(bL, bR, thL, m, tL, tR, k, depth + 1); rec_mob(bL, bR, m, thR, tL, tR, k, depth + 1)
            else: m = (tL + tR) / 2; rec_mob(bL, bR, thL, thR, tL, m, k, depth + 1); rec_mob(bL, bR, thL, thR, m, tR, k, depth + 1)
        for k in range(3, K_cut):
            rec_mob(BL, BR, thL40, thR40, Fraction(-1), Fraction(1), k, 0)

        def rec_m40(bL, bR, qL, qR, thL, thR, tL, tR, depth):
            B, q, th, tau = box_ball(bL, bR), box_ball(qL, qR), box_ball(thL, thR), box_ball(tL, tR)
            x = (-tau + (tau * tau + arb(4) * th * B).sqrt()) / arb(2)
            eps, u = arb(1) / x, x * q; ls = arb(1) + tau * eps; gam = ls / th; ws = gam - eps
            vp, vm = arb(1) - u, -(arb(1) + u)
            Up = cp_a / arb(2) + (vp * vp - ls * u * u) / (arb(2) * cp_a) + (gam * u * u * vp + ls * (u ** 3) * eps) / (arb(2) * cp_a * (cp_a + q)) + (gam * gam) * (u ** 4) / (arb(4) * cp_a * (cp_a + q) * (cp_a + arb(2) * q))
            Um = cm_a / arb(2) + (vm * vm - ls * u * u) / (arb(2) * cm_a) + (gam * u * u * vm + ls * (u ** 3) * eps) / (arb(2) * cm_a * (cm_a + q)) + (gam * gam) * (u ** 4) / (arb(4) * cm_a * (cm_a + q) * (cm_a + arb(2) * q))
            if Up > arb(0) and Um > arb(0) and ws * u - ((arb(1) + tau * q) ** 2) / (arb(2) * Up) - ((arb(1) - tau * q) ** 2) / (arb(2) * Um) < arb(0):
                b_m40[0] += 1; return
            assert depth < 22
            dim = max([(float(bR - bL) / float(BR - BL), 0), (float(qR - qL) * K_cut, 1), (float(thR - thL) / 0.13, 2), (float(tR - tL) / 2.0, 3)])[1]
            if dim == 0: m = (bL + bR) / 2; rec_m40(bL, m, qL, qR, thL, thR, tL, tR, depth + 1); rec_m40(m, bR, qL, qR, thL, thR, tL, tR, depth + 1)
            elif dim == 1: m = (qL + qR) / 2; rec_m40(bL, bR, qL, m, thL, thR, tL, tR, depth + 1); rec_m40(bL, bR, m, qR, thL, thR, tL, tR, depth + 1)
            elif dim == 2: m = (thL + thR) / 2; rec_m40(bL, bR, qL, qR, thL, m, tL, tR, depth + 1); rec_m40(bL, bR, qL, qR, m, thR, tL, tR, depth + 1)
            else: m = (tL + tR) / 2; rec_m40(bL, bR, qL, qR, thL, thR, tL, m, depth + 1); rec_m40(bL, bR, qL, qR, thL, thR, m, tR, depth + 1)
        rec_m40(BL, BR, Fraction(0), Fraction(1, K_cut), thL40, thR40, Fraction(-1), Fraction(1), 0)

    print(f"  PASS Section 5: Kummer-free [40, +inf) verified (pic={b_sup[0]}, ric={b_ric[0]}, mon={b_mon[0]}, br={b_mob[0]}+{b_m40[0]}, {time.perf_counter() - t0:.2f}s)")


# ===========================================================================
# Section 6: Theorem 3 at moderate fields (thm3_global_core_40.json.gz)
# ===========================================================================

def _exact_7scalars_jacobi_arb(sectors_ser: List, qden: int, dps: int) -> Tuple[arb, ...]:
    old = ctx.dps; ctx.dps = dps
    try:
        qden_a = arb(qden)
        polys: Dict[int, Dict[int, arb]] = {}
        for ell, clist in sectors_ser:
            ell = int(ell); al = abs(ell)
            p: Dict[int, arb] = {}
            for j, ci in enumerate(clist):
                if ci == 0: continue
                ca = arb(int(ci)) / qden_a
                for k in range(j + 1):
                    w_int = ((-1) ** (j - k)) * math.comb(j + al, j - k) * math.comb(j + al + k, k)
                    deg = al + 2 * k
                    p[deg] = p.get(deg, arb(0)) + ca * arb(w_int)
            if p:
                polys[ell] = p

        def ip(p1, p2, ep=1):
            tot = arb(0)
            for k1, v1 in p1.items():
                for k2, v2 in p2.items():
                    tot = tot + (v1 * v2) / arb(k1 + k2 + ep + 1)
            return tot

        def dshift(p, sc):
            out = {}
            for k, v in p.items():
                c = k + sc
                if c != 0:
                    assert k - 1 >= 0
                    out[k - 1] = out.get(k - 1, arb(0)) + arb(c) * v
            return out

        m0 = h0 = h1 = h2 = v0 = v1 = v2 = arb(0)
        for ell, g in polys.items():
            gn2 = ip(g, g, 1); m0 = m0 + gn2
            gp = dshift(g, 0); h0 = h0 + ip(gp, gp, 1)
            if ell != 0: h0 = h0 + arb(ell * ell) * ip(g, g, -1)
            h1 = h1 + arb(-ell) * gn2
            h2 = h2 + (arb(1) / arb(4)) * ip(g, g, 3)
            if (ell + 2) in polys:
                g2 = polys[ell + 2]
                Ap = dshift(g, -ell); Am = dshift(g2, ell + 2)
                v0 = v0 - ip(Am, Ap, 1)
                v1 = v1 - (arb(1) / arb(2)) * (ip(Am, g, 2) - ip(g2, Ap, 2))
                v2 = v2 + (arb(1) / arb(4)) * ip(g2, g, 3)
        return m0, h0, h1, h2, v0, v1, v2
    finally:
        ctx.dps = old


def verify_section6_theorem3A() -> None:
    t0 = time.perf_counter()
    print("[Section 6] Verifying certificates/thm3_global_core_40.json.gz ((0, 40], all s > 0)...")
    with gzip.open(os.path.join(CERT_DIR, "thm3_global_core_40.json.gz"), "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    ivs = data["regime_II"]["intervals"]
    assert pair_to_frac(ivs[0]["B_range"][0]) == Fraction(1, 2)
    assert pair_to_frac(ivs[-1]["B_range"][1]) == Fraction(40, 1)
    total_z2 = 0
    for idx, iv in enumerate(ivs):
        bL = pair_to_frac(iv["B_range"][0]); bR = pair_to_frac(iv["B_range"][1])
        if idx > 0:
            assert bL == pair_to_frac(ivs[idx - 1]["B_range"][1])
        active = [int(m) for m in iv["active_ms"]]
        assert 0 < bL < bR and 1 <= len(active) <= 2
        assert active == list(range(min(active), max(active) + 1)) and 0 <= min(active) <= max(active) < bL / 2
        assert active == [int(zone["m"]) for zone in iv["zone1"]]
        dps = 45 if float(bR) < 10.0 else (55 if float(bR) < 25.0 else 70)
        ctx.dps = dps
        B_a = box_ball(bL, bR)

        # Active enclosures + inactive exclusion
        eigs = {}
        lam_lo_all = None; lam_hi_all = None; lam_lo_L = None; lam_lo_R = None
        for m in active:
            eb = enclose_sector_fh(bL, bR, m, dps=dps)
            eigs[m] = (eb.lower(), eb.upper())
            lam_lo_all = eb.lower() if lam_lo_all is None else min(lam_lo_all, eb.lower())
            lam_hi_all = eb.upper() if lam_hi_all is None else max(lam_hi_all, eb.upper())
            ptL = certify_sector_eig_pt(bL, m, dps=dps).lower()
            ptR = certify_sector_eig_pt(bR, m, dps=dps).lower()
            lam_lo_L = ptL if lam_lo_L is None else min(lam_lo_L, ptL)
            lam_lo_R = ptR if lam_lo_R is None else min(lam_lo_R, ptR)
        assert exclude_inactive_sectors(bL, bR, active, lam_hi_all, dps=dps)

        # Zone 1: 2x2 Subspace Theorem for EVERY active sector
        s_loc_cert = pair_to_frac(iv["s_loc"])
        assert s_loc_cert > 0
        for z1 in iv["zone1"]:
            m = int(z1["m"])
            lo_m, hi_m = eigs[m]
            lam_m = lo_m.union(hi_m)
            s2_a = S2_poly_arb(B_a, m, lam_m) if m >= 1 else S2_mobius_arb(B_a, m, lam_m)[0]
            assert s2_a < arb(0)
            neg_s2_lo = (-s2_a).lower()
            x_a = B_a / arb(2) - arb(m)
            assert x_a > arb(0) and B_a > hi_m
            fm1_sq_lo = ((B_a - hi_m) / x_a).lower()
            l_p2 = lower_sector_semiconcave(bL, bR, m + 2, dps=dps)
            l_m2 = lower_sector_semiconcave(bL, bR, m - 2, dps=dps)
            d_gap_fr = pair_to_frac(z1["d_gap"])
            gap_lower = (min(l_p2.lower(), l_m2.lower()) - hi_m).lower()
            assert d_gap_fr > 0 and f2a(d_gap_fr) <= gap_lower
            eta = (fm1_sq_lo / arb(8)) * neg_s2_lo
            Q_hi = hi_m / arb(2) + (hi_m * hi_m) / f2a(d_gap_fr)
            den = Q_hi - eta
            if den <= arb(0):
                pass
            else:
                den_ub = den.upper()
                assert den_ub > arb(0)
                c_max = arb(1) + (arb(2) * eta) / den_ub
                assert f2a(s_loc_cert).cosh() < c_max

        # Zone 3: Optimal-gauge constant trial bound B^2/(8 cosh s) < lam_lo_all
        s_asym = pair_to_frac(iv["s_asym"])
        assert s_asym >= 0
        if s_asym == 0:
            assert (f2a(bR) ** 2) / arb(8) < lam_lo_all
        else:
            assert (f2a(bR) ** 2) / (arb(8) * f2a(s_asym).cosh()) < lam_lo_all

        # Zone 2: Contiguous s-tiling of [s_loc_cert, s_asym] + 4-corner chord convexity check
        z2 = iv["zone2_boxes"]
        if s_loc_cert < s_asym:
            assert len(z2) > 0
            assert pair_to_frac(z2[0]["s_range"][0]) <= s_loc_cert
            assert pair_to_frac(z2[-1]["s_range"][1]) >= s_asym
            for j, bx in enumerate(z2):
                sL = pair_to_frac(bx["s_range"][0]); sR = pair_to_frac(bx["s_range"][1])
                assert 0 < sL < sR
                if j > 0:
                    prev_right = pair_to_frac(z2[j - 1]["s_range"][1])
                    assert sL <= prev_right < sR
                dps_box = max(55, dps)
                ctx.dps = dps_box
                m0, h0, h1, h2, v0, v1, v2 = _exact_7scalars_jacobi_arb(bx["sectors"], int(bx["qden"]), dps_box)
                assert m0 > arb(0)
                bL_a, bR_a = f2a(bL), f2a(bR)
                sL_a, sR_a = f2a(sL), f2a(sR)
                s_b = sL_a.union(sR_a)
                c2_lo = ((s_b.cosh() * h2 + s_b.sinh() * v2) / m0 - arb(1) / arb(4)).lower()
                neg_c2_hi = arb(0) if c2_lo >= arb(0) else (-c2_lo)
                quad_pen = neg_c2_hi * ((bR_a - bL_a) ** 2) / arb(4)
                for Be, lam_e in ((bL_a, lam_lo_L), (bR_a, lam_lo_R)):
                    hv = h0 + h1 * Be + h2 * Be * Be
                    vv = v0 + v1 * Be + v2 * Be * Be
                    Pp = (hv + vv) / (arb(2) * m0); Pm = (hv - vv) / (arb(2) * m0)
                    assert Pp >= arb(0) and Pm >= arb(0)
                    for se in (sL_a, sR_a):
                        assert se.exp() * Pp + (-se).exp() * Pm - lam_e + quad_pen < arb(0)
                total_z2 += 1
    print(f"  PASS Section 6: {len(ivs)} B-intervals, {total_z2} Zone-2 boxes verified ({time.perf_counter() - t0:.2f}s)")


# ===========================================================================
# Shared disk bounds, near-disk comparison, normal-strip trials, and tip trials
# ===========================================================================

def _cheb_arb_frac(n_max: int, uL: Fraction, uR: Fraction) -> Tuple[List[arb], List[arb], List[arb]]:
    assert Fraction(-1) <= uL <= uR <= Fraction(1)
    m = f2a((uL + uR) / 2); r = f2a((uR - uL) / 2)
    Tm, dTm, ddTm = [arb(1), m], [arb(0), arb(1)], [arb(0), arb(0)]
    two_m = arb(2) * m
    for _ in range(2, n_max + 1):
        Tm.append(two_m * Tm[-1] - Tm[-2])
        dTm.append(arb(2) * Tm[-2] + two_m * dTm[-1] - dTm[-2])
        ddTm.append(arb(4) * dTm[-2] + two_m * ddTm[-1] - ddTm[-2])
    if uL == uR:
        return Tm, dTm, ddTm
    delta = (-r).union(r); sym_r2 = (-(r * r)).union(r * r)
    T, dT, ddT = [], [], []
    for n in range(n_max + 1):
        n2 = n * n
        c2 = arb(n2 * (n2 - 1)) / arb(6) if n >= 2 else arb(0)
        c3 = arb(n2 * (n2 - 1) * (n2 - 4)) / arb(15) if n >= 3 else arb(0)
        tn = Tm[n] + dTm[n] * delta + c2 * sym_r2
        T.append(max(arb(-1), tn.lower()).union(min(arb(1), tn.upper())))
        dT.append(dTm[n] + ddTm[n] * delta + (c3 / arb(2)) * sym_r2)
        ddT.append(ddTm[n] + c3 * delta)
    return T, dT, ddT


def _verify_cheb3_tier(s_join_fr, c0_int, c1_int, c2_int, DEN, tL_fr, tR_fr, xi_top_fr, target_fr, th_hi_fr) -> arb:
    ctx.dps = 35
    # The active sector range must lie inside the barrier's xi interval.
    tR_a = f2a(tR_fr)
    assert (tR_a + (tR_a * tR_a + arb(4) * f2a(th_hi_fr)).sqrt()) / arb(2) < f2a(xi_top_fr)
    c0_a = [arb(v) / arb(DEN) for v in c0_int]
    c1_a = [arb(v) / arb(DEN) for v in c1_int]
    c2_a = [arb(v) / arb(DEN) for v in c2_int]
    s_join_a = f2a(s_join_fr); xi_scale_fr = Fraction(84, 100)
    sc_s = arb(2) / s_join_a; sc_x = arb(2) / f2a(xi_scale_fr); target = f2a(target_fr)
    assert arb(1) - arb(2) * tR_a * f2a(xi_top_fr) > arb(0)
    assert arb(1) / arb(2) - tR_a * f2a(xi_top_fr) > arb(0)
    assert arb(1) - arb(2) * tR_a * s_join_a > arb(0)
    min_lb = [arb(10)]

    def eval_V(sL, sR, xL, xR, tL, tR, need_grad):
        Ts, dTs, ddTs = _cheb_arb_frac(10, 2 * sL / s_join_fr - 1, 2 * sR / s_join_fr - 1)
        Tx, dTx, _ = _cheb_arb_frac(5, 2 * xL / xi_scale_fr - 1, 2 * xR / xi_scale_fr - 1)
        s_b, xi_b, t_b = box_ball(sL, sR), box_ball(xL, xR), box_ball(tL, tR); t2 = t_b * t_b
        P0 = P0_s = P0_ss = P0_x = P0_sx = arb(0); k = 0
        for i in range(11):
            ti, dti, ddti = Ts[i], dTs[i] * sc_s, ddTs[i] * sc_s * sc_s
            r0 = rx = arb(0)
            for j in range(6):
                c = c0_a[k]; k += 1; r0 = r0 + c * Tx[j]
                if need_grad: rx = rx + c * dTx[j] * sc_x
            P0 += ti * r0; P0_s += dti * r0
            if need_grad: P0_ss += ddti * r0; P0_x += ti * rx; P0_sx += dti * rx
        P1 = P1_s = P1_ss = P1_x = P1_sx = arb(0)
        P2 = P2_s = P2_ss = P2_x = P2_sx = arb(0); k = 0
        for i in range(9):
            ti, dti, ddti = Ts[i], dTs[i] * sc_s, ddTs[i] * sc_s * sc_s
            r1 = rx1 = r2 = rx2 = arb(0)
            for j in range(5):
                c1, c2 = c1_a[k], c2_a[k]; k += 1; r1 = r1 + c1 * Tx[j]; r2 = r2 + c2 * Tx[j]
                if need_grad: rx1 = rx1 + c1 * dTx[j] * sc_x; rx2 = rx2 + c2 * dTx[j] * sc_x
            P1 += ti * r1; P1_s += dti * r1; P2 += ti * r2; P2_s += dti * r2
            if need_grad:
                P1_ss += ddti * r1; P1_x += ti * rx1; P1_sx += dti * rx1
                P2_ss += ddti * r2; P2_x += ti * rx2; P2_sx += dti * rx2
        q = xi_b * (arb(1) + s_b * P0) + t_b * (xi_b * s_b * P1) + t2 * (xi_b * s_b * P2)
        q_s = xi_b * (P0 + s_b * P0_s) + t_b * (xi_b * (P1 + s_b * P1_s)) + t2 * (xi_b * (P2 + s_b * P2_s))
        p = box_ball(Fraction(1) - 2 * tR * sR, Fraction(1) - 2 * tL * sL)
        N = q * (arb(2) * (s_b - xi_b) + q)
        if not need_grad: return arb(1) + q_s - N / p
        q_ss = xi_b * (arb(2) * P0_s + s_b * P0_ss) + t_b * xi_b * (arb(2) * P1_s + s_b * P1_ss) + t2 * xi_b * (arb(2) * P2_s + s_b * P2_ss)
        q_x = arb(1) + s_b * P0 + xi_b * s_b * P0_x + t_b * (s_b * P1 + xi_b * s_b * P1_x) + t2 * (s_b * P2 + xi_b * s_b * P2_x)
        q_sx = P0 + s_b * P0_s + xi_b * (P0_x + s_b * P0_sx) + t_b * (P1 + s_b * P1_s + xi_b * (P1_x + s_b * P1_sx)) + t2 * (P2 + s_b * P2_s + xi_b * (P2_x + s_b * P2_sx))
        q_t = xi_b * s_b * (P1 + arb(2) * t_b * P2); q_st = xi_b * (P1 + s_b * P1_s + arb(2) * t_b * (P2 + s_b * P2_s))
        td = arb(2) * (s_b - xi_b + q); p2 = p * p
        return q_ss - (q_s * td + arb(2) * q) / p - (arb(2) * t_b * N) / p2, q_sx - (q_x * td - arb(2) * q) / p, q_st - (q_t * td) / p - (arb(2) * s_b * N) / p2

    def rec_p1(sL, sR, xL, xR, tL, tR, depth):
        sm, xm, tm = (sL + sR) / 2, (xL + xR) / 2, (tL + tR) / 2
        Vm = eval_V(sm, sm, xm, xm, tm, tm, False)
        dVs, dVx, dVt = eval_V(sL, sR, xL, xR, tL, tR, True)
        es, ex, et = abs(dVs) * f2a((sR - sL) / 2), abs(dVx) * f2a((xR - xL) / 2), abs(dVt) * f2a((tR - tL) / 2)
        vlo = Vm.lower() - es.upper() - ex.upper() - et.upper()
        if vlo > target and vlo.is_finite():
            if vlo < min_lb[0]: min_lb[0] = vlo
            return
        assert depth < 28
        if not (es.is_finite() and ex.is_finite() and et.is_finite()):
            dim = max([(float(sR - sL) / float(s_join_fr), 0), (float(xR - xL) / float(xi_top_fr), 1), (float(tR - tL) / max(1e-9, float(tR_fr - tL_fr)), 2)])[1]
        else:
            dim = max([(float(es.upper()), 0), (float(ex.upper()), 1), (float(et.upper()), 2)])[1]
        if dim == 0: rec_p1(sL, sm, xL, xR, tL, tR, depth + 1); rec_p1(sm, sR, xL, xR, tL, tR, depth + 1)
        elif dim == 1: rec_p1(sL, sR, xL, xm, tL, tR, depth + 1); rec_p1(sL, sR, xm, xR, tL, tR, depth + 1)
        else: rec_p1(sL, sR, xL, xR, tL, tm, depth + 1); rec_p1(sL, sR, xL, xR, tm, tR, depth + 1)

    rec_p1(Fraction(0), s_join_fr, Fraction(0), xi_top_fr, tL_fr, tR_fr, 0)

    c0_j = [sum((c0_a[i * 6 + j] for i in range(11)), arb(0)) for j in range(6)]
    c1_j = [sum((c1_a[i * 5 + j] for i in range(9)), arb(0)) for j in range(5)]
    c2_j = [sum((c2_a[i * 5 + j] for i in range(9)), arb(0)) for j in range(5)]

    def eval_p2(xL, xR, tL, tR, need_grad):
        xi_b, t_b = box_ball(xL, xR), box_ball(tL, tR); t2 = t_b * t_b
        Tx, dTx, _ = _cheb_arb_frac(5, 2 * xL / xi_scale_fr - 1, 2 * xR / xi_scale_fr - 1)
        P0 = sum((c0_j[j] * Tx[j] for j in range(6)), arb(0))
        P1 = sum((c1_j[j] * Tx[j] for j in range(5)), arb(0))
        P2 = sum((c2_j[j] * Tx[j] for j in range(5)), arb(0))
        d, p = s_join_a - xi_b, arb(1) - arb(2) * t_b * s_join_a
        qh = (arb(1) + s_join_a * P0) + t_b * (s_join_a * P1) + t2 * (s_join_a * P2)
        K, d2 = xi_b * qh * d / p, d * d
        if not need_grad:
            return arb(1) - arb(2) * K - K * (arb(1) - arb(2) * t_b * xi_b) / d2 - p * (K * K) / d2
        dP0 = sum((c0_j[j] * dTx[j] * sc_x for j in range(6)), arb(0))
        dP1 = sum((c1_j[j] * dTx[j] * sc_x for j in range(5)), arb(0))
        dP2 = sum((c2_j[j] * dTx[j] * sc_x for j in range(5)), arb(0))
        Kx = ((s_join_a - arb(2) * xi_b) * qh + xi_b * d * s_join_a * (dP0 + t_b * dP1 + t2 * dP2)) / p
        Kt = (xi_b * d * s_join_a * (P1 + arb(2) * t_b * P2) * p + arb(2) * s_join_a * xi_b * qh * d) / (p * p)
        dK = arb(-2) - (arb(1) - arb(2) * t_b * xi_b) / d2 - arb(2) * p * K / d2; d3 = d2 * d
        return dK * Kx + arb(2) * t_b * K / d2 - arb(2) * K * (arb(1) - arb(2) * t_b * xi_b) / d3 - arb(2) * p * (K * K) / d3, dK * Kt + arb(2) * xi_b * K / d2 + arb(2) * s_join_a * (K * K) / d2, qh

    def rec_p2(xL, xR, tL, tR, depth):
        xm, tm = (xL + xR) / 2, (tL + tR) / 2
        Vm = eval_p2(xm, xm, tm, tm, False)
        dVx, dVt, qh = eval_p2(xL, xR, tL, tR, True)
        ex, et = abs(dVx) * f2a((xR - xL) / 2), abs(dVt) * f2a((tR - tL) / 2)
        vlo = Vm.lower() - ex.upper() - et.upper()
        if qh > arb(0) and vlo > target and vlo.is_finite():
            if vlo < min_lb[0]: min_lb[0] = vlo
            return
        assert depth < 20
        if (float(ex.upper()) if ex.is_finite() else 1e30) >= (float(et.upper()) if et.is_finite() else 1e30):
            rec_p2(xL, xm, tL, tR, depth + 1); rec_p2(xm, xR, tL, tR, depth + 1)
        else:
            rec_p2(xL, xR, tL, tm, depth + 1); rec_p2(xL, xR, tm, tR, depth + 1)

    rec_p2(Fraction(0), xi_top_fr, tL_fr, tR_fr, 0)
    assert min_lb[0] > target
    return min_lb[0]


def _disk_moments_and_density(t: arb, th: arb, tau: arb) -> Optional[Tuple[arb, arb, arb, List[arb], List[arb]]]:
    xi = (-t * tau + (t * t * tau * tau + arb(4) * th).sqrt()) / arb(2)
    aJ, bJ = [arb(1)], [arb(0)]; t2 = t * t
    for k in range(6):
        am1 = aJ[k - 1] if k >= 1 else arb(0); bm1 = bJ[k - 1] if k >= 1 else arb(0)
        am2 = aJ[k - 2] if k >= 2 else arb(0); bm2 = bJ[k - 2] if k >= 2 else arb(0)
        am3 = aJ[k - 3] if k >= 3 else arb(0); bm3 = bJ[k - 3] if k >= 3 else arb(0)
        bhat = t * xi * tau if k == 0 else (arb(-2) * t if k == 1 else (arb(4) if k == 2 else arb(0)))
        d = arb(k + 1)
        aJ.append((arb(2 * (2 * k + 1)) * (xi - t * th) * aJ[k] + arb(4 * k) * (t * xi * tau + t2 * arb(k * k)) * am1 - arb(4 * k * (k - 1) * (2 * k - 1)) * t * am2 + arb(4 * k * (k - 1) * (k - 2)) * am3) / d)
        bJ.append((arb(2 * (2 * k + 1)) * (xi - t * th) * bJ[k] + arb(4 * k) * (t * xi * tau + t2 * arb(k * k)) * bm1 - arb(4 * k * (k - 1) * (2 * k - 1)) * t * bm2 + arb(4 * k * (k - 1) * (k - 2)) * bm3 + bhat) / d)

    def eval_p(pc):
        d = len(pc) - 1
        dp = [arb(j) * pc[j] for j in range(1, d + 1)]
        p2 = arb_poly_mul(pc, pc)
        q = [arb(0)] * (2 * d + 2)
        c0 = arb(-2) * xi + arb(2) * t
        for j, cj in enumerate(pc): q[j] = q[j] + c0 * cj; q[j + 1] = q[j + 1] + arb(2) * cj
        for j, cj in enumerate(p2): q[j] = q[j] + cj; q[j + 1] = q[j + 1] - arb(2) * t * cj
        for j, cj in enumerate(dp): q[j] = q[j] - cj; q[j + 1] = q[j + 1] + arb(2) * t * cj
        Cf = xi - pc[0]; R = arb(1) - th; inv2 = arb(1)
        for j, qj in enumerate(q):
            Cf = Cf + qj * inv2 * bJ[j]; R = R - qj * inv2 * aJ[j]; inv2 = inv2 / arb(2)
        return Cf, R

    Cf_lo, R_lo = eval_p([arb(65) / arb(100), arb(-45) / arb(100), arb(8) / arb(100)])
    Cf_hi, R_hi = eval_p([arb(85) / arb(100), arb(-65) / arb(100), arb(11) / arb(100)])
    if not (Cf_lo > arb(0) and Cf_hi < arb(0)):
        return None
    f1_lo = (R_lo / Cf_lo).lower()
    f1_el = ((arb(1) - th) / xi).lower()
    if f1_el > f1_lo: f1_lo = f1_el
    f1_hi = (R_hi / Cf_hi).upper()
    if not (f1_lo > arb(0) and f1_lo <= f1_hi):
        return None
    return xi, f1_lo, f1_hi, aJ, bJ


def _verify_zoneA(tL_fr, tR_fr, th_lo_fr, th_hi_fr, alpha_A_fr, use_deg2: bool) -> None:
    ctx.dps = 50
    alA = f2a(alpha_A_fr); tR_a = f2a(tR_fr)
    lhs_target = ((alA * tR_a).cosh() - arb(1)) / (tR_a * tR_a)

    def rec(tL, tR, thL, thR, taL, taR, depth):
        t, th, tau = box_ball(tL, tR), box_ball(thL, thR), box_ball(taL, taR)
        ok_pre = True
        if use_deg2:
            l16 = _disk_moments_and_density(t, th, tau)
            if l16 is None:
                ok_pre = False
            else:
                xi, f1_lo, _, _, _ = l16
        else:
            xi = (-t * tau + (t * t * tau * tau + arb(4) * th).sqrt()) / arb(2)
            f1_lo = (arb(1) - th) / xi
        if ok_pre:
            # The gap lemma uses x > 2 and m >= 2 in the two shifted sectors.
            assert xi - arb(2) * t > arb(0)
            assert arb(1) / arb(2) - t * xi >= arb(2) * t * t
            t2 = t * t; t3 = t2 * t; om = arb(1) - t * xi
            Qp_h = (om + t2) * xi * (tau + arb(1)) + om * (xi - t)
            Qm_h = (om - t2) * xi * (arb(1) - tau) + om * (xi + t)
            Wp_h = om * (om + t2) - t3 * xi * (tau + arb(1))
            Wm_h = om * (om - t2) + t3 * xi * (arb(1) - tau)
            if Qp_h > arb(0) and Qm_h > arb(0) and Wp_h > arb(0) and Wm_h > arb(0):
                dp_h = arb(2) * Qp_h / Wp_h; dm_h = arb(2) * Qm_h / Wm_h
                gap_p = (arb(1) - th) * dp_h / (t2 * dp_h + (xi - arb(2) * t))
                gap_m = (arb(1) - th) * dm_h / (t2 * dm_h + (xi + arb(2) * t))
                gap_lo = min(gap_p.lower(), gap_m.lower())
                tau2 = tau * tau
                # t^4 P_simp with x = xi/t and w = om/t^2.
                P_s = (
                    arb(4) * om * om
                    + arb(2) * t * xi * tau2 * om
                    + arb(6) * t * (xi ** 3) * tau * (tau2 - arb(4))
                    - arb(4) * t2 * xi * xi * (arb(2) * tau2 + arb(3))
                )
                P_h = om * P_s + arb(2) * t3 * (xi ** 3) * (arb(1) - tau2) * (tau2 + arb(4))
                eta_h = (f1_lo * xi * P_h) / (arb(32) * Qp_h * Qm_h)
                den = t2 * (th / arb(2) - eta_h) + (th * th) / gap_lo
                if gap_lo > arb(0) and eta_h > arb(0) and den > arb(0) and (arb(2) * eta_h) / den > lhs_target:
                    return
        assert depth < 16
        dim = max([(float(tR - tL) / max(1e-9, float(tR_fr - tL_fr)), 0), (float(thR - thL) / max(1e-9, float(th_hi_fr - th_lo_fr)), 1), (float(taR - taL) / 2.0, 2)])[1]
        if dim == 0: m = (tL + tR) / 2; rec(tL, m, thL, thR, taL, taR, depth + 1); rec(m, tR, thL, thR, taL, taR, depth + 1)
        elif dim == 1: m = (thL + thR) / 2; rec(tL, tR, thL, m, taL, taR, depth + 1); rec(tL, tR, m, thR, taL, taR, depth + 1)
        else: m = (taL + taR) / 2; rec(tL, tR, thL, thR, taL, m, depth + 1); rec(tL, tR, thL, thR, m, taR, depth + 1)

    rec(tL_fr, tR_fr, th_lo_fr, th_hi_fr, Fraction(-1), Fraction(1), 0)


def _gauss_tail_moms(d: arb):
    ex = (-(d * d) / arb(4)).exp()
    I0 = (arb(2) / d) * ex; I1 = arb(2) * ex; I2 = arb(2) * d * ex + arb(2) * I0
    I3 = arb(2) * (d * d + arb(4)) * ex; I4 = arb(2) * (d ** 3) * ex + arb(6) * I2
    return I0, I1, I2, I3, I4


def _verify_stage3a_moms(
    tL_fr, tR_fr, th_lo_fr, th_hi_fr, tau_sp_fr, B_min: int,
    cE_target_fr: Fraction = Fraction(235, 1000), dA_target_fr: Fraction = Fraction(42, 100),
) -> Dict[str, arb]:
    ctx.dps = 50
    tau_sp = f2a(tau_sp_fr); two_m_tsp = arb(2) - tau_sp
    tau1_ii = arb(17) / arb(100); two_m_t1ii = arb(2) - tau1_ii
    B_min_a = arb(B_min); tR_a = f2a(tR_fr)
    # The split point puts the tail where h >= 0.
    xi_max_g = (tR_a + (tR_a * tR_a + arb(4) * f2a(th_hi_fr)).sqrt()) / arb(2)
    assert tau_sp / arb(2) > xi_max_g * tR_a

    mE = [arb(-1e9)]; mQ = [arb(0)]; mQii = [arb(0)]; mJ1 = [arb(0)]; mDA = [arb(0)]; mCA = [arb(0)]; mYS = [arb(0)]; mMS = [arb(0)]

    def rec(tL, tR, thL, thR, taL, taR, depth):
        t, th, tau = box_ball(tL, tR), box_ball(thL, thR), box_ball(taL, taR)
        l16 = _disk_moments_and_density(t, th, tau)
        if l16 is not None:
            xi, f1_lo, f1_hi, aJ, bJ = l16
            w_s = arb(1) - xi * t; m_s = arb(1) / arb(2) - xi * t; t2 = t * t; t3 = t2 * t; mw2 = arb(2) * m_s * w_s
            c1 = (th + arb(2) * xi * xi - arb(32) * t2) / arb(3)
            c2 = -xi / arb(3) + (arb(10) * th / arb(3) - arb(2) * xi * xi) * t
            c3_t = arb(3) * xi - arb(2) * xi * xi * t; d0 = xi - th * t
            c12_t = arb(2) * d0 * xi * (tau / arb(3) + th) - (arb(32) / arb(3)) * t * aJ[1] + (arb(10) * th / arb(3) - arb(2) * xi * xi) * (arb(6) * d0 * d0) + c2 * arb(2) * (tau * xi + t)
            A_E = t * (arb(6) + c12_t + c3_t * aJ[3] - mw2 * (aJ[4] + t * aJ[5] + t2 * aJ[6]))
            b1_t = tau * xi; b2_t = arb(3) * d0 * b1_t - arb(1)
            B_E = arb(-1) / arb(3) + t * (c1 * b1_t + c2 * b2_t + c3_t * bJ[3] - mw2 * (bJ[4] + t * bJ[5] + t2 * bJ[6]))
            # The coefficient can straddle zero. Enclose both endpoints of the affine range.
            E1_linear = (A_E + B_E * f1_lo).union(A_E + B_E * f1_hi)
            E1_ub = E1_linear.upper()
            def tJh(k):
                return max((aJ[k] + bJ[k] * f1_lo).upper(), (aJ[k] + bJ[k] * f1_hi).upper())
            tJ1_h = tJh(1); tJ6_h = tJh(6)
            q2_a = (xi * xi / (two_m_tsp ** 2)) * aJ[2] - (xi / arb(8)) * aJ[3] + (arb(1) / (arb(4) * (two_m_tsp ** 4))) * aJ[4]
            q2_b = (xi * xi / (two_m_tsp ** 2)) * bJ[2] - (xi / arb(8)) * bJ[3] + (arb(1) / (arb(4) * (two_m_tsp ** 4))) * bJ[4]
            q2_h = max((q2_a + q2_b * f1_lo).upper(), (q2_a + q2_b * f1_hi).upper())
            # direct C_Q_ii!
            q2ii_a = (xi * xi / (two_m_t1ii ** 2)) * aJ[2] - (xi / arb(8)) * aJ[3] + (arb(1) / (arb(4) * (two_m_t1ii ** 4))) * aJ[4]
            q2ii_b = (xi * xi / (two_m_t1ii ** 2)) * bJ[2] - (xi / arb(8)) * bJ[3] + (arb(1) / (arb(4) * (two_m_t1ii ** 4))) * bJ[4]
            q2ii_h = max((q2ii_a + q2ii_b * f1_lo).upper(), (q2ii_a + q2ii_b * f1_hi).upper())
            ca_a = (xi / two_m_tsp) * aJ[1] + (arb(1) / (arb(2) * two_m_tsp * two_m_tsp)) * aJ[2]
            ca_b = (xi / two_m_tsp) * bJ[1] + (arb(1) / (arb(2) * two_m_tsp * two_m_tsp)) * bJ[2]
            ca_h = max((ca_a + ca_b * f1_lo).upper(), (ca_a + ca_b * f1_hi).upper())

            ys = arb(2) * xi + arb(2) * th.sqrt(); r_st = (arb(1) - ys * t).sqrt()
            Ms = arb(2) * th.sqrt() / r_st + arb(2) * t / (r_st * r_st)
            # exact Arb core tail!
            dy_c = arb(3) / arb(4) - ys * tR_a
            assert dy_c > arb(0) and B_min_a * dy_c * dy_c / arb(4) > arb(4)
            core_tail = (arb(1) / arb(4)) * (B_min_a * B_min_a) * Ms * (-B_min_a * dy_c * dy_c / arb(4)).exp()
            E1_lin_lo = E1_linear.lower()
            E1_lb = E1_lin_lo - mw2 * (arb(3) * t3 * tJ6_h + core_tail)
            E1_ball = E1_lb.lower().union(E1_ub.upper())
            dA_h = max(abs((tau * xi * f1_lo - E1_ball * t) / (arb(2) * w_s)).upper(), abs((tau * xi * f1_hi - E1_ball * t) / (arb(2) * w_s)).upper())
            if E1_ub < -f2a(cE_target_fr) and q2_h < arb(40) / arb(100) and q2ii_h < arb(45) / arb(100) and dA_h < f2a(dA_target_fr) and tJ1_h < arb(160) / arb(100) and ys < arb(315) / arb(100):
                assert ca_h.is_finite() and Ms.is_finite()
                if E1_ub.upper() > mE[0]: mE[0] = E1_ub.upper()
                if q2_h > mQ[0]: mQ[0] = q2_h
                if q2ii_h > mQii[0]: mQii[0] = q2ii_h
                if tJ1_h > mJ1[0]: mJ1[0] = tJ1_h
                if dA_h > mDA[0]: mDA[0] = dA_h
                if ca_h > mCA[0]: mCA[0] = ca_h
                if ys.upper() > mYS[0]: mYS[0] = ys.upper()
                if Ms.upper() > mMS[0]: mMS[0] = Ms.upper()
                return
        assert depth < 18
        dim = max([(float(tR - tL) / max(1e-9, float(tR_fr - tL_fr)), 0), (float(thR - thL) / max(1e-9, float(th_hi_fr - th_lo_fr)), 1), (float(taR - taL) / 2.0, 2)])[1]
        if dim == 0: m = (tL + tR) / 2; rec(tL, m, thL, thR, taL, taR, depth + 1); rec(m, tR, thL, thR, taL, taR, depth + 1)
        elif dim == 1: m = (thL + thR) / 2; rec(tL, tR, thL, m, taL, taR, depth + 1); rec(tL, tR, m, thR, taL, taR, depth + 1)
        else: m = (taL + taR) / 2; rec(tL, tR, thL, thR, taL, m, depth + 1); rec(tL, tR, thL, thR, m, taR, depth + 1)

    rec(tL_fr, tR_fr, th_lo_fr, th_hi_fr, Fraction(-1), Fraction(1), 0)
    return {"c_E": -mE[0], "C_Q": mQ[0], "C_Q_ii": mQii[0], "C_J1": mJ1[0], "C_dA": mDA[0], "C_CA": mCA[0], "ystar_sB": mYS[0], "M_star": mMS[0]}


def _riccati_tail_fixed(tau1: arb, tau0: arb, t_max: arb, moms: Dict[str, arb], B_min_a: arb, th_lo_a: arb) -> Tuple[arb, arb]:
    """Gaussian tail bounds for cutoff energy and the change in radial slope."""
    ys, Ms = moms["ystar_sB"], moms["M_star"]
    d_sB = (arb(2) * tau0 - tau0 * tau0 - ys * t_max) * B_min_a.sqrt()
    assert d_sB > arb(4) and d_sB * d_sB / arb(4) > arb(4)
    I0, I1, I2, I3, _ = _gauss_tail_moms(d_sB)
    ex = (-(d_sB * d_sB) / arb(4)).exp()
    Eeta_ub = (Ms / (((tau1 - tau0) ** 2) * d_sB)) * ex
    assert arb(1) - tau0 > arb(2) / arb(3)
    y1_i = I1 + ys * I0
    y3_i = I3 + arb(3) * ys * I2 + arb(3) * (ys * ys) * I1 + (ys ** 3) * I0
    dEp_main = Ms * ((arb(9) / arb(20)) * (arb(1) - th_lo_a) * y1_i + (arb(81) / arb(400)) * y3_i)
    dy_mid = arb(5) / arb(9) - ys * t_max; assert B_min_a * dy_mid * dy_mid / arb(4) > arb(15)
    dEp_mid = Ms * (arb(1) / arb(6)) * (B_min_a + (arb(3) / arb(16)) * (B_min_a ** 2)) * (-B_min_a * dy_mid * dy_mid / arb(4)).exp()
    dy_in = arb(3) / arb(4) - ys * t_max; assert B_min_a * dy_in * dy_in / arb(4) > arb(30)
    dEp_in = Ms * (B_min_a + (B_min_a ** 2) / arb(4)) * (-B_min_a * dy_in * dy_in / arb(4)).exp()
    return Eeta_ub, dEp_main + dEp_mid + dEp_in


def _split_Q2_tail(tau_sp: arb, tau1: arb, t_max: arb, moms: Dict[str, arb], B_min_a: arb):
    ys, Ms = moms["ystar_sB"], moms["M_star"]
    d_sp = (arb(2) * tau_sp - tau_sp * tau_sp - ys * t_max) * B_min_a.sqrt()
    assert d_sp > arb(3)
    I0, I1, I2, I3, I4 = _gauss_tail_moms(d_sp)
    y1 = I1 + ys * I0; y2 = I2 + arb(2) * ys * I1 + (ys * ys) * I0
    y4 = I4 + arb(4) * ys * I3 + arb(6) * (ys * ys) * I2 + arb(4) * (ys ** 3) * I1 + (ys ** 4) * I0
    t2m = arb(2) - tau1
    return Ms * y4 / (arb(8) * (t2m ** 4)), Ms * t_max * y1 / (arb(2) * t2m), Ms * y2 / (arb(4) * (t2m ** 2))


def _verify_zoneD1a(tL_fr, tR_fr, al_L_fr, al_R_fr, tau1_fr, tau0_fr, tau_sp_fr, B_min, th_lo_fr, th_hi_fr, moms, xi_cap_fr):
    ctx.dps = 45
    t_max_a = f2a(tR_fr); B_min_a = arb(B_min); xi_cap = f2a(xi_cap_fr)
    # The trial bounds use the stated xi cap and s <= 1.
    assert (t_max_a + (t_max_a * t_max_a + arb(4) * f2a(th_hi_fr)).sqrt()) / arb(2) < xi_cap
    assert f2a(al_R_fr) * t_max_a <= arb(1)
    tau1, tau0, tau_sp = f2a(tau1_fr), f2a(tau0_fr), f2a(tau_sp_fr)
    Eeta_ub, dEp_ub = _riccati_tail_fixed(tau1, tau0, t_max_a, moms, B_min_a, f2a(th_lo_fr))
    cE_eff = moms["c_E"] - dEp_ub; assert cE_eff > arb(20) / arb(100)
    q2_t, im2_t, ca_t = _split_Q2_tail(tau_sp, tau1, t_max_a, moms, B_min_a)
    C_Q, C_J1, C_dA, C_CA = moms["C_Q"], moms["C_J1"], moms["C_dA"], moms["C_CA"]

    N_th = 64; pi_h = arb.pi() / arb(2); w_p = arb(1) / arb(N_th)
    th_p = [(pi_h * arb(i) / arb(N_th)).union(pi_h * arb(i + 1) / arb(N_th)) for i in range(N_th)]
    c2_p = [(arb(2) * th).cos() for th in th_p]; s2_p = [(arb(2) * th).sin() for th in th_p]

    def sh_s(sb): s2 = sb * sb; s4 = s2 * s2; return arb(1) + s2 / arb(6) + s4 / arb(120) + arb(0).union(s4 * s2 / arb(4000))
    def cm1_s2(sb): s2 = sb * sb; s4 = s2 * s2; return arb(1) / arb(2) + s2 / arb(24) + s4 / arb(720) + arb(0).union(s4 * s2 / arb(30000))

    def rec(aL, aR, tL, tR, depth):
        al = box_ball(aL, aR); t = box_ball(tL, tR); s = al * t
        sh = sh_s(s); cm = cm1_s2(s); cs = arb(1) + s * s * cm; kmax = (cs + s * sh).sqrt() ** 3
        dgam = xi_cap * cm / (cs + cs.sqrt())
        om_tsp = arb(1) - tau_sp; om_ktsp = arb(1) - kmax * tau_sp; om_t1 = arb(1) - tau1; om_kt1 = arb(1) - kmax * tau1
        if om_ktsp > arb(1) / arb(5) and om_kt1 > arb(1) / arb(10):
            Q2_ub = C_Q / ((om_tsp ** 3) * om_ktsp) + q2_t / ((om_t1 ** 3) * om_kt1)
            Im2_ub = arb(1) + ((arb(1) + kmax) / (om_tsp * om_ktsp)) * C_J1 * t + ((arb(1) + kmax) / (om_t1 * om_kt1)) * im2_t
            CA_ub = C_CA / ((om_tsp ** 2) * om_ktsp) + ca_t / ((om_t1 ** 2) * om_kt1)
            ds_l, km_l, ok_p = [], [], True
            for i in range(N_th):
                Dm1 = s * cm - sh * c2_p[i]; D = arb(1) + s * Dm1
                if not (D > arb(0)): ok_p = False; break
                ds = D.sqrt(); D32 = D * ds
                ds_l.append((D, ds)); km_l.append(-Dm1 * (D * D + D + arb(1)) / (D32 * (D32 + arb(1))))
            if ok_p:
                al_m = 0.5 * float(aL + aR)
                for be_f in (min(0.45, 0.068 * al_m), min(0.75, 0.095 * al_m), min(0.32, 0.045 * al_m)):
                    be = arb(max(1, int(round(be_f * 10000)))) / arb(10000); boa = be / al
                    il = iq = ik = idn = arb(0)
                    for i in range(N_th):
                        D, ds = ds_l[i]; km = km_l[i]; wc = (arb(2) * be * c2_p[i]).exp()
                        il = il + w_p * ds * ((wc - arb(1)) / be) * km
                        qt = (km * km) * t * t * Q2_ub + arb(2) * dgam * t * (C_dA + abs(km) * s * CA_ub) + (dgam * dgam) * (al * al) * t * t * Im2_ub + Eeta_ub / (al * al)
                        iq = iq + w_p * ds * wc * qt
                        ik = ik + w_p * ds * wc * (arb(4) * boa * boa * (s2_p[i] ** 2) / D) * Im2_ub
                        idn = idn + w_p * ds * wc
                    if idn > arb(0):
                        br = boa * il - t * cm / (cs.sqrt() + arb(1))
                        if br > arb(0) and (-cE_eff * br + iq + ik) / idn < arb(0):
                            return
        assert depth < 18
        if float(aR - aL) / float(al_R_fr - al_L_fr) >= float(tR - tL) / max(1e-9, float(tR_fr - tL_fr)):
            m = (aL + aR) / 2; rec(aL, m, tL, tR, depth + 1); rec(m, aR, tL, tR, depth + 1)
        else:
            m = (tL + tR) / 2; rec(aL, aR, tL, m, depth + 1); rec(aL, aR, m, tR, depth + 1)

    rec(al_L_fr, al_R_fr, tL_fr, tR_fr, 0)


def _verify_zoneD1b(tL_fr, tR_fr, d1a_al_R_fr, mu_top_fr, B_min, th_lo_fr, tau_sp_fr, moms):
    ctx.dps = 45
    c_E, C_Q, C_Q_ii, C_J1 = moms["c_E"], moms["C_Q"], moms["C_Q_ii"], moms["C_J1"]
    t_max_a, B_min_a, th_lo_a, tau_sp = f2a(tR_fr), arb(B_min), f2a(th_lo_fr), f2a(tau_sp_fr)
    sig_max_fr = Fraction(2, 3) / d1a_al_R_fr
    c_exp1 = Fraction(3, 2) * d1a_al_R_fr; c_exp2 = (c_exp1 * c_exp1) / 2
    N_p = 64; u_p = [(arb(i) / arb(N_p)).union(arb(i + 1) / arb(N_p)) for i in range(N_p)]
    w_p = arb(1) / arb(N_p); half_pi = arb.pi() / arb(2); c3_i = arb(3) / arb(20)
    ch2_i = [((half_pi * u).cos() + c3_i * (arb(3) * half_pi * u).cos()) ** 2 for u in u_p]
    dch2_i = [(half_pi * (half_pi * u).sin() + arb(3) * half_pi * c3_i * (arb(3) * half_pi * u).sin()) ** 2 for u in u_p]
    ch2_ii = [((half_pi * u).cos()) ** 2 for u in u_p]
    dch2_ii = [(half_pi * (half_pi * u).sin()) ** 2 for u in u_p]

    tau1_ia, tau0_ia = arb(24) / arb(100), arb(19) / arb(100)
    tau1_ib, tau0_ib = arb(165) / arb(1000), arb(132) / arb(1000)
    Eeta_ia, dEp_ia = _riccati_tail_fixed(tau1_ia, tau0_ia, t_max_a, moms, B_min_a, th_lo_a)
    cE_ia = c_E - dEp_ia; q2_t_ia, im2_t_ia, _ = _split_Q2_tail(tau_sp, tau1_ia, t_max_a, moms, B_min_a)
    Eeta_ib, dEp_ib = _riccati_tail_fixed(tau1_ib, tau0_ib, t_max_a, moms, B_min_a, th_lo_a)
    cE_ib = c_E - dEp_ib; q2_t_ib, im2_t_ib, _ = _split_Q2_tail(tau_sp, tau1_ib, t_max_a, moms, B_min_a)

    def rec_i(sL, sR, kL, kR, depth):
        if sL * (kL - 1) > tR_fr or sR * (kR - 1) < tL_fr: return
        t_lo = max(sL * (kL - 1), tL_fr); t_hi = min(sR * (kR - 1), tR_fr)
        if kL * t_lo > mu_top_fr or kR <= Fraction(1) + c_exp1 * t_lo + c_exp2 * t_lo * t_lo: return
        if kL < Fraction(5, 2) < kR:
            rec_i(sL, sR, kL, Fraction(5, 2), depth + 1); rec_i(sL, sR, Fraction(5, 2), kR, depth + 1); return
        sig, kap0, t = box_ball(sL, sR), box_ball(kL, kR), box_ball(t_lo, t_hi)
        tau1_l, cE_l, Ee_l, q2_tl, im2_tl = (tau1_ia, cE_ia, Eeta_ia, q2_t_ia, im2_t_ia) if kR <= Fraction(5, 2) else (tau1_ib, cE_ib, Eeta_ib, q2_t_ib, im2_t_ib)
        a2 = kap0 ** (arb(2) / arb(3)); a = kap0 ** (arb(1) / arb(3)); a4m1 = (kap0 + a2 + a + arb(1)) / (a2 + a + arb(1))
        th0_c = 2.6 / ((0.5 * float(kL + kR)) ** (2.0 / 3.0))
        th0 = half_pi if th0_c >= 1.56 else arb(int(round(th0_c * 1000))) / arb(1000)
        om_tsp = arb(1) - tau_sp; om_ktsp = arb(1) - kap0 * tau_sp; om_t1 = arb(1) - tau1_l; om_kt1 = arb(1) - kap0 * tau1_l
        if om_ktsp > arb(1) / arb(5) and om_kt1 > arb(1) / arb(5):
            Q2_ub = C_Q / ((om_tsp ** 3) * om_ktsp) + q2_tl / ((om_t1 ** 3) * om_kt1)
            Im2_ub = arb(1) + ((arb(1) + kap0) / (om_tsp * om_ktsp)) * C_J1 * t + ((arb(1) + kap0) / (om_t1 * om_kt1)) * im2_tl
            il = ipn = idn = arb(0)
            for j in range(N_p):
                sn = (th0 * u_p[j]).sin(); Wm1 = a4m1 * sn * sn; W = arb(1) + (kap0 - arb(1)) * Wm1
                W32 = W * W.sqrt(); km_r = (arb(1) - Wm1 * (W * W + W + arb(1)) / (W32 + arb(1))) / W32
                ds = W.sqrt() / a; ch2 = ch2_i[j]; dch2 = dch2_i[j] / (th0 * th0 * ds * ds)
                il = il + w_p * ds * ch2 * km_r
                km_a = abs(km_r) * (kap0 - arb(1))
                ipn = ipn + w_p * ds * sig * (ch2 * (km_a * km_a * Q2_ub + Ee_l) + dch2 * Im2_ub)
                idn = idn + w_p * ds * ch2
            if il > arb(0) and idn > arb(0) and (-cE_l * il + ipn) / idn < arb(0):
                return
        assert depth < 18
        if float(sR - sL) / float(sig_max_fr) >= float(kR - kL) / 3.0:
            m = (sL + sR) / 2; rec_i(sL, m, kL, kR, depth + 1); rec_i(m, sR, kL, kR, depth + 1)
        else:
            m = (kL + kR) / 2; rec_i(sL, sR, kL, m, depth + 1); rec_i(sL, sR, m, kR, depth + 1)

    rec_i(Fraction(0), sig_max_fr, Fraction(1), Fraction(4), 0)

    if Fraction(4) * tL_fr <= mu_top_fr:
        t1_fac, t0_rat = arb(65) / arb(100), arb(80) / arb(100)
        assert t1_fac / arb(4) < arb(17) / arb(100)  # Cutoff bound for kappa_0 >= 4.
        phi0 = arb(28) / arb(10)
        def sinc_b(xb): x2 = xb * xb; x4 = x2 * x2; return arb(1) - x2 / arb(6) + x4 / arb(120) - x4 * x2 / arb(5040) + arb(0).union(x4 * x4 / arb(362880))
        mu_top_a = f2a(mu_top_fr); t1_sB = t1_fac / mu_top_a; t0_sB = t0_rat * t1_sB; t0_max = t0_rat * t1_fac / arb(4)
        ys, Ms = moms["ystar_sB"], moms["M_star"]
        d_sB = (arb(2) - t0_max) * t0_sB - ys; assert d_sB > arb(5)
        I0, I1, I2, I3, _ = _gauss_tail_moms(d_sB)
        Ee_ii = (Ms * mu_top_a / ((((arb(1) - t0_rat) * t1_fac) ** 2) * d_sB)) * (-(d_sB * d_sB) / arb(4)).exp()
        y1_i = I1 + ys * I0; y3_i = I3 + arb(3) * ys * I2 + arb(3) * (ys * ys) * I1 + (ys ** 3) * I0
        # Exact Riccati cutoff tail bound on Delta E'
        dEp_m = Ms * ((arb(9) / arb(20)) * (arb(1) - th_lo_a) * y1_i + (arb(81) / arb(400)) * y3_i)
        dy_m = arb(5) / arb(9) - ys * t_max_a; dy_in = arb(3) / arb(4) - ys * t_max_a
        dEp_ii = dEp_m + Ms * (arb(1) / arb(6)) * (B_min_a + (arb(3) / arb(16)) * (B_min_a ** 2)) * (-B_min_a * dy_m * dy_m / arb(4)).exp() + Ms * (B_min_a + (B_min_a ** 2) / arb(4)) * (-B_min_a * dy_in * dy_in / arb(4)).exp()
        cE_ii = c_E - dEp_ii; assert cE_ii > arb(20) / arb(100)
        v_max_fr = Fraction(16, 100); assert arb(4) ** (arb(-4) / arb(3)) < f2a(v_max_fr)

        def rec_ii(vL, vR, mL, mR, depth):
            mu = box_ball(mL, mR)
            svL = arb(0) if vL == 0 else f2a(vL).sqrt(); svR = f2a(vR).sqrt(); sv = svL.union(svR)
            v34 = (arb(0) if vL == 0 else svL * svL.sqrt()).union(svR * svR.sqrt())
            om_t1 = arb(1) - t1_fac * v34; om_kt1 = arb(1) - t1_fac
            # Direct C_Q_ii constant evaluated at tau1 = 0.17
            Q2_ub = C_Q_ii / ((om_t1 ** 3) * om_kt1)
            Im2_ub = arb(1) + ((v34 + arb(1)) / (om_t1 * om_kt1)) * C_J1 * mu
            il = ipn = idn = arb(0)
            for j in range(N_p):
                phi = phi0 * u_p[j]; xa = phi * sv; sc = sinc_b(xa); cs = xa.cos()
                M2 = (sc * phi) ** 2 + cs * cs; M = M2.sqrt(); M3 = M2 * M
                km_k0 = arb(1) / M3 - v34; ch2 = ch2_ii[j]
                il = il + w_p * M * ch2 * km_k0
                ipn = ipn + w_p * M * (ch2 * (km_k0 * km_k0 * mu * Q2_ub + Ee_ii) + mu * (dch2_ii[j] / (phi0 * phi0 * M2)) * Im2_ub)
                idn = idn + w_p * M * ch2
            if il > arb(0) and idn > arb(0) and (-cE_ii * il + ipn) / idn < arb(0):
                return
            assert depth < 16
            if float(vR - vL) / float(v_max_fr) >= float(mR - mL) / float(mu_top_fr):
                m = (vL + vR) / 2; rec_ii(vL, m, mL, mR, depth + 1); rec_ii(m, vR, mL, mR, depth + 1)
            else:
                m = (mL + mR) / 2; rec_ii(vL, vR, mL, m, depth + 1); rec_ii(vL, vR, m, mR, depth + 1)

        rec_ii(Fraction(0), v_max_fr, Fraction(4) * tL_fr, mu_top_fr, 0)


def _ug_half(k: int, x: arb) -> arb:
    sx = x.sqrt(); g = arb.pi().sqrt() * sx.erfc(); ex = (-x).exp(); xp = sx
    for j in range(k): g = (arb(j) + arb(1) / arb(2)) * g + xp * ex; xp = xp * x
    return g


def _ug_z(n: int, x: arb) -> arb:
    if n % 2 == 0: return _ug_half(n // 2, x)
    m = (n + 1) // 2; ex = (-x).exp(); g = ex; term = ex
    for j in range(1, m): term = term * x / arb(j); g = g + term
    return arb(math.factorial(m - 1)) * g


def _verify_zoneC_block(zC: Dict) -> Tuple[Fraction, Fraction]:
    ctx.dps = 50
    B_lo, B_hi = zC["B_range"]
    target = f2a(Fraction(zC["target_frac"]))
    nz, ny, DEN = int(zC["nz"]), int(zC["ny"]), int(zC["den"])
    assert B_lo > 0 and (B_hi is None or B_lo < B_hi)
    assert min(nz, ny, DEN) > 0 and 0 < target < 1
    a1_fr, a2_fr = Fraction(zC["alpha1_frac"]), Fraction(zC["alpha2_frac"])
    assert 0 < a1_fr < a2_fr < 1
    a1_a, a2_a = f2a(a1_fr), f2a(a2_fr)
    a1_2, a2_2 = a1_a * a1_a, a2_a * a2_a
    rho3_a = (arb(1) / (arb(1) - a1_2).sqrt() - arb(1) - a1_2 / arb(2) - arb(3) * a1_2 * a1_2 / arb(8)) / (a1_2 ** 3)
    r_ann_a = arb(1) / (arb(1) - a2_2).sqrt() - arb(1)
    chi_p_a = arb(1) / ((a2_a - a1_a) ** 2)
    z_fac_a = arb(2) * (arb(1) - a1_2).sqrt()
    B_lo_a = arb(B_lo); B_hi_a = None if B_hi is None else arb(B_hi)

    slices = zC["slices"]
    mu_start = Fraction(slices[0]["mu_range"][0]); mu_end = mu_start
    for sl in slices:
        muL, muR = Fraction(sl["mu_range"][0]), Fraction(sl["mu_range"][1])
        assert 0 < muL == mu_end < muR
        mu_end = muR
        c2_a, p_a, q_a, c1_a = [f2a(Fraction(x)) for x in sl["params"]]
        c_int = sl["c_int"]
        assert len(c_int) == nz * ny and p_a > 0 and q_a > 0
        muL_a, muR_a = f2a(muL), f2a(muR)
        eps_max_a = (muR_a ** (arb(2) / arb(3))) / (B_lo_a ** (arb(2) / arb(3)))
        eps_min_a = arb(0) if B_hi_a is None else (muL_a ** (arb(2) / arb(3))) / (B_hi_a ** (arb(2) / arb(3)))
        Y1_lo = a1_a / eps_max_a.sqrt()
        Z1_lo = z_fac_a * (muL_a ** (arb(1) / arb(3))) * (B_lo_a ** (arb(2) / arb(3)))

        Iz_a = [(arb(n + 1) / arb(2)).gamma() / (arb(2) * (p_a ** (arb(n + 1) / arb(2)))) for n in range(2 * nz + 10)]
        Jy_a = [arb(0) if m % 2 else (arb(m + 1) / arb(2)).gamma() / (q_a ** (arb(m + 1) / arb(2))) for m in range(2 * ny + 22)]
        Iz_ta = [_ug_z(n, p_a * Z1_lo * Z1_lo) / (arb(2) * (p_a ** (arb(n + 1) / arb(2)))) for n in range(2 * nz + 10)]
        Jy_ta = [arb(0) if m % 2 else _ug_half(m // 2, q_a * Y1_lo * Y1_lo) / (q_a ** (arb(m + 1) / arb(2))) for m in range(2 * ny + 22)]
        sp_a, sq_a = p_a.sqrt(), q_a.sqrt()

        def add_c(d, pz, py, re, im):
            if (pz, py) in d: r0, i0 = d[(pz, py)]; d[(pz, py)] = (r0 + re, i0 + im)
            else: d[(pz, py)] = (re, im)

        F_p, Fz_p, Dx_p, Ay_p, By_p, Ry3_p, Ry5_p = {}, {}, {}, {}, {}, {}, {}
        idx = 0
        for j in range(nz):
            for k in range(ny):
                cv = c_int[idx]; idx += 1
                if cv == 0: continue
                sc = (arb(cv) / arb(DEN)) * (sp_a ** j) * (sq_a ** k) / arb(math.factorial(j) * math.factorial(k)).sqrt()
                km = k % 4
                r_ik = sc if km == 0 else (-sc if km == 2 else arb(0))
                i_ik = sc if km == 1 else (-sc if km == 3 else arb(0))
                add_c(F_p, j, k, r_ik, i_ik)
                dz_t = []
                if j > 0: dz_t.append((j - 1, k, arb(j) * r_ik, arb(j) * i_ik))
                dz_t.append((j + 1, k, -p_a * r_ik, -p_a * i_ik))
                for pz, py, rr, ii in dz_t:
                    add_c(Fz_p, pz, py, rr, ii); add_c(Dx_p, pz, py, ii, -rr)
                    add_c(By_p, pz, py + 1, -ii, rr); add_c(Ry3_p, pz, py + 3, -ii, rr); add_c(Ry5_p, pz, py + 5, -ii, rr)
                add_c(Dx_p, j, k + 1, (arb(1) - c2_a) * r_ik, (arb(1) - c2_a) * i_ik)
                if k > 0: add_c(Ay_p, j, k - 1, arb(k) * i_ik, -arb(k) * r_ik)
                add_c(Ay_p, j, k + 1, -q_a * i_ik, q_a * r_ik)
                add_c(Ay_p, j + 1, k, -c2_a * r_ik, -c2_a * i_ik)
                add_c(Ay_p, j, k, -c1_a * r_ik, -c1_a * i_ik)

        def ip_a(d1, d2, Iu, Ju, zp=0, yp=0):
            tot = arb(0)
            for (z1, y1), (r1, i1) in d1.items():
                for (z2, y2), (r2, i2) in d2.items():
                    py = y1 + y2 + yp
                    if py % 2 == 0: tot = tot + (r1 * r2 + i1 * i2) * Iu[z1 + z2 + zp] * Ju[py]
            return tot

        Den_lb = ip_a(F_p, F_p, Iz_a, Jy_a) - ip_a(F_p, F_p, Iz_a, Jy_ta) - ip_a(F_p, F_p, Iz_ta, Jy_a)
        assert Den_lb > arb(0)
        E_Dx = ip_a(Dx_p, Dx_p, Iz_a, Jy_a)
        A0 = ip_a(Ay_p, Ay_p, Iz_a, Jy_a); A1 = arb(2) * ip_a(Ay_p, By_p, Iz_a, Jy_a); A2 = ip_a(By_p, By_p, Iz_a, Jy_a)
        R_A3 = ip_a(Ay_p, Ry3_p, Iz_a, Jy_a); R_B3 = ip_a(By_p, Ry3_p, Iz_a, Jy_a); R_33 = ip_a(Ry3_p, Ry3_p, Iz_a, Jy_a)
        R_A5 = ip_a(Ay_p, Ry5_p, Iz_a, Jy_a); R_B5 = ip_a(By_p, Ry5_p, Iz_a, Jy_a); R_35 = ip_a(Ry3_p, Ry5_p, Iz_a, Jy_a); R_55 = ip_a(Ry5_p, Ry5_p, Iz_a, Jy_a)
        Mw_f = ((muR_a * rho3_a) ** 2) * ip_a(Fz_p, Fz_p, Iz_a, Jy_a, 0, 14)
        A0_t = ip_a(Ay_p, Ay_p, Iz_a, Jy_ta); A1_t = arb(2) * ip_a(Ay_p, By_p, Iz_a, Jy_ta); A2_t = ip_a(By_p, By_p, Iz_a, Jy_ta)
        Ann_rem = arb(4) * ((r_ann_a * muR_a) ** 2) * ip_a(Fz_p, Fz_p, Iz_a, Jy_ta, 0, 2) + arb(2) * chi_p_a * eps_max_a * ip_a(F_p, F_p, Iz_a, Jy_ta)
        eps_min_fr = Fraction(0) if B_hi is None else max(Fraction(0), Fraction(int(math.floor(float(eps_min_a.lower()) * 10**9)) - 1, 10**9))
        eps_max_fr = Fraction(int(math.ceil(float(eps_max_a.upper()) * 10**9)) + 1, 10**9)
        assert f2a(eps_min_fr) <= eps_min_a and eps_max_a <= f2a(eps_max_fr)

        def eval_qc(c0: arb, c1: arb, c2: arb, mm: arb, dm: arb) -> arb:
            return (c0 + mm * c1 + mm * mm * c2) + (c1 + arb(2) * mm * c2) * dm + c2 * dm * dm

        n_mu = 16
        for im in range(n_mu):
            mL_s = muL + (muR - muL) * im / n_mu
            mR_s = muL + (muR - muL) * (im + 1) / n_mu
            mu_b = box_ball(mL_s, mR_s)
            mu_m = f2a((mL_s + mR_s) / 2)
            dmu = mu_b - mu_m
            H_dy0 = eval_qc(A0, A1, A2, mu_m, dmu)
            C1 = eval_qc(arb(0), R_A3, R_B3, mu_m, dmu)
            C2 = eval_qc(arb(0), (arb(3) / arb(4)) * R_A5, (arb(1) / arb(4)) * R_33 + (arb(3) / arb(4)) * R_B5, mu_m, dmu)
            C3 = (arb(3) / arb(8)) * mu_b * mu_b * R_35; C4 = (arb(9) / arb(64)) * mu_b * mu_b * R_55
            Ann_b = arb(4) * eval_qc(A0_t, A1_t, A2_t, mu_m, dmu) + Ann_rem
            for ie in range(4):
                ep_b = box_ball(eps_min_fr + (eps_max_fr - eps_min_fr) * ie / 4, eps_min_fr + (eps_max_fr - eps_min_fr) * (ie + 1) / 4)
                H_dy = H_dy0 + ep_b * C1 + (ep_b ** 2) * C2 + (ep_b ** 3) * C3 + (ep_b ** 4) * C4
                assert H_dy > arb(0)
                ep3 = ep_b ** 3
                assert (E_Dx + H_dy + arb(2) * ep3 * (H_dy * Mw_f).sqrt() + (ep3 * ep3) * Mw_f + Ann_b) / Den_lb < target
    return mu_start, mu_end


# ===========================================================================
# Section 7: Theorem 3 at high fields (thm3_global_asymp_1600.json.gz)
# ===========================================================================

def verify_section7_theorem3B() -> None:
    t0 = time.perf_counter()
    print("[Section 7] Verifying certificates/thm3_global_asymp_1600.json.gz ([1600, +inf))...")
    with gzip.open(os.path.join(CERT_DIR, "thm3_global_asymp_1600.json.gz"), "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    db = data["disk_bounds_144_inf"]
    # 7.1 4-term Gaussian disk upper bounds
    expected_caps = {
        "U_144_inf": (144, Fraction(0), Fraction(1, 12), Fraction(594, 1000)),
        "U_900_1600": (900, Fraction(1, 40), Fraction(1, 30), Fraction(586, 1000)),
        "U_1600_2500": (1600, Fraction(1, 50), Fraction(1, 40), Fraction(5865, 10000)),
        "U_2500_inf": (2500, Fraction(0), Fraction(1, 50), Fraction(591, 1000)),
    }
    assert db["upper_bounds"].keys() == expected_caps.keys()
    for key, expected in expected_caps.items():
        u = db["upper_bounds"][key]
        observed = (int(u["B_min"]), *map(Fraction, u["t_range"]), Fraction(u["cap"]))
        assert observed == expected
        verify_gaussian4_upper(*expected)
    # 7.2 All 7 Chebyshev-3 disk lower tiers
    c4 = db["cheb_s4"]; c45 = db["cheb_s45"]
    for sj, cb, tL, tR, xt, tgt, th_hi in [
        (Fraction(4), c4, Fraction(1, 15), Fraction(1, 12), Fraction(84, 100), Fraction(5620, 10000), Fraction(594, 1000)),
        (Fraction(4), c4, Fraction(1, 20), Fraction(1, 15), Fraction(83, 100), Fraction(5685, 10000), Fraction(594, 1000)),
        (Fraction(9, 2), c45, Fraction(1, 25), Fraction(1, 20), Fraction(82, 100), Fraction(5745, 10000), Fraction(594, 1000)),
        (Fraction(9, 2), c45, Fraction(1, 30), Fraction(1, 25), Fraction(81, 100), Fraction(5775, 10000), Fraction(594, 1000)),
        (Fraction(9, 2), c45, Fraction(1, 40), Fraction(1, 30), Fraction(80, 100), Fraction(5795, 10000), Fraction(586, 1000)),
        (Fraction(9, 2), c45, Fraction(1, 50), Fraction(1, 40), Fraction(80, 100), Fraction(5820, 10000), Fraction(5865, 10000)),
        (Fraction(9, 2), c45, Fraction(0), Fraction(1, 50), Fraction(80, 100), Fraction(5830, 10000), Fraction(591, 1000)),
    ]:
        _verify_cheb3_tier(sj, cb["c0"], cb["c1"], cb["c2"], int(cb["den"]), tL, tR, xt, tgt, th_hi)

    # 7.3 Regimes R1 [1600, 2500] and R2 [2500, +inf)
    expected_regimes = {
        "R1_1600_2500": ((1600, 2500), Fraction(1, 50), Fraction(1, 40), Fraction(5820, 10000), Fraction(5865, 10000)),
        "R2_2500_inf": ((2500, None), Fraction(0), Fraction(1, 50), Fraction(5830, 10000), Fraction(5910, 10000)),
    }
    assert data["regimes"].keys() == expected_regimes.keys()
    for name, expected in expected_regimes.items():
        reg = data["regimes"][name]
        observed = (tuple(reg["B_range"]), *map(Fraction, reg["t_range"]), *map(Fraction, reg["theta_bounds"]))
        assert observed == expected
        B_range, tL, tR, thL, thH = expected
        B_lo = B_range[0]
        assert tuple(reg["zoneC"]["B_range"]) == B_range and Fraction(reg["zoneC"]["target_frac"]) <= thL
        alA = Fraction(reg["zoneA"]["alpha_A_frac"])
        _verify_zoneA(tL, tR, thL, thH, alA, use_deg2=True)
        moms = _verify_stage3a_moms(
            tL, tR, thL, thH, Fraction(reg["moments"]["tau_sp_frac"]), B_lo,
            cE_target_fr=Fraction(reg["moments"]["cE_target_frac"]),
            dA_target_fr=Fraction(reg["moments"]["dA_target_frac"]),
        )
        d1a = reg["zoneD1a"]
        alD1a_L, alD1a_R = Fraction(d1a["alpha_range_frac"][0]), Fraction(d1a["alpha_range_frac"][1])
        assert 0 < alD1a_L < alA < alD1a_R
        assert 0 < Fraction(d1a["tau0_frac"]) < Fraction(d1a["tau1_frac"]) < Fraction(1, 3)
        assert 0 < Fraction(reg["moments"]["tau_sp_frac"]) < Fraction(17, 100)
        _verify_zoneD1a(tL, tR, alD1a_L, alD1a_R, Fraction(d1a["tau1_frac"]), Fraction(d1a["tau0_frac"]), Fraction(reg["moments"]["tau_sp_frac"]), B_lo, thL, thH, moms, Fraction(d1a["xi_cap_frac"]))
        mu_top = Fraction(reg["zoneD1b"]["mu_top_frac"])
        _verify_zoneD1b(tL, tR, alD1a_R, mu_top, B_lo, thL, Fraction(reg["moments"]["tau_sp_frac"]), moms)
        muC_L, muC_R = _verify_zoneC_block(reg["zoneC"])
        assert muC_L < mu_top  # The supported strip and tip trials overlap.
        assert muC_R >= Fraction(data["stage5_lemma15"]["mu_cut_frac"])  # The tip trials reach the slender-ellipse bound.

    # 7.4 Gaussian bound for slender ellipses
    ctx.dps = 50
    mu_cut = Fraction(data["stage5_lemma15"]["mu_cut_frac"])
    c_g = ((arb(3) * (arb(5) / arb(4)).gamma()) / (arb(2) * (arb(3) / arb(4)).gamma())) ** (arb(2) / arb(3))
    assert c_g * (f2a(mu_cut) ** (arb(-2) / arb(3))) < f2a(Fraction(5820, 10000))
    print(f"  PASS Section 7: [1600, +inf) + all 7 Cheb-3 disk tiers verified ({time.perf_counter() - t0:.2f}s)")


# ===========================================================================
# Section 8: Theorem 3 between moderate and high fields (thm3_global_bridge_40_1600.json.gz)
# ===========================================================================

def verify_section8_theorem3C() -> None:
    t0 = time.perf_counter()
    print("[Section 8] Verifying certificates/thm3_global_bridge_40_1600.json.gz ([40, 1600], all s > 0)...")
    with gzip.open(os.path.join(CERT_DIR, "thm3_global_bridge_40_1600.json.gz"), "rt", encoding="utf-8") as fh:
        data = json.load(fh)

    # 8.1 Unified [40, 144] disk upper bound (52 convex single-sector radial intervals)
    dub = data["disk_upper_40_144"]["intervals"]
    assert dub[0][0] == 40 and dub[-1][1] == 144
    E_a_cache: Dict[Tuple[int, int, int], List[List[arb]]] = {}
    def get_Ea(gamma: int, m_need: int, k_need: int) -> List[List[arb]]:
        m_cap = ((m_need + 30) // 25) * 25
        key = (gamma, m_cap, k_need)
        if key not in E_a_cache:
            E_a_cache[key] = radial_moments_arb(gamma, m_cap, k_need, dps=35)
        return E_a_cache[key]

    ctx.dps = 35
    for idx, (BL, BR, m, gamma, dr, c_int) in enumerate(dub):
        assert 40 <= BL < BR <= 144 and m >= 0 and gamma >= 0 and len(c_int) == dr + 1
        if idx > 0: assert BL == dub[idx - 1][1]
        Ea = get_Ea(gamma, m + 3, 2 * (dr + 2))
        Na, x0, x1, x2, y0, y1, y2 = eval_collapsed_7_arb([m], dr, gamma, c_int, VEC_DEN, Ea)
        a0, a1, a2 = (x0 + y0) / Na, (x1 + y1) / Na, (x2 + y2) / Na
        assert Na > arb(0) and a0 > arb(0)
        for Be in (arb(BL), arb(BR)):
            assert a0 / Be + a1 + a2 * Be < arb(573) / arb(1000)

    # Disk bounds proved in Sections 5, 7, and 8.1. Link each use to its field tier.
    tiers = [
        (40, 100, Fraction(5100, 10000), Fraction(5940, 10000)),
        (100, 144, Fraction(5400, 10000), Fraction(5940, 10000)),
        (144, 225, Fraction(5620, 10000), Fraction(5940, 10000)),
        (225, 400, Fraction(5685, 10000), Fraction(5940, 10000)),
        (400, 625, Fraction(5745, 10000), Fraction(5940, 10000)),
        (625, 900, Fraction(5775, 10000), Fraction(5940, 10000)),
        (900, 1600, Fraction(5795, 10000), Fraction(5860, 10000)),
    ]
    zone_a_keys = [f"A{i}_{bmin}_{bmax}" for i, (bmin, bmax, _, _) in enumerate(tiers)]
    assert set(data["partA_zoneA"]) == set(zone_a_keys)
    for key, (bmin, bmax, th_lo, th_hi) in zip(zone_a_keys, tiers):
        za = data["partA_zoneA"][key]
        t_lo, t_hi = map(Fraction, za["t_range"])
        low, high = map(Fraction, za["theta_bounds"])
        assert 0 < t_lo < t_hi and t_lo**2 * bmax <= 1 <= t_hi**2 * bmin
        assert 0 < low <= th_lo < th_hi <= high < 1 and Fraction(za["alpha_A_frac"]) > 0
        _verify_zoneA(t_lo, t_hi, low, high, Fraction(za["alpha_A_frac"]), use_deg2=False)

    # 8.3 Tip slices and slender-ellipse cutoffs
    ctx.dps = 50
    c_g = ((arb(3) * (arb(5) / arb(4)).gamma()) / (arb(2) * (arb(3) / arb(4)).gamma())) ** (arb(2) / arb(3))
    l15 = data["partB_lemma15_cuts"]
    assert c_g * (f2a(Fraction(l15["40_100"])) ** (arb(-2) / arb(3))) < f2a(Fraction(51, 100))
    assert c_g * (f2a(Fraction(l15["100_144"])) ** (arb(-2) / arb(3))) < f2a(Fraction(54, 100))
    assert c_g * (f2a(Fraction(l15["144_1600"])) ** (arb(-2) / arb(3))) < f2a(Fraction(5620, 10000))
    zC_starts = {}
    zone_c_keys = [f"C{i}_{bmin}_{bmax}" for i, (bmin, bmax, _, _) in enumerate(tiers[2:], 1)]
    assert set(data["partB_zoneC"]) == set(zone_c_keys)
    for cname, (bmin, bmax, th_lo, _) in zip(zone_c_keys, tiers[2:]):
        zc = data["partB_zoneC"][cname]
        assert zc["B_range"] == [bmin, bmax] and Fraction(zc["target_frac"]) <= th_lo
        muL, muR = _verify_zoneC_block(zc)
        assert muR >= Fraction(l15["144_1600"])
        zC_starts[cname] = muL

    # 8.4 Periodic normal-strip comparison on [900, 1600]
    pC = data["partC_zoneD1a_900_1600"]
    moms_900 = _verify_stage3a_moms(
        Fraction(1, 40), Fraction(1, 30), Fraction(5795, 10000), Fraction(5860, 10000),
        Fraction(pC["moments"]["tau_sp_frac"]), 900,
        cE_target_fr=Fraction(pC["moments"]["cE_target_frac"]),
        dA_target_fr=Fraction(pC["moments"]["dA_target_frac"]),
    )
    d1a9 = pC["zoneD1a"]
    alD1a_L9, alD1a_R9 = Fraction(d1a9["alpha_range_frac"][0]), Fraction(d1a9["alpha_range_frac"][1])
    assert 0 < alD1a_L9 < Fraction(data["partA_zoneA"]["A6_900_1600"]["alpha_A_frac"]) < alD1a_R9
    assert 0 < Fraction(d1a9["tau0_frac"]) < Fraction(d1a9["tau1_frac"]) < Fraction(1, 3)
    _verify_zoneD1a(Fraction(1, 40), Fraction(1, 30), alD1a_L9, alD1a_R9, Fraction(d1a9["tau1_frac"]), Fraction(d1a9["tau0_frac"]), Fraction(pC["moments"]["tau_sp_frac"]), 900, Fraction(5795, 10000), Fraction(5860, 10000), moms_900, Fraction(d1a9["xi_cap_frac"]))

    # 8.5 Part D: Re-verify EVERY deduplicated disk endpoint + EVERY 2D box + exact 2D sweepline coverage!
    pD = data["partD_2d_sweepline"]
    # Disk bounds for width-one localization in each field tier.
    def tier_for_field(field: Fraction) -> int:
        for index, (b_min, b_max, _, _) in enumerate(tiers):
            if b_min <= field <= b_max:
                return index
        raise AssertionError(f"Field outside the bridge: {field}")

    def floor_ceil_for_B(field: Fraction) -> Tuple[Fraction, Fraction]:
        index = tier_for_field(field)
        floor = alD1a_R9 if index == 6 else Fraction(data["partA_zoneA"][zone_a_keys[index]]["alpha_A_frac"])
        if index < 2:
            ceiling = Fraction(l15[("40_100", "100_144")[index]])
        else:
            ceiling = zC_starts[zone_c_keys[index - 2]]
        return floor, ceiling

    ep_vals: Dict[Fraction, arb] = {}
    for b_str, (m_min, m_max, lam_stored) in pD["endpoints"].items():
        b_fr = Fraction(b_str)
        _, _, thL_f, thH_f = tiers[tier_for_field(b_fr)]
        assert b_fr not in ep_vals and 0 <= int(m_min) <= int(m_max) < b_fr / 2
        ctx.dps = 45
        Ba = f2a(b_fr)
        x_lo = ((arb(1) + arb(4) * f2a(thL_f) * Ba).sqrt() - arb(1)) / arb(2)
        x_hi = ((arb(1) + arb(4) * f2a(thH_f) * Ba).sqrt() + arb(1)) / arb(2)
        assert arb(int(m_min)) <= Ba / arb(2) - x_hi and arb(int(m_max)) >= Ba / arb(2) - x_lo
        # Certify lam_{1,m}^N(B) > lam_chk for ALL competing sectors m in [m_min, m_max]
        # via positive-term Kummer series DtN positivity (D_m(lam_chk; B) > 0, 0 < lam_chk < B).
        lam_chk = f2a(Fraction(float(lam_stored))) - arb(1) / arb(10 ** 9)
        assert arb(0) < lam_chk and lam_chk < Ba
        for m in range(int(m_min), int(m_max) + 1):
            assert dtn_pos_series_arb(m, lam_chk, Ba, eps_exp=-20) > arb(0)
        ep_vals[b_fr] = lam_chk

    # Verify every 2D box and collect for exact 2D sweepline cover verification
    rect_list: List[Tuple[Fraction, Fraction, Fraction, Fraction]] = []
    for bx in pD["boxes"]:
        bL, bR = Fraction(bx["B_range"][0]), Fraction(bx["B_range"][1])
        sL, sR = Fraction(bx["s_range"][0]), Fraction(bx["s_range"][1])
        l_lo, l_hi = int(bx["l_range"][0]), int(bx["l_range"][1])
        dr, gamma, c_int = int(bx["dr"]), int(bx["gamma"]), bx["c_int"]
        assert 40 <= bL < bR <= 1600 and 0 < sL < sR
        assert dr >= 0 and gamma >= 0 and l_lo <= l_hi and (l_hi - l_lo) % 2 == 0
        assert len(c_int) == (dr + 1) * ((l_hi - l_lo) // 2 + 1)
        l_list = list(range(l_lo, l_hi + 1, 2))
        Ea = get_Ea(gamma, max(abs(l_lo), abs(l_hi)) + 2, 2 * (dr + 2))
        ctx.dps = 35
        Na, X0, X1, X2, Y0, Y1, Y2 = eval_collapsed_7_arb(l_list, dr, gamma, c_int, VEC_DEN, Ea)
        assert Na > arb(0) and X2 >= arb(0) and Y2 >= arb(0)
        bL_a, bR_a, sL_a, sR_a = f2a(bL), f2a(bR), f2a(sL), f2a(sR)
        s_b = sL_a.union(sR_a)
        c2_lo = (((-s_b).exp() * X2 + s_b.exp() * Y2) / Na - arb(1) / arb(4)).lower()
        neg_c2_hi = arb(0) if c2_lo >= arb(0) else (-c2_lo)
        quad_pen = neg_c2_hi * ((bR_a - bL_a) ** 2) / arb(4)
        for Be, lam_e in ((bL_a, ep_vals[bL]), (bR_a, ep_vals[bR])):
            Px = (X0 + X1 * Be + X2 * Be * Be) / Na
            Py = (Y0 + Y1 * Be + Y2 * Be * Be) / Na
            assert Px >= arb(0) and Py >= arb(0)
            for se in (sL_a, sR_a):
                assert (-se).exp() * Px + se.exp() * Py - lam_e + quad_pen < arb(0)
        rect_list.append((bL, bR, sL, sR))

    # Exact 2D sweepline coverage verification on B in [40, 1600]!
    b_events = sorted(set([Fraction(40), Fraction(100), Fraction(144), Fraction(225), Fraction(400), Fraction(625), Fraction(900), Fraction(1600)] + [r[0] for r in rect_list] + [r[1] for r in rect_list]))
    assert b_events[0] == Fraction(40) and b_events[-1] == Fraction(1600)
    assert set(ep_vals) == {r[j] for r in rect_list for j in (0, 1)}
    starting: Dict[Fraction, List[int]] = {}
    ending: Dict[Fraction, List[int]] = {}
    for index, (lo, hi, _, _) in enumerate(rect_list):
        starting.setdefault(lo, []).append(index)
        ending.setdefault(hi, []).append(index)
    current = set()
    ctx.dps = 40
    for i in range(len(b_events) - 1):
        b0, b1 = b_events[i], b_events[i + 1]
        current.difference_update(ending.get(b0, ()))
        current.update(starting.get(b0, ()))
        active_s = sorted(rect_list[index][2:] for index in current)
        assert len(active_s) > 0, f"Uncovered B-strip [{float(b0)}, {float(b1)}]"
        # Merge overlapping s-intervals and assert single contiguous span covering [s_floor, s_ceil]
        cov_L, cov_R = active_s[0]
        for sL, sR in active_s[1:]:
            assert sL <= cov_R, f"s-gap in [{float(b0)}, {float(b1)}]: {float(cov_R)} < {float(sL)}"
            if sR > cov_R: cov_R = sR
        c_fl, mu_ce = floor_ceil_for_B(b1)
        # Strict overlap at bottom (for all B in [b0, b1], s_floor(B) >= c_fl / sqrt(b1) > cov_L)
        assert f2a(cov_L) < f2a(c_fl) / f2a(b1).sqrt(), f"Bottom overlap fail on [{float(b0)}, {float(b1)}]"
        # Strict overlap at top (for all B in [b0, b1], e^{3*cov_R/2} / sqrt(b1) > mu_ce)
        assert (arb(3) * f2a(cov_R) / arb(2)).exp() / f2a(b1).sqrt() > f2a(mu_ce), f"Top overlap fail on [{float(b0)}, {float(b1)}]"

    print(f"  PASS Section 8: [40, 1600] verified ({len(ep_vals)} endpoints, {len(rect_list)} 2D boxes, {len(b_events)-1} sweepline strips, {time.perf_counter() - t0:.2f}s)")


def main() -> None:
    t_all = time.perf_counter()
    print("===========================================================================")
    print("  The magnetic Neumann disk under deformation: ancillary verification")
    print("===========================================================================")
    verify_section1_pure_algebra()
    verify_section2_crossings()
    verify_section3_theorem1()
    verify_section4_theorem2_core()
    verify_section5_theorem2_tail()
    verify_section6_theorem3A()
    verify_section7_theorem3B()
    verify_section8_theorem3C()
    print("===========================================================================")
    print(f"  All 8 verification sections passed in {time.perf_counter() - t_all:.2f}s.")
    print("===========================================================================")


if __name__ == "__main__":
    main()
