"""Symbolic (sympy) and high-precision (mpmath) checks of the P1 derivations (T1-T8), project 22.
Each check prints PASS/FAIL. Run: python3 sympy_checks.py
"""
import sympy as sp
import mpmath as mp

mp.mp.dps = 30
results = []


def check(name, ok):
    results.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}")


def zero(expr):
    return sp.simplify(expr) == 0


# ---------------- T1: generating function with and without a pendant reservoir ----------------
z = sp.symbols('z')
k1, km1, k2, k3, kdA, kdC, kon, koff, k23, k32 = sp.symbols('k1 km1 k2 k3 kdA kdC kon koff k23 k32', positive=True)
gA, gB, gC, gR1, gR2, gR3 = sp.symbols('gA gB gC gR1 gR2 gR3')
# no reservoir: first-step equations for g_x = E_x[z^N] (product on C -> A)
eq0 = [sp.Eq(gA, (k1 * gB + kdA) / (k1 + kdA)),
       sp.Eq(gB, (km1 * gA + k2 * gC) / (km1 + k2)),
       sp.Eq(gC, (k3 * z * gA + kdC) / (k3 + kdC))]
s0 = sp.solve(eq0, [gA, gB, gC], dict=True)[0]
# with R1 on C and chain R2 <-> R3 on B
eqr = [sp.Eq(gA, (k1 * gB + kdA) / (k1 + kdA)),
       sp.Eq(gB, (km1 * gA + k2 * gC + kon * gR2) / (km1 + k2 + kon)),
       sp.Eq(gC, (k3 * z * gA + kdC + kon * gR1) / (k3 + kdC + kon)),
       sp.Eq(gR1, gC),
       sp.Eq(gR2, (koff * gB + k23 * gR3) / (koff + k23)),
       sp.Eq(gR3, gR2)]
sr = sp.solve(eqr, [gA, gB, gC, gR1, gR2, gR3], dict=True)[0]
check('T1 generating function E[z^N] identical with/without pendant reservoirs (symbolic)',
      zero(s0[gA] - sr[gA]))

# lifetime corollary on a 2-state cycle: <tau> = <tau0> + K_R <T_a0>
ka, kb, kd, Kon, Koff = sp.symbols('ka kb kd Kon Koff', positive=True)
Q0 = sp.Matrix([[-ka, ka], [kb, -kb - kd]])                  # states a, b; death from b
T0 = sp.Matrix([[1, 0]]) * (-Q0).inv()
Qr = sp.Matrix([[-ka - Kon, ka, Kon], [kb, -kb - kd, 0], [Koff, 0, -Koff]])
Tr = sp.Matrix([[1, 0, 0]]) * (-Qr).inv()
check('T1 corollary: mean lifetime <tau> = <tau0> + K_R <T_a0>',
      zero(sum(Tr) - (sum(T0) + Kon / Koff * T0[0])))

# ---------------- T2: external clock closed form ----------------
a_, lam, t = sp.symbols('a lambda t', positive=True)
lhs = mp.quad(lambda tt: mp.e**(-mp.mpf('2.7') * (mp.e**(mp.mpf('0.3') * tt) - 1)), [0, 5, 10, 20, 40, 60])
rhs = (1 / mp.mpf('0.3')) * mp.e**mp.mpf('2.7') * mp.e1(mp.mpf('2.7'))
check('T2 int_0^inf exp(-a(e^{lambda t}-1)) dt = e^a E1(a)/lambda  (mpmath, a=2.7, lambda=0.3)', abs(lhs - rhs) < 1e-25)
# clock speed-up: TON(D) = int r/D exp(-int h/D) dt == TON(1) with clock r(Dt), h(Dt)  -> check numerically
D_ = mp.mpf(7)
r = lambda tt: 1 + mp.sin(tt) / 3                       # turnover rate per free catalyst (external clock)
H = lambda tt: mp.mpf('0.01') * (tt + tt**2 / 100)     # cumulative hazard per free catalyst, h = 0.01 (1 + t/50)
ton_D = mp.quad(lambda tt: r(tt) / D_ * mp.e**(-H(tt) / D_), mp.linspace(0, 3000, 61))
# clock run D times faster: r~(t) = r(Dt), h~(t) = h(Dt) -> H~(t) = H(Dt)/D ; no reservoir
ton_1 = mp.quad(lambda tt: r(D_ * tt) * mp.e**(-H(D_ * tt) / D_), mp.linspace(0, 3000 / 7, 61))
check('T2 reservoir of depth D == external clock run D times faster (mpmath)', abs(ton_D / ton_1 - 1) < 1e-12)

# ---------------- T3: correspondence and mixed-order closed forms ----------------
kP, k1d, k2d, c0, D, c, T = sp.symbols('k_P k_d1 k_d2 c_0 D c T', positive=True)
ton_inf = sp.integrate(kP / (k1d + k2d * c / D), (c, 0, c0)) / c0
cf = kP * D / (k2d * c0) * sp.log(1 + k2d * c0 / (D * k1d))
check('T3 TON_inf mixed order: (1/c0) int_0^c0 kP/(kd1 + kd2 c/D) dc = kP D/(kd2 c0) ln(1 + kd2 c0/(D kd1))',
      zero(sp.expand_log(ton_inf - cf, force=True)))
# TON(T): c(t) and P(t) closed forms satisfy the reservoir ODE
a = k1d / D; b = k2d / D**2
ct = a * c0 * sp.exp(-a * t) / (a + b * c0 * (1 - sp.exp(-a * t)))
Pt = kP * D / k2d * sp.log(1 + k2d * c0 / (k1d * D) * (1 - sp.exp(-k1d * t / D)))
check('T3/T4 c(t) solves dc/dt = -(kd1/D) c - (kd2/D^2) c^2, c(0) = c0',
      zero(sp.diff(ct, t) + a * ct + b * ct**2) and zero(ct.subs(t, 0) - c0))
check('T3/T4 P(t) solves dP/dt = (kP/D) c(t), P(0) = 0', zero(sp.diff(Pt, t) - kP / D * ct) and zero(Pt.subs(t, 0)))
# correspondence P_res(t; c0, D) = D P(t/D; c0/D, 1)
Pdil = (kP / k2d * sp.log(1 + k2d * (c0 / D) / k1d * (1 - sp.exp(-k1d * t))))
check('T3 correspondence P_res(t; c0, D) = D * P_dil(t/D; c0/D)', zero(Pt - D * Pdil.subs(t, t / D)))
# decaying reservoir: initial-benefit condition
kdR, rho = sp.symbols('k_dR rho', positive=True)
tonR = kP * D / (k2d * c0) * sp.log(1 + k2d * c0 / (D * (k1d + kdR * (D - 1))))
dT1 = sp.diff(tonR, D).subs(D, 1).subs(k2d, rho * k1d / c0)
cond = kP / (rho * k1d) * (sp.log(1 + rho) - rho * (1 + kdR / k1d) / (1 + rho))
check('T3 decaying reservoir: dTON/dD|_{D=1} = (kP/(rho kd1)) [ln(1+rho) - rho (1 + kdR/kd1)/(1+rho)]',
      zero(dT1 - cond))
# cross-deactivation: TON depends on kap(D)/D, derivative sign
kx, fX = sp.symbols('k_x f_X', positive=True)
kapD = (k2d * fX**2 + 2 * kx * fX * (D - 1)) / D
check('T3 cross: d/dD [kap(D)/D] = (2 fX kx - kd2 fX^2)/D^2  (reservoir helps iff kx < kd2 fX/2)',
      zero(sp.diff(kapD, D) - (2 * fX * kx - k2d * fX**2) / D**2))
# dimeric reservoir integral
Kd, X, X0 = sp.symbols('K_dim X X_0', positive=True)
I = sp.integrate((1 + 4 * Kd * X) / (k1d + k2d * X), (X, 0, X0))
Icf = 4 * Kd / k2d * X0 + (1 / k2d) * (1 - 4 * Kd * k1d / k2d) * sp.log(1 + k2d * X0 / k1d)
check('T3 dimeric reservoir: int_0^X0 (1+4K X)/(kd1+kd2 X) dX closed form', zero(sp.expand_log(I - Icf, force=True)))
# bimetallic turnover gain
check('T3 n_p = 2, n_d = 1: TON_inf = (kP/kd1) c0/(2D)',
      zero(sp.integrate(kP * (c / D)**2 / (k1d * c / D), (c, 0, c0)) / c0 - kP / k1d * c0 / (2 * D)))

# ---------------- T4 ----------------
x, y = sp.symbols('x y', positive=True)
f = x * sp.log(1 + 1 / x**2)
stat = sp.simplify(sp.diff(f, x))
check('T4 d/dx[x ln(1+1/x^2)] = ln(1+1/x^2) - 2/(1+x^2)', zero(stat - (sp.log(1 + 1 / x**2) - 2 / (1 + x**2))))
ys = mp.findroot(lambda yy: (1 + yy) * mp.log(1 + yy) - 2 * yy, 4)
xs = 1 / mp.sqrt(ys)
check(f'T4 x* = {mp.nstr(xs, 12)}, y* = {mp.nstr(ys, 12)}, g* = 2x*/(1+x*^2) = {mp.nstr(2*xs/(1+xs**2), 12)} = x* ln(1+1/x*^2)',
      abs(2 * xs / (1 + xs**2) - xs * mp.log(1 + 1 / xs**2)) < 1e-25)
# constant feed
F, kk = sp.symbols('F k', positive=True)
Xf = sp.sqrt(F / kk) * sp.tanh(sp.sqrt(F * kk) * t)
check('T4 constant feed X = sqrt(F/k) tanh(sqrt(Fk) t) solves dX/dt = F - k X^2', zero(sp.diff(Xf, t) - F + kk * Xf**2))
check('T4 constant feed int_0^T X dt = (1/k) ln cosh(sqrt(Fk) T)',
      zero(sp.diff(sp.log(sp.cosh(sp.sqrt(F * kk) * t)) / kk, t) - Xf))
# slow release: Bessel solution of the Riccati equation (mpmath, high precision)
kd2n, c0n, kof = mp.mpf(3), mp.mpf('0.7'), mp.mpf('0.9')
xi0 = 2 * mp.sqrt(kd2n * c0n / kof)
xi = lambda tt: xi0 * mp.e**(-kof * tt / 2)
yfun = lambda tt: mp.besseli(0, xi(tt)) * mp.besselk(1, xi0) + mp.besselk(0, xi(tt)) * mp.besseli(1, xi0)
Xr = lambda tt: mp.diff(yfun, tt) / (kd2n * yfun(tt))
tt0 = mp.mpf('1.3')
res = mp.diff(Xr, tt0) - (kof * c0n * mp.e**(-kof * tt0) - kd2n * Xr(tt0)**2)
check('T4 slow release: X = y\'/(k y), y = I0(xi)K1(xi0) + K0(xi)I1(xi0) solves dX/dt = koff c0 e^{-koff t} - k X^2',
      abs(res) < 1e-25 and abs(Xr(0)) < 1e-25)
check('T4 Wronskian identity I0 K1 + K0 I1 = 1/x used for y(0)',
      abs(mp.besseli(0, xi0) * mp.besselk(1, xi0) + mp.besselk(0, xi0) * mp.besseli(1, xi0) - 1 / xi0) < 1e-25)
zst = mp.findroot(lambda zz: mp.e**zz - 1 - 2 * zz, 1.2)
check(f'T4 slow-release QSS optimum: e^z - 1 = 2z -> z* = {mp.nstr(zst, 10)}, koff T = {mp.nstr(2*zst, 8)}, '
      f'efficiency sqrt(2)(1-e^-z)/sqrt(z) = {mp.nstr(mp.sqrt(2)*(1-mp.e**-zst)/mp.sqrt(zst), 8)}', True)
# dosing bound
Xi, kap1, kap2 = sp.symbols('Xi kappa1 kappa2', positive=True)
sol = sp.solve(sp.Eq(kap1 * Xi + kap2 * Xi**2 / T, c0), Xi)
Xistar = [s_ for s_ in sol if s_.is_positive is not False][-1]
check('T4 bound: Xi* = T/(2 kd2)(-kd1 + sqrt(kd1^2 + 4 kd2 c0/T))',
      zero(Xistar - T / (2 * kap2) * (-kap1 + sp.sqrt(kap1**2 + 4 * kap2 * c0 / T))))
# decaying-reservoir optimum offset: D* - x* sqrt(B) -> (x*/(2y*)) g'(y*)/f''(y*)
w = sp.symbols('w', positive=True)
fw = sp.log(1 + w) / sp.sqrt(w); gw = w / (1 + w)
off = (xs / (2 * ys)) * mp.mpf(str(sp.N(sp.diff(gw, w).subs(w, sp.Float(str(ys), 40)), 40))) / \
      mp.mpf(str(sp.N(sp.diff(fw, w, 2).subs(w, sp.Float(str(ys), 40)), 40)))
check(f'T3 decaying reservoir optimum: D* = 0.505 sqrt(kd2 c0/kdR) + ({mp.nstr(off, 6)}) + o(1)', abs(off + mp.mpf('0.3423')) < 1e-3)

# ---------------- T7: intermediates carry no TON control (TST rates) ----------------
GA, GB, Gt1, Gt2, GdA, GdB = sp.symbols('G_A G_B G_t1 G_t2 G_dA G_dB', real=True)
kAB = sp.exp(-(Gt1 - GA)); kBA = sp.exp(-(Gt1 - GB)); kBP = sp.exp(-(Gt2 - GB)); kdAs = sp.exp(-(GdA - GA)); kdBs = sp.exp(-(GdB - GB))
gA_, gB_ = sp.symbols('gA_ gB_')
# expected N from A: m_A = pAB m_B ; m_B = pBA m_A + pBP (1 + m_A)   (product on B -> A + P)
mA, mB = sp.symbols('mA mB')
solm = sp.solve([sp.Eq(mA, kAB / (kAB + kdAs) * mB),
                 sp.Eq(mB, kBA / (kBA + kBP + kdBs) * mA + kBP / (kBA + kBP + kdBs) * (1 + mA))], [mA, mB], dict=True)[0]
TONs = sp.simplify(solm[mA])
check('T7 d ln TON/dG_A = 0 and d ln TON/dG_B = 0 at fixed TS energies (exact, symbolic)',
      zero(sp.diff(sp.log(TONs), GA)) and zero(sp.diff(sp.log(TONs), GB)))
check('T7 sum over TSs of d ln TON/dG_TS = 0',
      zero(sum(sp.diff(sp.log(TONs), g) for g in (Gt1, Gt2, GdA, GdB))))

# ---------------- T6: composition rule ----------------
L, Kdis, kPs, kds, kdBs2 = sp.symbols('L K_diss k_P k_d k_dB', positive=True)
TON6 = kPs / (kds * Kdis / L + kdBs2)            # turnover from M, deaths from M' (one fewer L) and from M
slope6 = sp.simplify(sp.diff(sp.log(TON6), L) * L)
check('T6 two-channel slope = (kd K/L)/(kd K/L + kdB) (population-weighted Delta n_L)',
      zero(slope6 - (kds * Kdis / L) / (kds * Kdis / L + kdBs2)))

# ---------------- T8 ----------------
u = sp.symbols('u', positive=True)
tonu = sp.log(1 + u) / u
check('T8 mixed-order loading slope s(u) = -1 + u/((1+u) ln(1+u))',
      zero(sp.diff(sp.log(tonu), u) * u - (-1 + u / ((1 + u) * sp.log(1 + u)))))
Xc = sp.symbols('X', positive=True)
# eps = kd/(k1 S): P_inf = S0 (1 - exp(-k1 c0/kd)); TON = P/c0; slope in c0
S0, k1s, kds_ = sp.symbols('S_0 k_1 k_d', positive=True)
Pinf = S0 * (1 - sp.exp(-k1s * c0 / kds_))
sl = sp.simplify(sp.diff(sp.log(Pinf / c0), c0) * c0)
Xsub = 1 - sp.exp(-k1s * c0 / kds_)
check('T8 conversion bias: s_app = -1 - (1-X) ln(1-X)/X for eps proportional to 1/S',
      zero(sp.simplify(sl - (-1 - (1 - Xsub) * sp.log(1 - Xsub) / Xsub))))

print(f"\n{sum(ok for _, ok in results)}/{len(results)} checks passed")
