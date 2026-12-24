"""Numerical checks for rl/importance_sampling.md (numpy only). Run: python3 rl/checks/is_check.py"""
import numpy as np

rng = np.random.default_rng(0)
def npdf(x, m, s): return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))

# ---- 1. Unbiasedness and variance of ordinary IS (discrete, exact expectations) -----------------
K = 6
p = rng.dirichlet(np.ones(K)); q = 0.5 * rng.dirichlet(np.ones(K)) + 0.5 / K; f = rng.normal(size=K)   # q mixed with uniform: bounded weights
w = p / q
mu = (p * f).sum()
mean_is = (q * w * f).sum()                      # E_q[w f]
var_is = (q * (w * f) ** 2).sum() - mu ** 2      # Var_q(w f)
print("1a. E_q[w f] - E_p[f] = %.2e" % (mean_is - mu)); assert abs(mean_is - mu) < 1e-14
print("1b. E_q[w] = %.16f" % (q * w).sum()); assert abs((q * w).sum() - 1) < 1e-14
# zero-variance proposal q* = p|f| / E_p|f| (valid for f >= 0; use |f| and a positive shift of f)
g = np.abs(f) + 0.1
qstar = p * g / (p * g).sum()
wstar = p / qstar
var_star = (qstar * (wstar * g) ** 2).sum() - (p * g).sum() ** 2
print("1c. Var under q* = %.2e (f >= 0)" % var_star); assert abs(var_star) < 1e-14

# ---- 2. Monte Carlo: ordinary IS unbiased; self-normalised IS biased O(1/n), consistent ---------
def sample_estimates(n, reps):
    idx = rng.choice(K, size=(reps, n), p=q)
    ww, ff = w[idx], f[idx]
    return (ww * ff).mean(1), (ww * ff).sum(1) / ww.sum(1)
# leading-order bias of the self-normalised estimator: (1/n) (mu Var_q(w) - Cov_q(w f, w))
lead = (mu * ((q * w ** 2).sum() - 1) - ((q * w * f * w).sum() - mu * 1.0))
res = {}
for n, reps in ((10, 400000), (100, 200000), (1000, 100000)):
    ois, snis = sample_estimates(n, reps)
    res[n] = (ois.mean() - mu, snis.mean() - mu, snis.std() / np.sqrt(reps), ois.std() / np.sqrt(reps))
    print("2.  n=%4d  mean err: ordinary %+.5f  self-normalised %+.5f   n * bias_SN = %+.3f (leading-order prediction %+.3f)"
          % (n, res[n][0], res[n][1], n * res[n][1], lead))
for n in res: assert abs(res[n][0]) < 4 * res[n][3]                         # ordinary IS: no bias beyond Monte Carlo noise
assert abs(res[10][1]) > abs(res[100][1]) > 0                                # the self-normalised bias shrinks with n
assert abs(100 * res[100][1] - lead) < 4 * 100 * res[100][2] + 0.1 * abs(lead)  # and follows the 1/n law

# ---- 3. Effective sample size ---------------------------------------------------------------
def ess(wv): return wv.sum() ** 2 / (wv ** 2).sum()
assert abs(ess(np.ones(50)) - 50) < 1e-12
wv = np.zeros(50); wv[0] = 1.0
assert abs(ess(wv) - 1) < 1e-12
print("3.  ESS(equal weights, n=50) = 50, ESS(one nonzero weight) = 1")

# ---- 4. Gaussian example: E_q[w^2] = sigma / sqrt(2 - 1/sigma^2), finite iff sigma^2 > 1/2 -------
xs = np.linspace(-20, 20, 2_000_001); dx = xs[1] - xs[0]
def logpdf(x, s): return -0.5 * (x / s) ** 2 - np.log(s * np.sqrt(2 * np.pi))
for s in (0.8, 1.0, 1.5, 2.0):
    num = np.exp(2 * logpdf(xs, 1.0) - logpdf(xs, s)).sum() * dx      # integral of p^2 / q, computed in log space
    closed = s / np.sqrt(2 - 1 / s ** 2)
    print("4.  sigma_q=%.1f: numeric E_q[w^2]=%.6f  closed form=%.6f" % (s, num, closed))
    assert abs(num - closed) / closed < 1e-6
# sigma_q^2 < 1/2: the integrand p^2/q grows like exp(+x^2 (1/(2 s^2) - 1)): diverges
s = 0.6
def lim(R):
    x = np.linspace(-R, R, 400001)
    return np.exp(2 * logpdf(x, 1.0) - logpdf(x, s)).sum() * (2 * R / 400000)
print("4b. sigma_q=0.6 (sigma^2=0.36 < 0.5): partial integral up to R=6: %.3g, R=12: %.3g (grows)" % (lim(6), lim(12)))
assert lim(12) > 10 * lim(6)

# ---- 5. Product of per-step ratios: Var = (1+v)^T - 1 for iid steps, E = 1 ----------------------
A_ = 4
pi_old = rng.dirichlet(np.ones(A_) * 2); pi_new = rng.dirichlet(np.ones(A_) * 2)
rho = pi_new / pi_old
v = (pi_old * rho ** 2).sum() - 1                    # Var of one ratio (mean is 1)
assert abs((pi_old * rho).sum() - 1) < 1e-14
for T in (1, 5, 20, 50):
    var_exact = (1 + v) ** T - 1
    if T <= 5:                                         # exact enumeration of A_^T trajectories
        import itertools
        pr = np.array([np.prod(pi_old[list(a)]) for a in itertools.product(range(A_), repeat=T)])
        rr = np.array([np.prod(rho[list(a)]) for a in itertools.product(range(A_), repeat=T)])
        m1 = (pr * rr).sum(); m2 = (pr * rr ** 2).sum() - m1 ** 2
        assert abs(m1 - 1) < 1e-12 and abs(m2 - var_exact) < 1e-9 * max(1, var_exact)
    print("5.  T=%2d  Var(prod of ratios) = %.4g   (single-step variance v=%.4f)" % (T, var_exact, v))

# ---- 6. Per-decision IS: weighting r_t by rho_{0:t} is unbiased for the return (exact enumeration) ----
T = 3; gamma = 0.9
import itertools
rew = rng.normal(size=(A_, A_, A_))                    # reward at step t depends on the actions so far (simple tensor for T=3)
def rt(t, a): return rew[a[0], a[1] if t >= 1 else 0, a[2] if t >= 2 else 0] * (t + 1) / 3
true_ret = 0.0
est_full = est_pd = 0.0
for a in itertools.product(range(A_), repeat=T):
    po = np.prod(pi_old[list(a)]); pn = np.prod(pi_new[list(a)])
    rews = [gamma ** t * rt(t, a) for t in range(T)]
    true_ret += pn * sum(rews)
    est_full += po * np.prod(rho[list(a)]) * sum(rews)
    est_pd += po * sum(np.prod(rho[list(a[:t + 1])]) * rews[t] for t in range(T))
print("6.  true return %.6f | trajectory IS %.6f | per-decision IS %.6f" % (true_ret, est_full, est_pd))
assert abs(est_full - true_ret) < 1e-12 and abs(est_pd - true_ret) < 1e-12

# ---- 7. Truncated ratio min(rho, c): biased downwards for non-negative f, bias = E_q[(w - c)_+ f] -----
c = 1.5
wq = p / q; fpos = np.abs(f)
bias = (q * np.minimum(wq, c) * fpos).sum() - (p * fpos).sum()
formula = -(q * np.maximum(wq - c, 0) * fpos).sum()
print("7.  truncated IS bias %.6f, -E_q[(w-c)_+ f] = %.6f" % (bias, formula))
assert abs(bias - formula) < 1e-14 and bias <= 0
print("all checks passed")
