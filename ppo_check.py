"""Numerical checks for rl/ppo.md (numpy only). Run: python3 rl/checks/ppo_check.py"""
import numpy as np

rng = np.random.default_rng(0)

# ---- 1. GAE: recursion == explicit sum; special cases lambda=0 and lambda=1 --------------------
def gae_recursion(r, v, gamma, lam):
    T = len(r)
    v_next = np.append(v[1:], 0.0)           # V(s_T) = 0 at the terminal state
    delta = r + gamma * v_next - v
    adv = np.zeros(T)
    run = 0.0
    for t in reversed(range(T)):
        run = delta[t] + gamma * lam * run
        adv[t] = run
    return adv, delta

def gae_sum(r, v, gamma, lam):
    T = len(r)
    v_next = np.append(v[1:], 0.0)
    delta = r + gamma * v_next - v
    return np.array([sum((gamma * lam) ** l * delta[t + l] for l in range(T - t)) for t in range(T)])

T = 7
r = rng.normal(size=T); v = rng.normal(size=T)
for gamma, lam in [(0.99, 0.95), (1.0, 1.0), (0.9, 0.0), (1.0, 0.5)]:
    a, d = gae_recursion(r, v, gamma, lam)
    err = np.abs(a - gae_sum(r, v, gamma, lam)).max()
    print(f"GAE recursion vs sum  gamma={gamma} lam={lam}: max err {err:.2e}")
    assert err < 1e-12
a0, d = gae_recursion(r, v, 0.9, 0.0)
print("lambda=0 equals TD residual: max err %.2e" % np.abs(a0 - d).max())
a1, _ = gae_recursion(r, v, 1.0, 1.0)
G = np.array([r[t:].sum() for t in range(T)])   # return-to-go with gamma = 1
print("gamma=lambda=1 equals return-to-go minus V: max err %.2e" % np.abs(a1 - (G - v)).max())
assert np.abs(a1 - (G - v)).max() < 1e-12

# ---- 2. Softmax bandit: surrogate gradient at theta_old equals the policy gradient --------------
K = 5
theta_old = rng.normal(size=K)
reward = rng.normal(size=K)

def pi(theta):
    z = np.exp(theta - theta.max()); return z / z.sum()

p_old = pi(theta_old)
baseline = (p_old * reward).sum()
A = reward - baseline

def surrogate(theta):                        # E_{a~pi_old}[ (pi_theta/pi_old) A ], exact expectation
    return (p_old * (pi(theta) / p_old) * A).sum()

def num_grad(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x); e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g

g_sur = num_grad(surrogate, theta_old)
# analytic policy gradient of J(theta) = sum_a pi(a) reward(a): dJ/dtheta_k = pi_k (reward_k - J)
g_pg = p_old * (reward - baseline)
print("surrogate grad vs policy gradient at theta_old: max err %.2e" % np.abs(g_sur - g_pg).max())
assert np.abs(g_sur - g_pg).max() < 1e-8

# ---- 3. Clipped surrogate: gradient formula and zero-gradient regions ---------------------------
eps = 0.2
def clip_loss(theta, actions, adv):
    ratio = pi(theta)[actions] / p_old[actions]
    return np.minimum(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv).mean()

def clip_grad_formula(theta, actions, adv):
    pt = pi(theta); ratio = pt[actions] / p_old[actions]
    active = ~(((adv > 0) & (ratio > 1 + eps)) | ((adv < 0) & (ratio < 1 - eps)))
    g = np.zeros(K)
    for a, ad, rt, ac in zip(actions, adv, ratio, active):
        if ac:
            dlog = -pt.copy(); dlog[a] += 1.0   # grad of log pi(a) wrt softmax logits
            g += ad * rt * dlog
    return g / len(actions)

n = 64
actions = rng.choice(K, size=n, p=p_old)
adv = A[actions]
theta_far = theta_old + 3.0 * A                              # a large step along the improvement direction: clipping becomes active
for name, th in [("theta_old", theta_old), ("theta_far", theta_far)]:
    gn = num_grad(lambda x: clip_loss(x, actions, adv), th)
    gf = clip_grad_formula(th, actions, adv)
    ratio = pi(th)[actions] / p_old[actions]
    clipped = (((adv > 0) & (ratio > 1 + eps)) | ((adv < 0) & (ratio < 1 - eps))).sum()
    print(f"clip grad formula vs finite diff at {name}: max err {np.abs(gn - gf).max():.2e} ({clipped}/{n} samples clipped)")
    assert np.abs(gn - gf).max() < 1e-7
    if name == "theta_far":
        assert clipped > 0, "check did not exercise the clipped region"
print("all checks passed")
