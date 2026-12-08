"""Neural-network laser pulse (paper Sec. IV.2, Eqs. 20-25).

P(theta; t) = MLP_theta(gamma(t)) * P_peak, t in [0, 1] normalised over t_max,
gamma(t) = (t, sin(w_k t), cos(w_k t))_{k<K}, w_k = 2^k pi (K = 4 -> 9 inputs),
ReLU hidden layers, final sigmoid. Width 256 / depth 6 gives 331,777 parameters,
matching the paper's ~331,000 (Equinox counts depth as the number of hidden layers).

The solver takes the pulse as knots: the MLP is evaluated on N_GRID uniform times
and linearly interpolated in between (the paper does not say how it samples the MLP).
"""
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

P_PEAK = 25.0       # TW
E_MAX = 25.0        # kJ
T_MAX = 3.5e-9      # s
N_GRID = 1024
K_FOURIER = 4


def fourier_features(t, K=K_FOURIER):
    """Eqs. 21-22."""
    w = (2.0 ** jnp.arange(K)) * jnp.pi
    wt = t[..., None] * w
    return jnp.concatenate([t[..., None], jnp.stack([jnp.sin(wt), jnp.cos(wt)], -1).reshape(*t.shape, 2 * K)], -1)


def make_mlp(width, depth, key):
    return eqx.nn.MLP(2 * K_FOURIER + 1, "scalar", width, depth, activation=jax.nn.relu,
                      final_activation=jax.nn.sigmoid, key=key)


def n_params(model):
    return sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))


T_GRID = jnp.linspace(0.0, 1.0, N_GRID)
FEATS = fourier_features(T_GRID)


def normalised_pulse(model):
    """MLP output in [0, 1] on the uniform grid."""
    return jax.vmap(model)(FEATS)


def pulse(model):
    """(knot times [s], power [TW]) for the solver (Eq. 20)."""
    return T_GRID * T_MAX, normalised_pulse(model) * P_PEAK


def energy_kJ(model):
    """Eq. 24: trapezoid rule, TW x ns = kJ."""
    t_ns, P = T_GRID * T_MAX * 1e9, normalised_pulse(model) * P_PEAK
    return jnp.trapezoid(P, t_ns)


def energy_penalty(E, lam):
    """Eq. 25."""
    return lam * (jnp.maximum(0.0, E - E_MAX) / E_MAX) ** 2


# ---------------------------------------------------------------- pretraining shapes
def family_picket_rise(rng):
    """(i) single picket, isentropic (Gopalaswamy-type) rise, flat top."""
    t = np.asarray(T_GRID)
    tp, wp, ap = rng.uniform(0.02, 0.08), rng.uniform(0.008, 0.02), rng.uniform(0.05, 0.3)
    foot = rng.uniform(0.002, 0.02)
    t_rise, t_off = rng.uniform(0.3, 0.55), rng.uniform(0.6, 0.85)
    b1, b2 = rng.uniform(3, 6), rng.uniform(1.5, 3.5)
    t0 = t_rise * (1 - foot ** (1 / b1)) ** (-1 / b2)
    rise = foot / np.abs(1 - (np.minimum(t, t_rise) / t0) ** b2) ** b1
    y = np.where(t < t_rise, rise, 1.0) * (t < t_off)
    y = np.maximum(y, ap * np.exp(-0.5 * ((t - tp) / wp) ** 2))
    return np.clip(y, 0, 1)


def family_gaussian_train(rng):
    """(ii) Gaussian pulse train."""
    t = np.asarray(T_GRID)
    n = rng.integers(2, 6)
    c = np.sort(rng.uniform(0.05, 0.85, n))
    y = sum(rng.uniform(0.05, 1.0) * np.exp(-0.5 * ((t - ci) / rng.uniform(0.01, 0.06)) ** 2) for ci in c)
    return np.clip(y / max(y.max(), 1e-9), 0, 1)


def family_rect_train(rng):
    """(iii) rectangular pulse train."""
    t = np.asarray(T_GRID)
    y = np.zeros_like(t)
    for _ in range(rng.integers(2, 5)):
        a = rng.uniform(0.0, 0.8)
        y = np.maximum(y, rng.uniform(0.05, 1.0) * ((t > a) & (t < a + rng.uniform(0.03, 0.2))))
    y[np.argmax(y)] = 1.0
    return y


def family_trig_poly(rng):
    """(iv) combinations of sin, cos and polynomials, clipped to [0, 1]."""
    t = np.asarray(T_GRID)
    y = rng.uniform(-0.3, 0.3)
    for k in range(1, 4):
        y = y + rng.uniform(-0.5, 0.5) * np.sin(k * np.pi * t * rng.uniform(0.5, 2)) \
              + rng.uniform(-0.5, 0.5) * np.cos(k * np.pi * t * rng.uniform(0.5, 2))
    y = y + rng.uniform(-1, 1) * t + rng.uniform(-1, 1) * t**2 + rng.uniform(-1, 1) * t**3
    return np.clip(y, 0, 1)


FAMILIES = {"picket": family_picket_rise, "gauss": family_gaussian_train,
            "rect": family_rect_train, "trig": family_trig_poly}


def pretrain(model, target, steps=4000, lr=1e-3):
    """Fit the MLP to a normalised target shape (MSE on the grid) with Adam.

    Returns the best parameters seen (the fit is not monotone at these learning rates)."""
    target = jnp.asarray(target)
    opt = optax.adam(optax.cosine_decay_schedule(lr, steps, alpha=0.01))
    params, static = eqx.partition(model, eqx.is_array)
    state = opt.init(params)

    def loss(p):
        return jnp.mean((normalised_pulse(eqx.combine(p, static)) - target) ** 2)

    @jax.jit
    def run(params, state):
        def body(carry, _):
            params, state, best_p, best_l = carry
            l, g = jax.value_and_grad(loss)(params)
            better = l < best_l
            best_p = jax.tree_util.tree_map(lambda a, b: jnp.where(better, a, b), params, best_p)
            best_l = jnp.minimum(l, best_l)
            upd, state = opt.update(g, state, params)
            return (optax.apply_updates(params, upd), state, best_p, best_l), None
        (params, state, best_p, best_l), _ = jax.lax.scan(
            body, (params, state, params, jnp.inf), None, length=steps)
        return best_p, best_l

    best_p, best_l = run(params, state)
    best_l = min(float(best_l), float(loss(best_p)))
    return eqx.combine(best_p, static), best_l
