"""Fig. 2, uniform pressure: do the smooth and conditional viscosity give the same AD gradient,
and which of them agrees with finite differences? (docs/deviations.md, item 14.)

Usage: python scripts/fig2_tie_check.py > results/fig2_probe/tie_check.txt
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
import diffimplode.sod as S
print("d/dx min(0,x) at 0 in JAX:", float(jax.grad(lambda x: jnp.minimum(0.0,x))(0.0)), " smooth form at 0:", float(jax.grad(lambda x: S.smin0(x,True,1e-20))(0.0)))
rng=np.random.default_rng(1); N=S.N_ZONES
th=S.true_theta()+rng.standard_normal(2*N); th[N:]=S.f_bound_inv(1.0)
dt=0.03*S.cfl_dt()
f=lambda sm,eps: (lambda t: S.mse_term(t,dt,C1=0.5,C2=2.0,smooth=sm,eps=eps,block=2000))
g_c=np.asarray(jax.jit(jax.grad(f(False,1e-20)))(jnp.asarray(th)))
out={}
for eps in (1e-20,1e-16,1e-14):
    g_s=np.asarray(jax.jit(jax.grad(f(True,eps)))(jnp.asarray(th)))
    print(f"eps {eps:g}: mean (g_AD_smooth - g_AD_cond)^2 = {np.mean((g_s-g_c)**2):.3e}   rms g = {np.sqrt(np.mean(g_c**2)):.3e}")
# FD of both forms for 40 parameters, two step signs
idx=rng.choice(2*N,40,replace=False)
for name,sm,eps in (("cond",False,1e-20),("smooth 1e-20",True,1e-20),("smooth 1e-16",True,1e-16),("smooth 1e-14",True,1e-14)):
    F=jax.jit(f(sm,eps)); base=float(F(jnp.asarray(th))); gad=np.asarray(jax.jit(jax.grad(f(sm,eps)))(jnp.asarray(th)))
    e={}
    for sgn in (+1,-1):
        d=[]
        for i in idx:
            t=th.copy(); t[i]+=sgn*1e-8; d.append((float(F(jnp.asarray(t)))-base)/(sgn*1e-8))
        e[sgn]=np.array(d)
    print(f"{name:13s} mean (FD+ - AD)^2 {np.mean((e[1]-gad[idx])**2):.2e}  (FD- - AD)^2 {np.mean((e[-1]-gad[idx])**2):.2e}  (central - AD)^2 {np.mean((0.5*(e[1]+e[-1])-gad[idx])**2):.2e}")
