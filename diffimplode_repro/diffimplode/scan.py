"""Checkpointed time stepping shared by the Sod and implosion solvers.

The paper back-propagates through the forward solver with checkpointing
(Sec. II.A). Here the time loop is a scan over blocks; each block is wrapped in
jax.checkpoint, so the backward pass stores one carry per block and recomputes
the inside of a block when it needs it. Memory ~ n_blocks*carry + block*residuals.
"""
import jax


def checkpointed_scan(step, carry, n_steps, block=500, xs_fn=None):
    """Run carry = step(carry, k) for k = 0..n_steps-1 with block checkpointing.

    step(carry, k) -> carry, where k is the global step index (int array).
    """
    n_steps = int(n_steps)
    block = max(1, min(int(block), n_steps))
    nb, rem = divmod(n_steps, block)

    def inner(c, k):
        return step(c, k), None

    @jax.checkpoint
    def block_fn(c, b):
        ks = b * block + jax.numpy.arange(block)
        c, _ = jax.lax.scan(inner, c, ks)
        return c, None

    if nb > 0:
        carry, _ = jax.lax.scan(block_fn, carry, jax.numpy.arange(nb))
    if rem:
        ks = nb * block + jax.numpy.arange(rem)
        carry, _ = jax.lax.scan(inner, carry, ks)
    return carry
