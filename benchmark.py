"""Benchmark solve_qp: compare main vs optimization branch."""

import time
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from qpax import solve_qp


def make_random_qp(n, m, p, seed=0):
    """Generate a random feasible QP."""
    rng = np.random.default_rng(seed)

    # SPD Q
    M = rng.standard_normal((n, n))
    Q = M @ M.T + np.eye(n) * n
    q = rng.standard_normal(n)

    # Equality constraints
    A = rng.standard_normal((m, n)) if m > 0 else np.zeros((0, n))
    b = rng.standard_normal(m) if m > 0 else np.zeros(0)

    # Inequality constraints — ensure feasibility
    x0 = rng.standard_normal(n)
    G = rng.standard_normal((p, n)) if p > 0 else np.zeros((0, n))
    h = G @ x0 + np.abs(rng.standard_normal(p)) + 1.0 if p > 0 else np.zeros(0)

    return (
        jnp.array(Q), jnp.array(q),
        jnp.array(A), jnp.array(b),
        jnp.array(G), jnp.array(h),
    )


def benchmark(Q, q, A, b, G, h, n_warmup=5, n_runs=50):
    """Time solve_qp with JAX JIT, returning median time in ms."""
    jit_fn = jax.jit(solve_qp)

    # Warmup (triggers compilation)
    for _ in range(n_warmup):
        out = jit_fn(Q, q, A, b, G, h)
        jax.block_until_ready(out)

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        out = jit_fn(Q, q, A, b, G, h)
        jax.block_until_ready(out)
        times.append((time.perf_counter() - t0) * 1e3)

    return np.median(times), np.std(times), out


PROBLEMS = [
    ("small  (n=10,  m=2,  p=5 )", 10,  2,  5),
    ("medium (n=50,  m=10, p=20)", 50,  10, 20),
    ("large  (n=100, m=20, p=50)", 100, 20, 50),
    ("ineq-only (n=50, m=0, p=30)", 50, 0,  30),
    ("eq-only   (n=50, m=20, p=0)", 50, 20, 0),
]


if __name__ == "__main__":
    print(f"\n{'Problem':<35} {'Median (ms)':>12} {'Std (ms)':>10} {'Iters':>6}")
    print("-" * 67)
    for label, n, m, p in PROBLEMS:
        Q, q, A, b, G, h = make_random_qp(n, m, p)
        med, std, out = benchmark(Q, q, A, b, G, h)
        iters = int(out[5]) if p > 0 else 0
        print(f"{label:<35} {med:>12.4f} {std:>10.4f} {iters:>6}")
    print()
