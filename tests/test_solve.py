import jax
import jax.numpy as jnp

import jumpax as jpx


def _zero_rate_jump():
    return jpx.MassActionJump(
        jnp.array([[0]]), jnp.array([[1]]), rates=jnp.array([0.0])
    )


def test_step_budget_under_jit_and_vmap():
    jumps = _zero_rate_jump()
    solver = jpx.SimpleTauLeaping(dt=0.5)

    def run(t1):
        return jpx.solve(
            jumps,
            solver,
            jpx.Save(),
            jnp.array([0.0]),
            t0=0.0,
            t1=t1,
            key=jax.random.key(0),
            max_steps=2,
        )

    sol = jax.jit(jax.vmap(run))(jnp.array([1.0, 2.0]))
    assert jnp.array_equal(
        sol.result == jpx.RESULTS.successful, jnp.array([True, False])
    )
    assert jnp.array_equal(
        sol.result == jpx.RESULTS.max_steps_reached, jnp.array([False, True])
    )
    assert jnp.array_equal(sol.stats["num_steps"], jnp.array([2, 2]))
    assert jnp.array_equal(sol.ts, jnp.array([[0.0, 0.5, 1.0], [0.0, 0.5, 1.0]]))


def test_final_tau_step_uses_endpoint():
    # t1 - t0 rounds to 1.0 in float32, so t0 + dt would fall short of t1.
    t1 = jnp.float32(1e-8)
    sol = jpx.solve(
        _zero_rate_jump(),
        jpx.SimpleTauLeaping(dt=1.0),
        jpx.Save(),
        jnp.array([0.0]),
        t0=-1.0,
        t1=t1,
        key=jax.random.key(0),
        max_steps=1,
    )
    assert sol.result == jpx.RESULTS.successful
    assert sol.ts[-1] == t1
