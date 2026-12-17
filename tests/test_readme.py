"""Test the birth-death quickstart from the README."""

import jax
import jax.numpy as jnp

import jumpax as jpx


def test_readme_example():
    reactants = jnp.array([[0], [1]])
    net_stoich = jnp.array([[1], [-1]])
    rates = jnp.array([10.0, 0.1])

    jumps = jpx.MassActionJump(reactants, net_stoich, rates=rates)
    solver = jpx.SSA()
    save = jpx.Save(states=True)

    u0 = jnp.array([50.0])
    key = jax.random.key(0)

    sol = jpx.solve(jumps, solver, save, u0, t0=0.0, t1=1.0, key=key)
    assert sol.result == jpx.RESULTS.successful

    mask = jnp.isfinite(sol.ts)
    ts, us = sol.ts[mask], sol.us[mask]
    assert ts[-1] == 1.0
    assert jnp.isfinite(us).all()
    assert us[-1, 0] >= 0
