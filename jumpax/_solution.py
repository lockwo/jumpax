from typing import Any

import equinox as eqx
from jaxtyping import Array, Float, Int


class RESULTS(eqx.Enumeration):
    successful = ""
    max_steps_reached = (
        "The maximum number of solver steps was reached. Try increasing `max_steps`."
    )


class Solution(eqx.Module):
    """
    A module containing all possible solution information.

    - `ts`: saved times, padded with `inf` to length `max_steps + 1` when saving states
    - `us`: saved states, with the same leading dimension and padding as `ts`
    - `counts`: optionally the reaction counts for each possible reaction
    - `stats`: information on the solution finding process
    - `dense`: optionally a dict with `dense_ts` and `dense_us` from the diffrax solver
    - `result`: a [`jumpax.RESULTS`][] value. Compare with
      `RESULTS.successful` or `RESULTS.max_steps_reached`.
    """

    ts: Float[Array, " t_cap"]
    us: Float[Array, " t_cap *ushape"]
    counts: Int[Array, " num_reactions"] | None
    stats: dict[str, Any]
    dense: dict[str, Array] | None
    result: RESULTS
