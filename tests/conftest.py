from contextlib import contextmanager
import os
from typing import Any

import pytest
import torch

import skagent.models.cournot as cournot
from skagent.bellman import BellmanPeriod
from skagent.distributions import MeanOneLogNormal, Normal, Uniform
import skagent.grid as grid
from skagent.block import Control, DBlock


def recipe_block():
    """A fresh block whose shock is declared as a ``(class, arguments)`` recipe.

    The recipe's ``sigma`` is a string, so it resolves only against a
    calibration -- which is what makes one block usable at many of them. Fresh
    per call, since the thing under test is whether a caller alters it.
    """
    return DBlock(
        **{
            "name": "recipe",
            "shocks": {"theta": (MeanOneLogNormal, {"sigma": "sigma_theta"})},
            "dynamics": {
                "m": lambda a, theta: a + theta,
                "c": Control(["m"], agent="consumer"),
                "a": lambda m, c: m - c,
                "u": lambda c: c,
            },
            "reward": {"u": "consumer"},
        }
    )


RECIPE_CALIBRATION = {"sigma_theta": 0.1, "beta": 0.9}


@contextmanager
def count_calls(obj, name):
    """Count calls to ``obj.name`` made inside the ``with`` body.

    Yields a dict whose ``"n"`` entry grows by one per call. The attribute is
    shadowed on *obj* for the duration and removed afterwards, so shared
    fixtures are left as they were found.
    """
    counter = {"n": 0}
    real = getattr(obj, name)

    def counting(*args, **kwargs):
        counter["n"] += 1
        return real(*args, **kwargs)

    setattr(obj, name, counting)
    try:
        yield counter
    finally:
        delattr(obj, name)


# Torch runs its own intra-op thread pool. Under xdist that pool is created per
# worker, so the workers oversubscribe the machine and the parallel run gets
# slower rather than faster: measured on a 16-core box, capping to one thread per
# worker ran the suite in 133s against 170s uncapped. Capped only when there IS
# another worker to contend with, so a serial run keeps torch's own threading,
# which is what the heavy training tests are written against.
if os.environ.get("PYTEST_XDIST_WORKER"):
    torch.set_num_threads(1)


def pytest_addoption(parser):
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="run tests marked @pytest.mark.slow (e.g. RL convergence tests)",
    )
    parser.addoption(
        "--runoracle",
        action="store_true",
        default=False,
        help="run tests marked @pytest.mark.oracle (heavy convergence oracles)",
    )


def pytest_collection_modifyitems(config, items):
    """Deselect the two opt-in groups, which are gated for different reasons.

    ``slow`` is deselected because those tests are not wanted by default
    anywhere, CI included. ``oracle`` is deselected only to keep the local loop
    short: the tests are wanted, and CI runs them, so nothing they cover is
    lost by skipping them here.
    """
    gated = [
        ("slow", "--runslow"),
        ("oracle", "--runoracle"),
    ]
    for marker, option in gated:
        if config.getoption(option):
            continue
        skip = pytest.mark.skip(reason=f"need {option} option to run")
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)


case_0: dict[str, Any] = {
    "block": DBlock(
        **{
            "name": "very basic case",
            "dynamics": {
                "c": Control(["a"]),
                "u": lambda c: -((c) ** 2),
            },
            "reward": {"u": "consumer"},
        }
    ),
    "calibration": {"beta": 0.9},
    "optimal_dr": {"c": lambda a: 0},
    "givens": grid.Grid.from_config(
        {
            "a": {"min": 0, "max": 2, "count": 21},
        }
    ),
}
case_0["bp"] = BellmanPeriod(case_0["block"], "beta", case_0["calibration"])

case_1: dict[str, Any] = {
    "block": DBlock(
        **{
            "name": "lr_test_1 - shock",
            "shocks": {
                "theta": (Normal, {"mu": 0, "sigma": 1}),
            },
            "dynamics": {
                "c": Control(["a", "theta"]),
                "a": lambda a, c, theta: a - c + theta,
                "u": lambda theta, c: -((theta - c) ** 2),
            },
            "reward": {"u": "consumer"},
        }
    ),
    "calibration": {"beta": 0.9},
    "optimal_dr": {"c": lambda a, theta: theta},
    "givens": {
        1: grid.Grid.from_config(
            {
                "a": {"min": 0, "max": 1, "count": 7},
                "theta_0": {"min": -1, "max": 1, "count": 7},
            }
        ),
        2: grid.Grid.from_config(
            {
                "a": {"min": 0, "max": 1, "count": 7},
                "theta_0": {"min": -1, "max": 1, "count": 7},
                "theta_1": {"min": -1, "max": 1, "count": 7},
            }
        ),
    },
}
case_1["bp"] = BellmanPeriod(case_1["block"], "beta", case_1["calibration"])

case_2: dict[str, Any] = {
    "block": DBlock(
        **{
            "name": "lr_test_2 - hidden shock",
            "shocks": {
                "theta": (Normal, {"mu": 0, "sigma": 1}),
            },
            "dynamics": {
                "c": Control(["a"]),
                "a": lambda a, c, theta: a - c + theta,
                "u": lambda theta, c: -((theta - c) ** 2),
            },
            "reward": {"u": "consumer"},
        }
    ),
    "calibration": {"beta": 0.9},
    "optimal_dr": {"c": lambda a: 0},
    "givens": grid.Grid.from_config(
        {
            "a": {"min": 0, "max": 1, "count": 5},
            "theta_0": {"min": -1, "max": 1, "count": 5},
        }
    ),
}
case_2["bp"] = BellmanPeriod(case_2["block"], "beta", case_2["calibration"])

case_3: dict[str, Any] = {
    "block": DBlock(
        **{
            "name": "lr_test_3 - two shocks, one hidden",
            "shocks": {
                "theta": (Normal, {"mu": 0, "sigma": 1}),
                "psi": (Normal, {"mu": 0, "sigma": 1}),
            },
            "dynamics": {
                "m": lambda a, theta: a + theta,
                "c": Control(["m"]),
                "a": lambda m, c, psi: m - c + psi,
                "u": lambda m, c: -((m - c) ** 2),
            },
            "reward": {"u": "consumer"},
        }
    ),
    "optimal_dr": {"c": lambda m: m},
    "calibration": {"beta": 0.9},
    "givens": {
        1: grid.Grid.from_config(
            {
                "a": {"min": 0, "max": 1, "count": 5},
                "theta_0": {"min": -1, "max": 1, "count": 5},
                "psi_0": {"min": -1, "max": 1, "count": 5},
            }
        ),
        2: grid.Grid.from_config(
            {
                "a": {"min": 0, "max": 1, "count": 5},
                "theta_0": {"min": -1, "max": 1, "count": 5},
                "psi_0": {"min": -1, "max": 1, "count": 3},
                "theta_1": {"min": -1, "max": 1, "count": 5},
                "psi_1": {"min": -1, "max": 1, "count": 3},
            }
        ),
    },
}
case_3["bp"] = BellmanPeriod(case_3["block"], "beta", case_3["calibration"])

case_4: dict[str, Any] = {
    "block": DBlock(
        **{
            "name": "maliar test - non-trivial ergodic states",
            "shocks": {
                "theta": (Uniform, {"low": -1, "high": 1}),
                "psi": (Uniform, {"low": -1, "high": 1}),
            },
            "dynamics": {
                "c": Control(["g", "m"]),
                "a": lambda m, c: m - c,
                "u": lambda a, g: -((a - g) ** 2),
                "m": lambda a, theta: a + theta,
                "g": lambda g, psi: g + psi,
            },
            "reward": {"u": "consumer"},
        }
    ),
    "optimal_dr": {"c": lambda g, m: g - m},
    "calibration": {"beta": 0.9},
    "givens": {
        2: grid.Grid.from_config(
            {
                "m": {"min": -100, "max": 100, "count": 7},
                "g": {"min": -100, "max": 100, "count": 7},
                "theta_0": {"min": -1, "max": 1, "count": 7},
                "psi_0": {"min": -1, "max": 1, "count": 7},
                "theta_1": {"min": -1, "max": 1, "count": 5},
                "psi_1": {"min": -1, "max": 1, "count": 5},
            }
        ),
    },
}
case_4["bp"] = BellmanPeriod(case_4["block"], "beta", case_4["calibration"])

case_5: dict[str, Any] = {
    "block": DBlock(
        **{
            "name": "double bounded control -- upper bound binds",
            "shocks": {
                "theta": (Normal, {"mu": 0, "sigma": 1}),
            },
            "dynamics": {
                "c": Control(["a"], upper_bound=lambda a: a, lower_bound=lambda a: 0),
                "a": lambda a, c, theta: a - c + 2.72**theta,
                "u": lambda c: c,
            },
            "reward": {"u": "consumer"},
        }
    ),
    "calibration": {"beta": 0.9},
    "optimal_dr": {"c": lambda a: a},
    "givens": grid.Grid.from_config(
        {
            "a": {"min": 0, "max": 1, "count": 5},
            "theta_0": {"min": -1, "max": 1, "count": 5},
        }
    ),
}
case_5["bp"] = BellmanPeriod(case_5["block"], "beta", case_5["calibration"])

case_6: dict[str, Any] = {
    "block": DBlock(
        **{
            "name": "double bounded control -- lower bound binds",
            "shocks": {
                "theta": (Normal, {"mu": 0, "sigma": 1}),
            },
            "dynamics": {
                "c": Control(
                    ["a"], upper_bound=lambda a: 2 * a, lower_bound=lambda a: a
                ),
                "a": lambda a, c, theta: a + 2.72**theta,
                "u": lambda c: -c,
            },
            "reward": {"u": "consumer"},
        }
    ),
    "calibration": {"beta": 0.9},
    "optimal_dr": {"c": lambda a: a},
    "givens": grid.Grid.from_config(
        {
            "a": {"min": 0, "max": 1, "count": 5},
            "theta_0": {"min": -1, "max": 1, "count": 5},
        }
    ),
}
case_6["bp"] = BellmanPeriod(case_6["block"], "beta", case_6["calibration"])

case_7: dict[str, Any] = {
    "block": DBlock(
        **{
            "name": "lower bounded control only",
            "shocks": {
                "theta": (Normal, {"mu": 0, "sigma": 1}),
            },
            "dynamics": {
                "c": Control(["a"], lower_bound=lambda a: 1),
                "a": lambda a, c, theta: a + 2.72**theta - c,
                "u": lambda c: -c,
            },
            "reward": {"u": "consumer"},
        }
    ),
    "calibration": {"beta": 0.9},
    "optimal_dr": {"c": lambda a: 1},
    "givens": grid.Grid.from_config(
        {
            "a": {"min": 0, "max": 1, "count": 5},
            "theta_0": {"min": -1, "max": 1, "count": 5},
        }
    ),
}
case_7["bp"] = BellmanPeriod(case_7["block"], "beta", case_7["calibration"])

case_8: dict[str, Any] = {
    "block": DBlock(
        **{
            "name": "upper bounded control only",
            "shocks": {
                "theta": (Normal, {"mu": 0, "sigma": 1}),
            },
            "dynamics": {
                "c": Control(["a"], upper_bound=lambda a: a),
                "a": lambda a, c, theta: a + 2.72**theta - c,
                "u": lambda c: c,
            },
            "reward": {"u": "consumer"},
        }
    ),
    "calibration": {"beta": 0.9},
    "optimal_dr": {"c": lambda a: a},
    "givens": grid.Grid.from_config(
        {
            "a": {"min": 0, "max": 1, "count": 5},
            "theta_0": {"min": -1, "max": 1, "count": 5},
        }
    ),
}
case_8["bp"] = BellmanPeriod(case_8["block"], "beta", case_8["calibration"])

case_9: dict[str, Any] = {
    "block": DBlock(
        **{
            "name": "empty information set",
            "dynamics": {
                "a": lambda a: a,
                "c": Control([]),
                "u": lambda c: -((c - 3) ** 2),
            },
            "reward": {"u": "consumer"},
        }
    ),
    "calibration": {"beta": 0.9},
    "optimal_dr": {"c": lambda: 3},
    "givens": grid.Grid.from_config(
        {
            "a": {"min": 0, "max": 2, "count": 21},
        }
    ),
}
case_9["bp"] = BellmanPeriod(case_9["block"], "beta", case_9["calibration"])

case_10: dict[str, Any] = {
    "block": DBlock(
        **{
            "name": "multi control case",
            "dynamics": {
                "c": Control(["a"], agent="agent"),
                "d": Control([], agent="agent"),
                "u": lambda a, c, d, k: -((a - c) ** 2) - (k - d) ** 2,
            },
            "reward": {"u": "agent"},
        }
    ),
    "calibration": {"k": 3, "beta": 0.9},
    "optimal_dr": {"c": lambda a: a, "d": lambda: 3},
    "givens": grid.Grid.from_config(
        {
            "a": {"min": -2, "max": 2, "count": 11},
        }
    ),
}
case_10["bp"] = BellmanPeriod(case_10["block"], "beta", case_10["calibration"])

case_11: dict[str, Any] = {
    "block": DBlock(
        **{
            "name": "non-trivial continuation value",
            "shocks": {
                "theta": (Normal, {"mu": 0, "sigma": 1}),
            },
            "dynamics": {
                "u": lambda a, b: -((a - b) ** 2),
                "c": Control(["a", "theta"], agent="agent"),
                "a": lambda a, theta: a + theta,
                "b": lambda c: c,
            },
            "reward": {"u": "agent"},
        }
    ),
    "optimal_dr": {"c": lambda a, theta: a + theta},
    "givens": grid.Grid.from_config(
        {
            "a": {"min": -2, "max": 2, "count": 11},
            "b": {"min": -2, "max": 2, "count": 11},
            "theta_0": {"min": -1, "max": 1, "count": 5},
            "theta_1": {"min": -1, "max": 1, "count": 5},
        }
    ),
}
case_11["bp"] = BellmanPeriod(case_11["block"], "beta", {"beta": 0.9})

# The smallest model with an entity class, an agent role and an aggregation.
# Unlike case_0 .. case_11 it carries no ``bp``: the model has a crossing, so
# each firm's optimal quantity depends on what the others chose, which is not a
# dynamic programming problem. Its decision rules are supplied, not solved for.
case_12: dict[str, Any] = {
    "block": cournot.cournot_block,
    "calibration": cournot.collusion_calibration(),
    "supplied_dr": {"q": cournot.profile_rules(cournot.PROFILES["cournot-nash"])},
    "signatures": {
        "c": frozenset({"firm"}),
        "q": frozenset({"firm"}),
        "Q": frozenset(),
        "P": frozenset(),
        "u": frozenset({"firm"}),
    },
    "crossings": {"Q": [("q", frozenset({"firm"}), frozenset())]},
    "agent_populations": {"firm": "firm"},
}
