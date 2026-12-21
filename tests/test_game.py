"""Tests for finite two-player mixed-strategy equilibrium solving."""

import numpy as np
import pytest

from skagent.algos.game import (
    BimatrixEquilibrium,
    BimatrixResult,
    BimatrixSolver,
    solve_bimatrix,
)
from skagent.block import Control, DBlock, Entity
from skagent.distributions import DiscreteDistribution, Uniform
from skagent.ground import Discretized, GroundedBlock, Sampled
from skagent.simulation.monte_carlo import Simulator


def matrix_game(
    row_payoff, column_payoff, *, randomize=True, actions=None, observations=()
):
    """Build a block whose rewards are the entries of two payoff matrices."""
    row_payoff = np.asarray(row_payoff, dtype=float)
    column_payoff = np.asarray(column_payoff, dtype=float)
    if actions is None:
        row_actions = tuple(range(row_payoff.shape[0]))
        column_actions = tuple(range(row_payoff.shape[1]))
    else:
        row_actions, column_actions = actions
    row_index = {action: index for index, action in enumerate(row_actions)}
    column_index = {action: index for index, action in enumerate(column_actions)}

    def row_utility(row, column):
        rows = np.vectorize(row_index.__getitem__)(row)
        columns = np.vectorize(column_index.__getitem__)(column)
        return row_payoff[rows, columns]

    def column_utility(row, column):
        rows = np.vectorize(row_index.__getitem__)(row)
        columns = np.vectorize(column_index.__getitem__)(column)
        return column_payoff[rows, columns]

    return DBlock(
        name="matrix_game",
        dynamics={
            "row": Control(
                list(observations),
                agent="row_player",
                action_space=row_actions,
                randomize=randomize,
            ),
            "column": Control(
                list(observations),
                agent="column_player",
                action_space=column_actions,
                randomize=randomize,
            ),
            "row_utility": row_utility,
            "column_utility": column_utility,
        },
        reward={
            "row_utility": "row_player",
            "column_utility": "column_player",
        },
    )


MATCHING_PENNIES = np.array([[1.0, -1.0], [-1.0, 1.0]])
RPS = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])
SHAPLEY_ROW = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
SHAPLEY_COLUMN = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
PRISONERS_ROW = np.array([[3.0, 0.0], [5.0, 1.0]])
PRISONERS_COLUMN = np.array([[3.0, 5.0], [0.0, 1.0]])


def solve(row_payoff, column_payoff, **kwargs):
    block = matrix_game(row_payoff, column_payoff, **kwargs)
    solver = BimatrixSolver(GroundedBlock(block, {}))
    return block, solver, solver.solve()


@pytest.mark.parametrize(
    ("row_payoff", "column_payoff", "expected"),
    [
        (MATCHING_PENNIES, -MATCHING_PENNIES, [0.5, 0.5]),
        (RPS, -RPS, [1 / 3, 1 / 3, 1 / 3]),
        (SHAPLEY_ROW, SHAPLEY_COLUMN, [1 / 3, 1 / 3, 1 / 3]),
    ],
)
def test_unique_mixed_equilibria(row_payoff, column_payoff, expected):
    _, _, result = solve(row_payoff, column_payoff)

    assert isinstance(result, BimatrixResult)
    equilibrium = result.unique_equilibrium()

    assert result.exhaustive
    np.testing.assert_allclose(equilibrium.probabilities[0], expected, atol=1e-9)
    np.testing.assert_allclose(equilibrium.probabilities[1], expected, atol=1e-9)
    assert max(equilibrium.normalized_deviation_gains) <= result.tolerance


def test_payoff_matrices_come_from_the_block_outcomes():
    block = matrix_game(RPS, -RPS)
    solver = BimatrixSolver(GroundedBlock(block, {}))

    row, column = solver.payoff_matrices()

    np.testing.assert_array_equal(row, RPS)
    np.testing.assert_array_equal(column, -RPS)


def test_matrix_solver_accepts_continuation_adjusted_payoffs_directly():
    continuation = np.array([[0.5, -0.5], [-0.5, 0.5]])

    result = solve_bimatrix(
        MATCHING_PENNIES + continuation,
        -MATCHING_PENNIES - continuation,
    )

    equilibrium = result.unique_equilibrium()
    np.testing.assert_allclose(equilibrium.probabilities[0], [0.5, 0.5])
    np.testing.assert_allclose(equilibrium.probabilities[1], [0.5, 0.5])


@pytest.mark.parametrize(
    ("row", "column", "message"),
    [
        ([[1, 2]], [[1], [2]], "same shape"),
        ([1, 2], [1, 2], "two-dimensional"),
        ([[1, np.inf]], [[1, 2]], "finite"),
    ],
)
def test_matrix_solver_validates_payoff_arrays(row, column, message):
    with pytest.raises(ValueError, match=message):
        solve_bimatrix(row, column)


def test_positive_affine_payoff_scaling_does_not_change_the_equilibrium():
    _, _, result = solve(1_000_000 * RPS - 17, 0.001 * -RPS + 42)

    equilibrium = result.unique_equilibrium()

    np.testing.assert_allclose(equilibrium.probabilities[0], [1 / 3] * 3)
    np.testing.assert_allclose(equilibrium.probabilities[1], [1 / 3] * 3)
    assert max(equilibrium.normalized_deviation_gains) <= result.tolerance


def test_noncontiguous_action_labels_are_preserved_in_returned_policies():
    block, solver, result = solve(
        MATCHING_PENNIES,
        -MATCHING_PENNIES,
        actions=((10, 20), (30, 40)),
    )
    policies = solver.as_policies(result.unique_equilibrium())
    simulation = Simulator({}, block, policies, {}, seed=11, sample_count=200, T_sim=1)
    simulation.initialize_sim()

    history = simulation.simulate()

    assert set(np.asarray(history["row"]).ravel()) == {10.0, 20.0}
    assert set(np.asarray(history["column"]).ravel()) == {30.0, 40.0}


def test_prisoners_dilemma_has_the_pure_mutual_defection_equilibrium():
    _, solver, result = solve(PRISONERS_ROW, PRISONERS_COLUMN, randomize=False)

    equilibrium = result.unique_equilibrium()

    np.testing.assert_array_equal(equilibrium.probabilities[0], [0.0, 1.0])
    np.testing.assert_array_equal(equilibrium.probabilities[1], [0.0, 1.0])
    assert equilibrium.expected_payoffs == pytest.approx((1.0, 1.0))
    policies = solver.as_policies(equilibrium)
    assert policies["row"]() == 1.0
    assert policies["column"]() == 1.0


def test_multiple_isolated_equilibria_are_returned_without_selection():
    row = np.array([[2.0, 0.0], [0.0, 1.0]])
    column = np.array([[1.0, 0.0], [0.0, 2.0]])
    _, _, result = solve(row, column)

    assert result.exhaustive
    assert len(result.equilibria) == 3
    with pytest.raises(RuntimeError, match="exactly one"):
        result.unique_equilibrium()


def test_continuum_returns_verified_representatives_but_not_uniqueness():
    row = np.array([[1.0, 0.0], [1.0, 0.0]])
    column = np.array([[1.0, 0.0], [1.0, 0.0]])
    _, _, result = solve(row, column)

    assert not result.exhaustive
    assert result.equilibria
    assert any("continuum" in message for message in result.diagnostics)
    assert all(
        max(equilibrium.normalized_deviation_gains) <= result.tolerance
        for equilibrium in result.equilibria
    )
    with pytest.raises(RuntimeError, match="not exhaustive"):
        result.unique_equilibrium()


def test_degenerate_unequal_supports_are_verified_conservatively():
    row = np.array([[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]])
    column = -row
    _, _, result = solve(row, column)

    assert not result.exhaustive
    assert any(
        np.count_nonzero(equilibrium.probabilities[0])
        != np.count_nonzero(equilibrium.probabilities[1])
        for equilibrium in result.equilibria
    )
    assert all(
        max(equilibrium.normalized_deviation_gains) <= result.tolerance
        for equilibrium in result.equilibria
    )


def test_solved_rps_policies_execute_through_private_randomizers():
    block, solver, result = solve(RPS, -RPS)
    policies = solver.as_policies(result.unique_equilibrium())
    simulation = Simulator(
        {}, block, policies, {}, seed=7, sample_count=10_000, T_sim=1
    )
    simulation.initialize_sim()

    history = simulation.simulate()

    for decision in ("row", "column"):
        frequencies = (
            np.bincount(np.asarray(history[decision]).astype(int).ravel(), minlength=3)
            / 10_000
        )
        np.testing.assert_allclose(frequencies, [1 / 3] * 3, atol=0.025)


def test_fixed_observations_and_arrival_states_produce_executable_policies():
    block = matrix_game(MATCHING_PENNIES, -MATCHING_PENNIES, observations=("state",))

    solver = BimatrixSolver(GroundedBlock(block, {}), states={"state": 4})
    result = solver.solve()
    policies = solver.as_policies(result.unique_equilibrium())
    values = block.transition(
        {"state": 4, "row_noise": 0.2, "column_noise": 0.8}, policies
    )

    assert values["row"] in {0, 1}
    assert values["column"] in {0, 1}
    with pytest.raises(Exception, match="different observation cell"):
        block.transition(
            {"state": 4 + 1e-12, "row_noise": 0.2, "column_noise": 0.8},
            policies,
        )


def test_public_state_changes_the_extracted_payoff_matrices():
    def payoff(row, column, public_state):
        return (
            public_state
            * MATCHING_PENNIES[
                np.asarray(row, dtype=int), np.asarray(column, dtype=int)
            ]
        )

    block = DBlock(
        dynamics={
            "row": Control(
                ["public_state"],
                agent="row_player",
                action_space={0, 1},
                randomize=True,
            ),
            "column": Control(
                ["public_state"],
                agent="column_player",
                action_space={0, 1},
                randomize=True,
            ),
            "row_utility": payoff,
            "column_utility": lambda row, column, public_state: -payoff(
                row, column, public_state
            ),
        },
        reward={"row_utility": "row_player", "column_utility": "column_player"},
    )

    solver = BimatrixSolver(GroundedBlock(block, {}), states={"public_state": 2.0})

    row, column = solver.payoff_matrices()
    np.testing.assert_array_equal(row, 2 * MATCHING_PENNIES)
    np.testing.assert_array_equal(column, -2 * MATCHING_PENNIES)


@pytest.mark.parametrize("randomize", [False, True])
def test_pure_policies_accept_fixed_observations(randomize):
    block = matrix_game(
        PRISONERS_ROW,
        PRISONERS_COLUMN,
        randomize=randomize,
        observations=("state",),
    )
    solver = BimatrixSolver(GroundedBlock(block, {}), states={"state": 4})
    result = solver.solve()
    pre = {"state": 4}
    if randomize:
        pre.update(row_noise=0.2, column_noise=0.8)

    values = block.transition(pre, solver.as_policies(result.unique_equilibrium()))

    assert values["row"] == 1
    assert values["column"] == 1


@pytest.mark.parametrize(
    "measure",
    [Discretized(), Sampled(500, rng=np.random.default_rng(9))],
)
def test_authored_shocks_are_integrated_by_an_explicit_measure(measure):
    block = matrix_game(MATCHING_PENNIES, -MATCHING_PENNIES)
    block.shocks["chance"] = DiscreteDistribution([-1.0, 1.0], [0.5, 0.5])
    original = block.dynamics["row_utility"]
    block.dynamics["row_utility"] = (
        lambda row, column, chance: original(row, column) + chance
    )

    solver = BimatrixSolver(GroundedBlock(block, {}), measure=measure)
    result = solver.solve()

    equilibrium = result.unique_equilibrium()
    np.testing.assert_allclose(equilibrium.probabilities[0], [0.5, 0.5])
    np.testing.assert_allclose(equilibrium.probabilities[1], [0.5, 0.5])
    assert solver.expectation_axis in {"nodes", "samples"}
    assert solver.expectation_size > 0


def test_action_dependent_shocks_change_the_extracted_game():
    def base(row, column):
        return MATCHING_PENNIES[
            np.asarray(row, dtype=int), np.asarray(column, dtype=int)
        ]

    block = DBlock(
        shocks={"chance": DiscreteDistribution([0.0, 2.0], [0.5, 0.5])},
        dynamics={
            "row": Control([], agent="row_player", action_space={0, 1}),
            "column": Control([], agent="column_player", action_space={0, 1}),
            "row_utility": lambda row, column, chance: base(row, column) + chance * row,
            "column_utility": lambda row, column, chance: -base(row, column)
            + chance * column,
        },
        reward={"row_utility": "row_player", "column_utility": "column_player"},
    )
    solver = BimatrixSolver(GroundedBlock(block, {}), measure=Discretized())

    row, column = solver.payoff_matrices()

    np.testing.assert_allclose(row, MATCHING_PENNIES + [[0, 0], [1, 1]])
    np.testing.assert_allclose(column, -MATCHING_PENNIES + [[0, 1], [0, 1]])


def test_expectation_measure_must_use_the_ground_measure_interface():
    block = matrix_game(MATCHING_PENNIES, -MATCHING_PENNIES)

    with pytest.raises(TypeError, match="ground.Measure"):
        BimatrixSolver(GroundedBlock(block, {}), measure=object())


def test_entity_axes_are_refused_before_scalar_payoffs_are_assumed():
    block = DBlock(
        entity=Entity("person"),
        dynamics={
            "row": Control([], agent="row_player", action_space={0, 1}),
            "column": Control([], agent="column_player", action_space={0, 1}),
            "row_utility": lambda row, column: row - column,
            "column_utility": lambda row, column: column - row,
        },
        reward={"row_utility": "row_player", "column_utility": "column_player"},
    )

    with pytest.raises(ValueError, match="entity axes"):
        BimatrixSolver(GroundedBlock(block, {"person": 2}))


def test_private_randomizer_cannot_also_determine_payoffs():
    block = DBlock(
        dynamics={
            "row": Control([], agent="row_player", action_space={0, 1}, randomize=True),
            "column": Control(
                [], agent="column_player", action_space={0, 1}, randomize=True
            ),
            "row_utility": lambda row, column, row_noise: row - column + row_noise,
            "column_utility": lambda row, column: column - row,
        },
        reward={"row_utility": "row_player", "column_utility": "column_player"},
    )

    with pytest.raises(ValueError, match="owning controls"):
        BimatrixSolver(GroundedBlock(block, {}), measure=Discretized())


def test_payoff_irrelevant_dynamic_may_read_a_private_randomizer():
    block = matrix_game(MATCHING_PENNIES, -MATCHING_PENNIES)
    block.dynamics["diagnostic"] = lambda row_noise: row_noise

    solver = BimatrixSolver(GroundedBlock(block, {}))

    equilibrium = solver.solve().unique_equilibrium()
    np.testing.assert_allclose(equilibrium.probabilities[0], [0.5, 0.5])
    np.testing.assert_allclose(equilibrium.probabilities[1], [0.5, 0.5])


def test_internally_computed_invariant_observations_produce_executable_policies():
    block = matrix_game(
        MATCHING_PENNIES,
        -MATCHING_PENNIES,
        observations=("public_signal",),
    )
    block.dynamics = {
        "constant_source": lambda: 4.0,
        "public_signal": lambda constant_source: constant_source,
        **block.dynamics,
    }
    solver = BimatrixSolver(GroundedBlock(block, {}))

    policies = solver.as_policies(solver.solve().unique_equilibrium())
    values = block.transition({"row_noise": 0.2, "column_noise": 0.8}, policies)

    assert values["public_signal"] == 4.0
    assert values["row"] in {0, 1}
    assert values["column"] in {0, 1}


def test_computed_observation_must_be_invariant_across_expectation_nodes():
    block = matrix_game(
        MATCHING_PENNIES,
        -MATCHING_PENNIES,
        observations=("public_signal",),
    )
    block.shocks["chance"] = DiscreteDistribution([0.0, 1.0], [0.5, 0.5])
    block.dynamics = {
        "public_signal": lambda chance: chance,
        **block.dynamics,
    }
    with pytest.raises(ValueError, match="depends on varying model inputs"):
        BimatrixSolver(GroundedBlock(block, {}), measure=Discretized())


def test_sampled_equality_does_not_establish_observation_invariance():
    block = matrix_game(
        MATCHING_PENNIES,
        -MATCHING_PENNIES,
        observations=("public_signal",),
    )
    block.shocks["chance"] = Uniform()
    block.dynamics = {"public_signal": lambda chance: chance, **block.dynamics}

    # One sampled draw is necessarily constant in the realized sample. The
    # declared dependency still proves that the observation can vary.
    with pytest.raises(ValueError, match=r"varying model inputs \['chance'\]"):
        BimatrixSolver(
            GroundedBlock(block, {}),
            measure=Sampled(1, rng=np.random.default_rng(8)),
        )


def test_computed_observation_must_be_invariant_across_action_profiles():
    block = DBlock(
        dynamics={
            "row": Control([], agent="p1", action_space={0, 1}, randomize=True),
            "public_signal": lambda row: row,
            "column": Control(
                ["public_signal"],
                agent="p2",
                action_space={0, 1},
                randomize=True,
            ),
            "u1": lambda row, column: MATCHING_PENNIES[
                np.asarray(row, dtype=int), np.asarray(column, dtype=int)
            ],
            "u2": lambda row, column: -MATCHING_PENNIES[
                np.asarray(row, dtype=int), np.asarray(column, dtype=int)
            ],
        },
        reward={"u1": "p1", "u2": "p2"},
    )
    with pytest.raises(ValueError, match="depends on varying model inputs"):
        BimatrixSolver(GroundedBlock(block, {}))


@pytest.mark.parametrize("bad_tolerance", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_solve_bimatrix_requires_finite_positive_tolerances(bad_tolerance):
    with pytest.raises(ValueError, match="tolerance must be finite and positive"):
        solve_bimatrix(
            MATCHING_PENNIES,
            -MATCHING_PENNIES,
            tolerance=bad_tolerance,
        )

    with pytest.raises(
        ValueError, match="support_tolerance must be finite and positive"
    ):
        solve_bimatrix(
            MATCHING_PENNIES,
            -MATCHING_PENNIES,
            support_tolerance=bad_tolerance,
        )


@pytest.mark.parametrize("bad_tolerance", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_bimatrix_solver_requires_finite_positive_tolerances(bad_tolerance):
    block = matrix_game(MATCHING_PENNIES, -MATCHING_PENNIES)

    with pytest.raises(ValueError, match="tolerance must be finite and positive"):
        BimatrixSolver(GroundedBlock(block, {}), tolerance=bad_tolerance)

    with pytest.raises(
        ValueError, match="support_tolerance must be finite and positive"
    ):
        BimatrixSolver(GroundedBlock(block, {}), support_tolerance=bad_tolerance)


@pytest.mark.parametrize("bad_tolerance", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_policy_conversion_requires_a_finite_positive_tolerance(bad_tolerance):
    _, solver, result = solve(MATCHING_PENNIES, -MATCHING_PENNIES)

    with pytest.raises(ValueError, match="tolerance must be finite and positive"):
        solver.as_policies(result.unique_equilibrium(), tolerance=bad_tolerance)


@pytest.mark.parametrize("bad_tolerance", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_categorical_sampling_requires_a_finite_positive_tolerance(bad_tolerance):
    from skagent.algos.game import _CategoricalSampler

    with pytest.raises(ValueError, match="tolerance must be finite and positive"):
        _CategoricalSampler([0, 1], [0.5, 0.5], tolerance=bad_tolerance)


@pytest.mark.parametrize(
    ("probabilities", "message"),
    [
        (([0.5, np.nan], [0.5, 0.5]), "finite and nonnegative"),
        (([-0.1, 1.1], [0.5, 0.5]), "finite and nonnegative"),
        (([0.4, 0.4], [0.5, 0.5]), "sum to one"),
    ],
)
def test_as_policies_validates_probability_distributions(probabilities, message):
    _, solver, result = solve(MATCHING_PENNIES, -MATCHING_PENNIES)
    original = result.unique_equilibrium()
    invalid = BimatrixEquilibrium(
        probabilities=tuple(np.asarray(p) for p in probabilities),
        expected_payoffs=original.expected_payoffs,
        deviation_gains=original.deviation_gains,
        normalized_deviation_gains=original.normalized_deviation_gains,
    )

    with pytest.raises(ValueError, match=message):
        solver.as_policies(invalid)


def test_as_policies_rejects_an_equilibrium_from_another_same_sized_game():
    _, matching_solver, _ = solve(MATCHING_PENNIES, -MATCHING_PENNIES)
    _, _, prisoners_result = solve(PRISONERS_ROW, PRISONERS_COLUMN, randomize=False)

    with pytest.raises(ValueError, match="not an equilibrium of this game"):
        matching_solver.as_policies(prisoners_result.unique_equilibrium())


def test_mixed_policy_requires_a_randomized_control():
    _, solver, result = solve(MATCHING_PENNIES, -MATCHING_PENNIES, randomize=False)

    with pytest.raises(ValueError, match="randomize=True"):
        solver.as_policies(result.unique_equilibrium())


@pytest.mark.parametrize("bad_payoff", [np.array([1.0, 2.0]), np.nan])
def test_block_payoffs_must_be_scalar_and_finite(bad_payoff):
    block = DBlock(
        dynamics={
            "row": Control([], agent="p1", action_space={0, 1}),
            "column": Control([], agent="p2", action_space={0, 1}),
            "u1": lambda row: bad_payoff,
            "u2": lambda column: column,
        },
        reward={"u1": "p1", "u2": "p2"},
    )

    with pytest.raises(ValueError, match="non-scalar or non-finite"):
        BimatrixSolver(GroundedBlock(block, {})).payoff_matrices()


def test_sampled_vector_payoff_is_not_silently_averaged_to_a_scalar():
    block = DBlock(
        shocks={"chance": Uniform()},
        dynamics={
            "row": Control([], agent="p1", action_space={0, 1}),
            "column": Control([], agent="p2", action_space={0, 1}),
            "u1": lambda row, chance: np.stack((chance + row, chance - row)),
            "u2": lambda column: column,
        },
        reward={"u1": "p1", "u2": "p2"},
    )
    solver = BimatrixSolver(
        GroundedBlock(block, {}),
        measure=Sampled(8, rng=np.random.default_rng(3)),
    )

    with pytest.raises(ValueError, match="non-scalar payoff"):
        solver.payoff_matrices()


def test_more_than_two_controls_reports_the_adapter_boundary():
    block = DBlock(
        dynamics={
            "first": Control([], agent="p1", action_space={0, 1}),
            "second": Control([], agent="p2", action_space={0, 1}),
            "third": Control([], agent="p1", action_space={0, 1}),
            "u1": lambda first, third: first + third,
            "u2": lambda second: second,
        },
        reward={"u1": "p1", "u2": "p2"},
    )

    with pytest.raises(ValueError, match="exactly two controls"):
        BimatrixSolver(GroundedBlock(block, {}))


def test_missing_control_attribution_is_reported():
    block = DBlock(
        dynamics={
            "row": Control([], action_space={0, 1}),
            "column": Control([], agent="p2", action_space={0, 1}),
            "u1": lambda row: row,
            "u2": lambda column: column,
        },
        reward={"u1": "p1", "u2": "p2"},
    )

    with pytest.raises(ValueError, match="no agent attribution"):
        BimatrixSolver(GroundedBlock(block, {}))


@pytest.mark.parametrize(
    ("block", "message"),
    [
        (
            DBlock(
                dynamics={
                    "row": Control([], agent="p1", action_space={0, 1}),
                    "utility": lambda row: row,
                },
                reward={"utility": "p1"},
            ),
            "exactly two controls",
        ),
        (
            DBlock(
                dynamics={
                    "row": Control(["state"], agent="p1", action_space={0, 1}),
                    "column": Control([], agent="p2", action_space={0, 1}),
                    "u1": lambda row: row,
                    "u2": lambda column: column,
                },
                reward={"u1": "p1", "u2": "p2"},
            ),
            "values are required for arrival states",
        ),
        (
            DBlock(
                shocks={"chance": Uniform()},
                dynamics={
                    "row": Control([], agent="p1", action_space={0, 1}),
                    "column": Control([], agent="p2", action_space={0, 1}),
                    "u1": lambda row: row,
                    "u2": lambda column: column,
                },
                reward={"u1": "p1", "u2": "p2"},
            ),
            "authored shocks",
        ),
        (
            DBlock(
                dynamics={
                    "row": Control([], agent="player", action_space={0, 1}),
                    "column": Control([], agent="player", action_space={0, 1}),
                    "utility": lambda row, column: row + column,
                },
                reward={"utility": "player"},
            ),
            "two distinct paid agents",
        ),
        (
            DBlock(
                dynamics={
                    "row": Control([], agent="p1"),
                    "column": Control([], agent="p2", action_space={0, 1}),
                    "u1": lambda row: row,
                    "u2": lambda column: column,
                },
                reward={"u1": "p1", "u2": "p2"},
            ),
            "finite action_space",
        ),
    ],
)
def test_unsupported_model_structures_report_the_boundary(block, message):
    with pytest.raises(ValueError, match=message):
        BimatrixSolver(GroundedBlock(block, {}))
