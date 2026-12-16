"""Mixed Nash equilibria of finite two-player games.

The matrix-level :func:`solve_bimatrix` function has no model assumptions. The
:class:`BimatrixSolver` adapter constructs those matrices from a grounded block
and turns their equilibria into executable decision rules.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import linprog

from skagent.algos.vfi import get_action_rule
from skagent.ground import GroundedBlock, Measure, Sampled
from skagent.rule import extract_dependencies

__all__ = [
    "BimatrixEquilibrium",
    "BimatrixResult",
    "BimatrixSolver",
    "solve_bimatrix",
]


def _positive_tolerance(value, name):
    """Return *value* as a finite positive float."""
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be finite and positive") from error
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


class _CategoricalSampler:
    """Choose a legal action from a private uniform draw.

    Parameters
    ----------
    actions : array-like
        The action labels, in the order their probabilities are given.
    probabilities : array-like
        One probability per action. Values must be finite, nonnegative and sum
        to one.
    tolerance : float, default=1e-12
        Finite positive absolute tolerance used when validating the probability
        sum.
    """

    def __init__(self, actions, probabilities, *, tolerance=1e-12):
        tolerance = _positive_tolerance(tolerance, "tolerance")
        actions = np.asarray(actions, dtype=float)
        probabilities = np.asarray(probabilities, dtype=float)
        if actions.ndim != 1 or probabilities.ndim != 1:
            raise ValueError("actions and probabilities must be one-dimensional")
        if len(actions) == 0 or len(actions) != len(probabilities):
            raise ValueError("there must be one probability per action")
        if len(np.unique(actions)) != len(actions):
            raise ValueError("actions must be distinct")
        if not np.all(np.isfinite(probabilities)):
            raise ValueError("probabilities must be finite")
        if np.any(probabilities < 0):
            raise ValueError("probabilities must be nonnegative")
        if not np.isclose(probabilities.sum(), 1.0, atol=tolerance, rtol=0):
            raise ValueError(
                f"probabilities must sum to one, got {probabilities.sum():.16g}"
            )
        self.actions = actions
        self.probabilities = probabilities / probabilities.sum()
        self._cdf = np.cumsum(self.probabilities)
        self._cdf[-1] = 1.0

    def __call__(self, noise):
        """Return the action selected by uniform draw *noise*."""
        draws = np.asarray(noise, dtype=float)
        if np.any(~np.isfinite(draws)) or np.any((draws < 0) | (draws > 1)):
            raise ValueError("the private uniform draw must lie between zero and one")
        indices = np.searchsorted(self._cdf, draws, side="right")
        indices = np.minimum(indices, len(self.actions) - 1)
        chosen = self.actions[indices]
        return float(chosen) if chosen.ndim == 0 else chosen


class _FixedObservationRule:
    """Run one rule only at the exact public observation cell it was solved at."""

    def __init__(self, observations, rule, *, consumes_noise):
        self.observations = tuple(observations)
        self.rule = rule
        self.consumes_noise = consumes_noise

    def __call__(self, *information):
        expected = len(self.observations) + int(self.consumes_noise)
        if len(information) != expected:
            raise ValueError(
                f"expected {expected} information values, got {len(information)}"
            )
        for actual, solved in zip(information, self.observations):
            # Exact matching preserves the model's information cells. In
            # particular, it does not silently interpolate or merge nearby
            # floating observations.
            if not np.all(np.asarray(actual) == solved):
                raise ValueError(
                    "this policy was solved for a different observation cell"
                )
        return self.rule(information[-1]) if self.consumes_noise else self.rule()


@dataclass(frozen=True)
class BimatrixEquilibrium:
    """One verified mixed Nash equilibrium of a bimatrix game."""

    probabilities: tuple[np.ndarray, np.ndarray]
    expected_payoffs: tuple[float, float]
    deviation_gains: tuple[float, float]
    normalized_deviation_gains: tuple[float, float]

    @property
    def max_deviation_gain(self):
        """The largest unilateral-deviation gain in original payoff units."""
        return max(self.deviation_gains)


@dataclass(frozen=True)
class BimatrixResult:
    """Verified candidates and diagnostics for a finite bimatrix game.

    ``exhaustive`` means that every support pair was classified successfully at
    the requested numerical tolerances and that no continuum was detected. It
    is a numerical statement, not a proof of exact mathematical completeness.
    Every returned candidate is independently verified.
    """

    payoff_matrices: tuple[np.ndarray, np.ndarray]
    equilibria: tuple[BimatrixEquilibrium, ...]
    exhaustive: bool
    diagnostics: tuple[str, ...]
    supports_examined: int
    tolerance: float

    def unique_equilibrium(self):
        """Return the sole candidate after numerically exhaustive enumeration."""
        if not self.exhaustive:
            detail = "; ".join(self.diagnostics) or "completeness was not established"
            raise RuntimeError(
                "cannot establish a unique equilibrium because the result is "
                f"not exhaustive: {detail}"
            )
        if len(self.equilibria) != 1:
            raise RuntimeError(
                f"expected exactly one equilibrium, found {len(self.equilibria)}"
            )
        return self.equilibria[0]


def _normalize_payoffs(payoff):
    low = float(np.min(payoff))
    span = float(np.max(payoff) - low)
    return np.zeros_like(payoff) if span == 0 else (payoff - low) / span


def _supports(size):
    for count in range(1, size + 1):
        yield from combinations(range(size), count)


def _side_problem(payoff, best_responses, mixed_support, *, tolerance):
    """A mixture making *best_responses* optimal against *mixed_support*."""
    best_responses = tuple(best_responses)
    mixed_support = tuple(mixed_support)
    action_count = payoff.shape[0]
    probability_count = len(mixed_support)

    # Variables are the supported probabilities, their common best-response
    # payoff, and the minimum supported probability. Maximizing the last one
    # distinguishes the proposed support from one of its proper faces.
    objective = np.zeros(probability_count + 2)
    objective[-1] = -1.0
    equalities = [np.r_[np.ones(probability_count), 0.0, 0.0]]
    equality_values = [1.0]
    for action in best_responses:
        equalities.append(np.r_[payoff[action, mixed_support], -1.0, 0.0])
        equality_values.append(0.0)

    inequalities = []
    inequality_values = []
    for action in set(range(action_count)) - set(best_responses):
        inequalities.append(np.r_[payoff[action, mixed_support], -1.0, 0.0])
        inequality_values.append(0.0)
    for column in range(probability_count):
        row = np.zeros(probability_count + 2)
        row[column] = -1.0
        row[-1] = 1.0
        inequalities.append(row)
        inequality_values.append(0.0)

    result = linprog(
        objective,
        A_ub=np.asarray(inequalities) if inequalities else None,
        b_ub=np.asarray(inequality_values) if inequalities else None,
        A_eq=np.asarray(equalities),
        b_eq=np.asarray(equality_values),
        bounds=[(0.0, 1.0)] * probability_count + [(None, None), (0.0, 1.0)],
        method="highs",
        options={
            "primal_feasibility_tolerance": max(tolerance / 10, 1e-10),
            "dual_feasibility_tolerance": max(tolerance / 10, 1e-10),
        },
    )
    return result, equalities, equality_values, inequalities, inequality_values


def _coordinate_ranges(
    equalities,
    equality_values,
    inequalities,
    inequality_values,
    probability_count,
    *,
    support_tolerance,
    tolerance,
):
    """Whether a feasible support region contains materially different mixes."""
    # Drop the minimum-probability variable used by the margin solve and keep
    # every proposed support action away from zero. Boundary equilibria are
    # represented by their smaller supports.
    A_eq = np.asarray(equalities)[:, :-1]
    A_ub = np.asarray(inequalities)[:, :-1] if inequalities else None
    bounds = [(support_tolerance, 1.0)] * probability_count + [(None, None)]
    options = {
        "primal_feasibility_tolerance": max(tolerance / 10, 1e-10),
        "dual_feasibility_tolerance": max(tolerance / 10, 1e-10),
    }
    ranges = []
    for coordinate in range(probability_count):
        objective = np.zeros(probability_count + 1)
        objective[coordinate] = 1.0
        low = linprog(
            objective,
            A_ub=A_ub,
            b_ub=np.asarray(inequality_values) if inequalities else None,
            A_eq=A_eq,
            b_eq=np.asarray(equality_values),
            bounds=bounds,
            method="highs",
            options=options,
        )
        high = linprog(
            -objective,
            A_ub=A_ub,
            b_ub=np.asarray(inequality_values) if inequalities else None,
            A_eq=A_eq,
            b_eq=np.asarray(equality_values),
            bounds=bounds,
            method="highs",
            options=options,
        )
        if not low.success or not high.success:
            return None
        ranges.append(-high.fun - low.fun)
    return max(ranges, default=0.0) > tolerance


def solve_bimatrix(
    row_payoff, column_payoff, *, tolerance=1e-8, support_tolerance=1e-10
):
    """Find mixed Nash equilibria of a finite two-player payoff matrix.

    This calculation is independent of scikit-agent blocks. A dynamic solver
    can therefore pass stage payoffs after adding continuation values, while
    :class:`BimatrixSolver` supplies matrices evaluated from a one-shot block.

    Parameters
    ----------
    row_payoff, column_payoff : array-like
        Scalar payoffs for the row and column player at every action profile.
        Both must be finite two-dimensional arrays of the same nonempty shape.
    tolerance : float, default=1e-8
        Finite positive maximum normalized unilateral-deviation gain accepted
        as equilibrium.
    support_tolerance : float, default=1e-10
        Finite positive smallest probability treated as positive support
        membership. Must be smaller than ``tolerance``.

    Returns
    -------
    BimatrixResult
        Numerically verified candidates and enumeration diagnostics.
    """
    tolerance = _positive_tolerance(tolerance, "tolerance")
    support_tolerance = _positive_tolerance(support_tolerance, "support_tolerance")
    if support_tolerance >= tolerance:
        raise ValueError("support_tolerance must be smaller than tolerance")
    payoff_matrices = tuple(
        np.asarray(matrix, dtype=float) for matrix in (row_payoff, column_payoff)
    )
    if any(matrix.ndim != 2 or matrix.size == 0 for matrix in payoff_matrices):
        raise ValueError("payoff matrices must be nonempty and two-dimensional")
    if payoff_matrices[0].shape != payoff_matrices[1].shape:
        raise ValueError("payoff matrices must have the same shape")
    if any(not np.all(np.isfinite(matrix)) for matrix in payoff_matrices):
        raise ValueError("payoff matrices must contain only finite values")

    normalized = tuple(_normalize_payoffs(matrix) for matrix in payoff_matrices)
    found = []
    diagnostics = []
    exhaustive = True
    examined = 0

    for row_support in _supports(payoff_matrices[0].shape[0]):
        for column_support in _supports(payoff_matrices[0].shape[1]):
            examined += 1
            q_result = _side_problem(
                normalized[0], row_support, column_support, tolerance=tolerance
            )
            p_result = _side_problem(
                normalized[1].T, column_support, row_support, tolerance=tolerance
            )
            q_lp, *q_system = q_result
            p_lp, *p_system = p_result
            statuses = (p_lp.status, q_lp.status)
            if any(status not in (0, 2) for status in statuses):
                exhaustive = False
                diagnostics.append(
                    f"support {(row_support, column_support)} had LP statuses "
                    f"{statuses}"
                )
                continue
            if not p_lp.success or not q_lp.success:
                continue

            margins = (p_lp.x[-1], q_lp.x[-1])
            if any(margin <= support_tolerance for margin in margins):
                # A feasible support that touches the numerical boundary may
                # represent a smaller support or an equilibrium we cannot
                # classify reliably. Never claim exhaustive enumeration here.
                if any(margin >= 0 for margin in margins):
                    exhaustive = False
                    diagnostics.append(
                        f"support {(row_support, column_support)} lies within "
                        "the numerical support boundary"
                    )
                continue

            p = np.zeros(payoff_matrices[0].shape[0])
            q = np.zeros(payoff_matrices[0].shape[1])
            p[list(row_support)] = p_lp.x[: len(row_support)]
            q[list(column_support)] = q_lp.x[: len(column_support)]
            p = np.clip(p, 0, None) / np.clip(p, 0, None).sum()
            q = np.clip(q, 0, None) / np.clip(q, 0, None).sum()

            row_normalized = float(np.max(normalized[0] @ q) - p @ normalized[0] @ q)
            column_normalized = float(np.max(p @ normalized[1]) - p @ normalized[1] @ q)
            if max(row_normalized, column_normalized) > tolerance:
                exhaustive = False
                diagnostics.append(
                    f"support {(row_support, column_support)} produced a "
                    "candidate outside the verification tolerance"
                )
                continue

            row_value = float(p @ payoff_matrices[0] @ q)
            column_value = float(p @ payoff_matrices[1] @ q)
            candidate = BimatrixEquilibrium(
                probabilities=(p, q),
                expected_payoffs=(row_value, column_value),
                deviation_gains=(
                    float(np.max(payoff_matrices[0] @ q) - row_value),
                    float(np.max(p @ payoff_matrices[1]) - column_value),
                ),
                normalized_deviation_gains=(row_normalized, column_normalized),
            )
            duplicate = any(
                max(
                    np.max(np.abs(p - equilibrium.probabilities[0])),
                    np.max(np.abs(q - equilibrium.probabilities[1])),
                )
                <= tolerance
                for equilibrium in found
            )
            if duplicate:
                exhaustive = False
                diagnostics.append(
                    "numerically duplicate equilibria arose from distinct support pairs"
                )
            else:
                found.append(candidate)

            for system, count in (
                (p_system, len(row_support)),
                (q_system, len(column_support)),
            ):
                continuum = _coordinate_ranges(
                    *system,
                    count,
                    support_tolerance=support_tolerance,
                    tolerance=tolerance,
                )
                if continuum is None:
                    exhaustive = False
                    diagnostics.append(
                        f"support {(row_support, column_support)} could not "
                        "be classified as isolated"
                    )
                elif continuum:
                    exhaustive = False
                    diagnostics.append(
                        f"support {(row_support, column_support)} belongs to "
                        "an equilibrium continuum"
                    )

    if not found:
        detail = "; ".join(dict.fromkeys(diagnostics))
        raise RuntimeError(
            f"no verified equilibrium found after examining {examined} support pairs"
            + (f": {detail}" if detail else "")
        )

    return BimatrixResult(
        payoff_matrices=payoff_matrices,
        equilibria=tuple(found),
        exhaustive=exhaustive,
        diagnostics=tuple(dict.fromkeys(diagnostics)),
        supports_examined=examined,
        tolerance=tolerance,
    )


class BimatrixSolver:
    """Solve a finite two-player game by support enumeration.

    This adapter covers one-shot games with exactly two attributed scalar
    controls and finite action spaces. A supplied ``states`` mapping fixes one
    complete-information game. An authored observation may instead be computed
    by the block when its transitive model dependencies contain no control or
    shock. The adapter does not solve a Bayesian game over privately observed
    types. Authored shocks require an explicit expectation measure.

    Parameters
    ----------
    ground : GroundedBlock
        The block and calibration defining the game.
    tolerance : float, default=1e-8
        Finite positive maximum normalized unilateral-deviation gain accepted
        as equilibrium.
    support_tolerance : float, default=1e-10
        Finite positive smallest probability treated as positive support
        membership. Must be smaller than ``tolerance``.
    states : mapping, optional
        Publicly fixed values for every arrival state and authored control
        observation. Observation matching remains exact.
    measure : Measure, optional
        Reduction used to integrate authored shocks. A sampled measure uses
        one common set of draws for every pure profile.

    Notes
    -----
    The number of support pairs is exponential in the numbers of actions. This
    solver is intended for small games, not for enumerating full contingent
    strategies of a repeated game.
    """

    def __init__(
        self,
        ground,
        *,
        tolerance=1e-8,
        support_tolerance=1e-10,
        states=None,
        measure=None,
    ):
        if not isinstance(ground, GroundedBlock):
            raise TypeError("ground must be a GroundedBlock")
        if measure is not None and not isinstance(measure, Measure):
            raise TypeError("measure must be a skagent.ground.Measure")
        tolerance = _positive_tolerance(tolerance, "tolerance")
        support_tolerance = _positive_tolerance(support_tolerance, "support_tolerance")
        if support_tolerance >= tolerance:
            raise ValueError("support_tolerance must be smaller than tolerance")
        self.ground = ground
        self.tolerance = tolerance
        self.support_tolerance = support_tolerance
        self.states = dict(states or {})
        self.measure = measure
        self._sampled_shocks = None
        self._resolved_observations = None
        self._expectation_ground = self.ground.with_calibration(self.states)
        self.expectation_axis = None
        self.expectation_size = None
        self._read_game()

    def _read_game(self):
        block = self.ground.block
        controls = block.get_controls()
        if len(controls) != 2:
            raise ValueError(
                f"a bimatrix game needs exactly two controls, found {len(controls)}"
            )
        if block.entities():
            raise ValueError(
                "the current block adapter does not map entity axes to the two "
                "scalar players of a bimatrix game"
            )
        arrival = block.get_arrival_states(self.ground.calibration)
        missing_arrival = set(arrival) - set(self.states)
        if missing_arrival:
            raise ValueError(
                f"values are required for arrival states {sorted(missing_arrival)}"
            )

        self.decisions = tuple(controls)
        self.controls = tuple(controls.values())
        dynamics = block.get_dynamics()
        for decision, control in zip(self.decisions, self.controls):
            if control.action_space is None:
                raise ValueError(f"control {decision!r} needs a finite action_space")
            missing_observations = set(control._authored_iset) - (
                set(self.ground.calibration) | set(self.states) | set(dynamics)
            )
            if missing_observations:
                raise ValueError(
                    f"control {decision!r} needs fixed values for observations "
                    f"{sorted(missing_observations)}"
                )
        scope = {**self.ground.calibration, **self.states}
        self._observation_names = tuple(
            tuple(control._authored_iset) for control in self.controls
        )
        self._supplied_observations = tuple(
            tuple(scope.get(name) if name not in dynamics else None for name in names)
            for names in self._observation_names
        )

        varying_inputs = set(controls) | set(block.get_shocks())
        for player, names in enumerate(self._observation_names):
            for position, name in enumerate(names):
                if self._supplied_observations[player][position] is not None:
                    continue
                frontier = [name]
                visited = set()
                varying_dependencies = set()
                while frontier:
                    symbol = frontier.pop()
                    if symbol in visited:
                        continue
                    visited.add(symbol)
                    if symbol in varying_inputs:
                        varying_dependencies.add(symbol)
                        continue
                    equation = dynamics.get(symbol)
                    if equation is not None:
                        frontier.extend(extract_dependencies(equation))
                if varying_dependencies:
                    raise ValueError(
                        f"computed observation {name!r} depends on varying model "
                        f"inputs {sorted(varying_dependencies)}; this adapter "
                        "only solves one complete-information observation cell"
                    )

        agents = tuple(block.deciding_agent(decision) for decision in self.decisions)
        if agents[0] is None or agents[1] is None or agents[0] == agents[1]:
            raise ValueError(
                "the two controls must be attributed to two distinct paid agents"
            )
        self.agents = agents
        self.actions = tuple(
            np.asarray(sorted(control.action_space), dtype=float)
            for control in self.controls
        )

        randomizers = {
            control._randomizer
            for control in self.controls
            if control._randomizer is not None
        }
        self._randomizers = randomizers
        authored_shocks = set(block.get_shocks()) - randomizers
        if authored_shocks and self.measure is None:
            raise ValueError(
                "authored shocks require an explicit expectation measure; "
                f"found {sorted(authored_shocks)}"
            )
        payoff_relevant = {
            symbol for symbol, owner in block.reward.items() if owner in self.agents
        }
        frontier = list(payoff_relevant)
        while frontier:
            symbol = frontier.pop()
            equation = dynamics.get(symbol)
            if equation is None:
                continue
            for dependency in extract_dependencies(equation):
                if dependency in dynamics and dependency not in payoff_relevant:
                    payoff_relevant.add(dependency)
                    frontier.append(dependency)
        for symbol in payoff_relevant:
            equation = dynamics[symbol]
            if symbol in self.decisions:
                continue
            used_randomizers = randomizers & set(extract_dependencies(equation))
            if used_randomizers:
                raise ValueError(
                    "generated private randomizers may only feed their owning "
                    f"controls; {symbol!r} also reads {sorted(used_randomizers)}"
                )
        if isinstance(self.measure, Sampled):
            pair = (
                self._expectation_ground
                if self.measure.rng is None
                else self._expectation_ground.with_rng(self.measure.rng)
            )
            self._sampled_shocks = pair.draw_shocks(self.measure.n)
            self.expectation_axis = "samples"
            self.expectation_size = self.measure.n

    def _profile_values(self, policies, shock_values):
        private_draws = {
            randomizer: 0.5
            for randomizer in self._randomizers
            if randomizer not in shock_values
        }
        pre = {
            **self.ground.calibration,
            **self.states,
            **private_draws,
            **shock_values,
        }
        return self.ground.block.transition(pre, policies)

    def _record_observations(self, values, observed):
        for player, names in enumerate(self._observation_names):
            for position, name in enumerate(names):
                supplied = self._supplied_observations[player][position]
                if supplied is not None:
                    continue
                value = np.asarray(values[name])
                if value.size == 0 or not np.all(np.isfinite(value)):
                    raise ValueError(
                        f"computed observation {name!r} must contain finite values"
                    )
                observed[player][position].extend(value.reshape(-1).tolist())

    def _resolve_observations(self, observed):
        resolved = []
        for player, names in enumerate(self._observation_names):
            player_values = []
            for position, name in enumerate(names):
                supplied = self._supplied_observations[player][position]
                if supplied is not None:
                    player_values.append(supplied)
                    continue
                values = np.asarray(observed[player][position], dtype=float)
                if values.size == 0 or not np.all(values == values[0]):
                    raise ValueError(
                        f"computed observation {name!r} varies across action "
                        "profiles or expectation points; this adapter only solves "
                        "one complete-information observation cell"
                    )
                player_values.append(float(values[0]))
            resolved.append(tuple(player_values))
        self._resolved_observations = tuple(resolved)

    def _sampled_payoff(self, values, agent, action_profile):
        payoff = np.asarray(self.ground.block.payoff(values, agent=agent), dtype=float)
        if payoff.ndim == 0:
            return payoff
        if payoff.ndim == 1 and payoff.size == self.expectation_size:
            return payoff.mean()
        raise ValueError(
            f"agent {agent!r} has a non-scalar payoff at action profile "
            f"{action_profile}; sampled scalar payoffs must have one value per draw"
        )

    def payoff_matrices(self):
        """Evaluate both agents' payoffs at every pure action profile."""
        shape = (len(self.actions[0]), len(self.actions[1]))
        matrices = [np.empty(shape), np.empty(shape)]
        observed = [
            [[] for _ in observation_names]
            for observation_names in self._observation_names
        ]
        for row, row_action in enumerate(self.actions[0]):
            for column, column_action in enumerate(self.actions[1]):
                policies = {
                    self.decisions[0]: get_action_rule(row_action),
                    self.decisions[1]: get_action_rule(column_action),
                }
                if self._sampled_shocks is not None:
                    values = self._profile_values(policies, self._sampled_shocks)
                    self._record_observations(values, observed)
                    payoffs = [
                        self._sampled_payoff(values, agent, (row_action, column_action))
                        for agent in self.agents
                    ]
                elif self.measure is None:
                    values = self._profile_values(policies, {})
                    self._record_observations(values, observed)
                    payoffs = [
                        self.ground.block.payoff(values, agent=agent)
                        for agent in self.agents
                    ]
                else:
                    payoffs = []
                    for player, agent in enumerate(self.agents):

                        def profile_payoff(shock_values):
                            values = self._profile_values(policies, shock_values)
                            if player == 0:
                                self._record_observations(values, observed)
                            return self.ground.block.payoff(values, agent=agent)

                        expected = self.measure.reduce(
                            self._expectation_ground, profile_payoff
                        )
                        self.expectation_axis = expected.axis
                        self.expectation_size = expected.size
                        payoffs.append(expected.value)
                for player, (agent, payoff) in enumerate(zip(self.agents, payoffs)):
                    payoff = np.asarray(payoff, dtype=float)
                    if payoff.ndim != 0 or not np.isfinite(payoff):
                        raise ValueError(
                            f"agent {agent!r} has a non-scalar or non-finite "
                            f"payoff at action profile {(row_action, column_action)}"
                        )
                    matrices[player][row, column] = float(payoff)
        self._resolve_observations(observed)
        return tuple(matrices)

    def solve(self):
        """Enumerate and verify the game's mixed Nash equilibria."""
        return solve_bimatrix(
            *self.payoff_matrices(),
            tolerance=self.tolerance,
            support_tolerance=self.support_tolerance,
        )

    def as_policies(self, equilibrium, *, tolerance=1e-12):
        """Convert one matrix equilibrium into rules for this solver's controls.

        Parameters
        ----------
        equilibrium : BimatrixEquilibrium
            The strategy profile to validate against this solver's game.
        tolerance : float, default=1e-12
            Finite positive absolute tolerance used to validate probability
            sums and identify the actions in each strategy's support.
        """
        if not isinstance(equilibrium, BimatrixEquilibrium):
            raise TypeError("equilibrium must come from solve_bimatrix")
        tolerance = _positive_tolerance(tolerance, "tolerance")
        if len(equilibrium.probabilities) != 2:
            raise ValueError("equilibrium probabilities do not match this game")
        probabilities = []
        for supplied, actions in zip(equilibrium.probabilities, self.actions):
            supplied = np.asarray(supplied, dtype=float)
            if supplied.ndim != 1 or len(supplied) != len(actions):
                raise ValueError("equilibrium probabilities do not match this game")
            if not np.all(np.isfinite(supplied)) or np.any(supplied < 0):
                raise ValueError(
                    "equilibrium probabilities must be finite and nonnegative"
                )
            if not np.isclose(supplied.sum(), 1.0, atol=tolerance, rtol=0):
                raise ValueError("each equilibrium probability vector must sum to one")
            probabilities.append(supplied / supplied.sum())

        payoff_matrices = self.payoff_matrices()
        normalized = tuple(_normalize_payoffs(matrix) for matrix in payoff_matrices)
        row_probabilities, column_probabilities = probabilities
        gains = (
            float(
                np.max(normalized[0] @ column_probabilities)
                - row_probabilities @ normalized[0] @ column_probabilities
            ),
            float(
                np.max(row_probabilities @ normalized[1])
                - row_probabilities @ normalized[1] @ column_probabilities
            ),
        )
        if max(gains) > self.tolerance:
            raise ValueError(
                "the supplied strategy profile is not an equilibrium of this "
                f"game; normalized deviation gains are {gains}"
            )
        policies = {}
        for player, (decision, actions, probabilities, control) in enumerate(
            zip(
                self.decisions,
                self.actions,
                probabilities,
                self.controls,
            )
        ):
            support = np.flatnonzero(probabilities > tolerance)
            observations = self._resolved_observations[player]
            if len(support) == 1:
                rule = get_action_rule(actions[support[0]])
                consumes_noise = False
            elif control.randomize:
                rule = _CategoricalSampler(actions, probabilities)
                consumes_noise = True
            else:
                raise ValueError(
                    f"control {decision!r} mixes over {len(support)} actions but "
                    "does not declare randomize=True"
                )

            # An unconditional constant can ignore a generated randomizer. Any
            # other rule must accept the control's effective information set.
            if observations:
                if len(support) == 1 and control.randomize:
                    consumes_noise = True
                    sampler = _CategoricalSampler(actions, probabilities)
                    rule = sampler
                rule = _FixedObservationRule(
                    observations, rule, consumes_noise=consumes_noise
                )
            policies[decision] = rule
        return policies
