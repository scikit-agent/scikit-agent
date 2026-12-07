from conftest import case_0
import numpy as np
import os
import skagent.ann as ann
import skagent.bellman as bellman
import skagent.block as block
import inspect
import skagent.grid as grid
from skagent.distributions import Normal
from skagent.loss import (
    BellmanEquationLoss,
    CustomLoss,
    EstimatedDiscountedLifetimeRewardLoss,
    EulerEquationLoss,
    StaticRewardLoss,
    static_reward,
)
import torch
import unittest

# Deterministic test seed - change this value to modify all seeding
# Using same seed as test_maliar.py for consistency across test suite
TEST_SEED = 10077693

# Device selection (but no global state modification at import time)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TestLossFunctions(unittest.TestCase):
    def setUp(self):
        # Set deterministic state for each test (avoid global state interference in parallel runs)
        torch.manual_seed(TEST_SEED)
        np.random.seed(TEST_SEED)
        # Ensure PyTorch uses deterministic algorithms when possible
        torch.use_deterministic_algorithms(True, warn_only=True)
        # Set CUDA deterministic behavior for reproducible tests
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    def test_case_0(self):
        bp = case_0["bp"]

        cl = CustomLoss(
            static_reward,
            bp,
        )

        states_0_N = case_0["givens"]

        bpn = ann.BlockPolicyNet(case_0["bp"], width=16)
        ann.train_block_nn(bpn, states_0_N, cl, epochs=250)

        c_ann = bpn.decision_function(states_0_N.to_dict(), {}, {})["c"]

        # Is this result stochastic? How does the network initialize its weights?
        self.assertTrue(
            torch.allclose(c_ann, torch.zeros(c_ann.shape).to(device), atol=0.0015)
        )


# One agent owning two reward variables, and two agents owning one each. The
# first distinguishes an agent's whole payoff from its first reward symbol; the
# second checks that each agent's sum covers only that agent's rewards.
def two_reward_period():
    blk = block.DBlock(
        name="two_rewards",
        dynamics={
            "c": block.Control([], agent="a"),
            "u": lambda c: 2.0 * c,
            "v": lambda c: 10.0 - c,
        },
        reward={"u": "a", "v": "a"},
    )
    return bellman.BellmanPeriod(blk, None, {})


def two_agent_period():
    blk = block.DBlock(
        name="two_agents",
        dynamics={
            "c": block.Control([], agent="a"),
            "u": lambda c: 2.0 * c,
            "v": lambda c: 10.0 - c,
        },
        reward={"u": "a", "v": "b"},
    )
    return bellman.BellmanPeriod(blk, None, {})


class TestStaticReward(unittest.TestCase):
    """An agent's payoff is the sum of the reward symbols assigned to it."""

    def test_an_agents_reward_symbols_are_summed(self):
        reward = static_reward(two_reward_period(), {"c": lambda: 3.0}, {})

        # u = 6, v = 7. Taking the first symbol alone would give 6.
        self.assertEqual(reward, 13.0)

    def test_omitted_parameters_default_to_the_calibration(self):
        blk = block.DBlock(
            name="calibrated",
            dynamics={"c": block.Control([], agent="a"), "u": lambda c, k: k * c},
            reward={"u": "a"},
        )
        period = bellman.BellmanPeriod(blk, None, {"k": 2.0})

        self.assertEqual(static_reward(period, {"c": lambda: 3.0}, {}), 6.0)

    def test_naming_the_agent_gives_the_same_sum(self):
        reward = static_reward(two_reward_period(), {"c": lambda: 3.0}, {}, agent="a")

        self.assertEqual(reward, 13.0)

    def test_the_sum_is_per_agent_and_not_global(self):
        """Where two agents own one reward each, an agent gets only its own."""
        period = two_agent_period()

        self.assertEqual(static_reward(period, {"c": lambda: 3.0}, {}, agent="a"), 6.0)
        self.assertEqual(static_reward(period, {"c": lambda: 3.0}, {}, agent="b"), 7.0)

    def test_an_unnamed_agent_on_a_two_agent_block_sums_both(self):
        """Not any agent's objective; the caller has to name one to get one."""
        reward = static_reward(two_agent_period(), {"c": lambda: 3.0}, {})

        self.assertEqual(reward, 13.0)

    def test_a_nan_reward_raises_for_a_symbol_that_is_not_the_first(self):
        """The NaN check inspects each symbol in the sum, including later ones."""
        blk = block.DBlock(
            name="nan_reward",
            dynamics={
                "c": block.Control([], agent="a"),
                "u": lambda c: np.array([2.0 * c]),
                "v": lambda c: np.array([np.nan]),
            },
            reward={"u": "a", "v": "a"},
        )
        period = bellman.BellmanPeriod(blk, None, {})

        with self.assertRaises(ValueError) as caught:
            static_reward(period, {"c": lambda: 3.0}, {})

        self.assertIn("v", str(caught.exception))

    def test_a_nan_reward_raises_when_it_is_a_bare_number(self):
        """The NaN check treats a mechanism returning one number like one returning
        many."""
        blk = block.DBlock(
            name="scalar_nan_reward",
            dynamics={
                "c": block.Control([], agent="a"),
                "u": lambda c: float("nan"),
            },
            reward={"u": "a"},
        )
        period = bellman.BellmanPeriod(blk, None, {})

        with self.assertRaises(ValueError) as caught:
            static_reward(period, {"c": lambda: 3.0}, {})

        self.assertIn("u", str(caught.exception))


class TestStaticRewardLossAgent:
    """The loss maximizes the payoff of the agent it receives, and no other."""

    def period(self):
        blk = block.DBlock(
            name="two_agents",
            dynamics={
                "c": block.Control([], agent="a"),
                "u": lambda c: 2.0 * c,
                "v": lambda c: 10.0 - c,
            },
            reward={"u": "a", "v": "b"},
        )
        return bellman.BellmanPeriod(blk, None, {})

    def losses_at(self, agent):
        period = self.period()
        givens = grid.Grid.from_config({"z": {"min": 0.0, "max": 1.0, "count": 2}})
        loss = StaticRewardLoss(period, agent=agent)
        return float(torch.as_tensor(loss({"c": lambda: 3.0}, givens)).mean())

    def test_each_agent_gets_its_own_payoff(self):
        # u = 6 belongs to a, v = 7 belongs to b. The loss is the negative.
        assert self.losses_at("a") == -6.0
        assert self.losses_at("b") == -7.0

    def test_naming_no_agent_sums_both(self):
        """A planner's objective and no player's, kept explicit."""
        assert self.losses_at(None) == -13.0


#: Every loss in the module, so the uniformity tests cannot silently skip one.
LOSS_CLASSES = [
    CustomLoss,
    StaticRewardLoss,
    EstimatedDiscountedLifetimeRewardLoss,
    BellmanEquationLoss,
    EulerEquationLoss,
]


class TestTheLossApi:
    """Every loss shares one signature, so the family cannot drift apart again."""

    def test_the_period_is_the_only_positional_argument(self):
        """`CustomLoss` also takes the function it wraps; no loss has another
        positional argument: a loss reads its calibration from the period."""
        for cls in LOSS_CLASSES:
            positional = [
                name
                for name, param in inspect.signature(cls).parameters.items()
                if param.kind is param.POSITIONAL_OR_KEYWORD
            ]
            expected = (
                ["loss_function", "bellman_period"]
                if cls is CustomLoss
                else ["bellman_period"]
            )
            assert positional == expected, cls.__name__

    def test_no_loss_takes_parameters(self):
        """Only the period defines the calibration; passing it twice let the two
        disagree."""
        for cls in LOSS_CLASSES:
            assert "parameters" not in inspect.signature(cls).parameters, cls.__name__

    def test_every_loss_is_told_whose_payoff_it_maximizes(self):
        for cls in LOSS_CLASSES:
            agent = inspect.signature(cls).parameters.get("agent")
            assert agent is not None, cls.__name__
            assert agent.kind is agent.KEYWORD_ONLY, cls.__name__

    def test_every_loss_reads_the_periods_calibration(self):
        blk = block.DBlock(
            name="scaled",
            dynamics={"c": block.Control([], agent="a"), "u": lambda c, k: k * c},
            reward={"u": "a"},
        )
        one = bellman.BellmanPeriod(blk, None, {"k": 1.0})
        two = bellman.BellmanPeriod(blk, None, {"k": 2.0})

        assert StaticRewardLoss(one).parameters == {"k": 1.0}
        assert StaticRewardLoss(two).parameters == {"k": 2.0}


class TestLifetimeRewardAgent:
    """The discounted lifetime objective is one agent's, not everyone's."""

    def losses_at(self, agent):
        period = bellman.BellmanPeriod(
            block.DBlock(
                name="two_agents",
                dynamics={
                    "c": block.Control([], agent="a"),
                    "u": lambda c: 2.0 * c,
                    "v": lambda c: 10.0 - c,
                },
                reward={"u": "a", "v": "b"},
            ),
            None,
            {},
        )
        givens = grid.Grid.from_config({"z": {"min": 0.0, "max": 1.0, "count": 2}})
        loss_fn = EstimatedDiscountedLifetimeRewardLoss(period, big_t=1, agent=agent)
        return float(torch.as_tensor(loss_fn({"c": lambda: 3.0}, givens)).mean())

    def test_each_agent_gets_its_own_payoff(self):
        # u = 6 belongs to a, v = 7 belongs to b, undiscounted over one period.
        assert self.losses_at("a") == -6.0
        assert self.losses_at("b") == -7.0

    def test_naming_no_agent_sums_both(self):
        """A planner's objective and no player's, kept explicit."""
        assert self.losses_at(None) == -13.0


class TestBellmanLossIsAllInOne(unittest.TestCase):
    """The Bellman loss estimates the squared expected residual without bias.

    At the exact solution of a stochastic problem each residual is pure
    next-period noise with mean zero. Squaring one draw has expectation equal to
    its variance, so it would score the solution as wrong. The product of the
    residuals at two independent next-period draws (MMW 2021) has expectation
    ``(E[f])**2 = 0``.

    The model: ``m = a + y``, ``a' = m - c``, payoff ``u = c``, ``y ~ N(0, 1)``,
    ``beta = 0.9``. Consuming all of ``m`` with value ``V = a + y`` leaves the
    Bellman residual ``-beta * y'``, whose square has mean ``beta**2 = 0.81``.
    """

    n = 20_000

    def setUp(self):
        torch.manual_seed(TEST_SEED)
        blk = block.DBlock(
            name="aio_bellman",
            shocks={"y": Normal(mu=0.0, sigma=1.0)},
            dynamics={
                "m": lambda a, y: a + y,
                "c": block.Control(["m"], agent="a"),
                "a": lambda m, c: m - c,
                "u": lambda c: c,
            },
            reward={"u": "a"},
        )
        self.bp = bellman.BellmanPeriod(blk, "beta", {"beta": 0.9})
        self.df = lambda s, sh, p: {"c": s["a"] + sh["y"]}
        self.grid = grid.Grid.from_dict(
            {
                "a": torch.rand(self.n) + 1.0,
                "y_0": torch.randn(self.n),
                "y_1": torch.randn(self.n),
            }
        )

    def _mean_loss(self, vf, foc_weight=0.0):
        # The loss's own second draw comes from the period's NumPy generator.
        bp = self.bp.with_rng(np.random.default_rng(TEST_SEED + 1))
        loss_fn = BellmanEquationLoss(bp, value_function=vf, foc_weight=foc_weight)
        return loss_fn(self.df, self.grid).mean().item()

    def test_bellman_term_vanishes_in_expectation_at_the_solution(self):
        mean = self._mean_loss(lambda s, sh, p: s["a"] + sh["y"])
        # Standard error of the product mean is 0.81 / sqrt(n), about 0.006.
        self.assertLess(abs(mean), 0.05, mean)

    def test_foc_term_is_the_squared_expected_foc(self):
        # V = a * y makes dV(s')/dc = -y', so the FOC residual 1 - beta * y' has
        # mean 1 and variance 0.81: its square has mean 1.81, the product 1.
        def vf(s, sh, p):
            return s["a"] * sh["y"]

        foc_part = self._mean_loss(vf, foc_weight=1.0) - self._mean_loss(vf)
        # Standard error of the product mean is about 1.5 / sqrt(n), about 0.011.
        self.assertLess(abs(foc_part - 1.0), 0.1, foc_part)

    def test_second_draw_is_reproducible(self):
        vf = lambda s, sh, p: s["a"] + sh["y"]  # noqa: E731
        self.assertEqual(self._mean_loss(vf), self._mean_loss(vf))


class TestSecondDrawBatch(unittest.TestCase):
    """The loss's second next-period draw matches the grid's batch."""

    n = 8

    def _loss(self, shock, dynamics, states):
        blk = block.DBlock(
            name="redraw", shocks={"y": shock}, dynamics=dynamics, reward={"u": "a"}
        )
        bp = bellman.BellmanPeriod(blk, "beta", {"beta": 0.9})
        values = {"y_0": torch.randn(self.n), "y_1": torch.randn(self.n)}
        loss_fn = BellmanEquationLoss(bp, value_function=lambda s, sh, p: sh["y"])
        return loss_fn(
            lambda s, sh, p: {"c": sh["y"]}, grid.Grid.from_dict(states | values)
        )

    def test_period_without_arrival_states(self):
        loss = self._loss(
            Normal(mu=0.0, sigma=1.0),
            {"c": block.Control(["y"], agent="a"), "u": lambda c: c},
            {},
        )
        self.assertEqual(loss.shape, (self.n,))

    def test_aggregate_shock(self):
        loss = self._loss(
            block.Aggregate(Normal(mu=0.0, sigma=1.0)),
            {
                "m": lambda a, y: a + y,
                "c": block.Control(["m"], agent="a"),
                "a": lambda m, c: m - c,
                "u": lambda c: c,
            },
            {"a": torch.rand(self.n)},
        )
        self.assertEqual(loss.shape, (self.n,))
        self.assertTrue(torch.all(torch.isfinite(loss)))


class TestAiOWithAShockTheDecisionCannotSee(unittest.TestCase):
    """The AiO pair redraws a period-t shock that arrives after the decision.

    The control sees only ``a``; the return shock ``eps`` moves the next
    arrival state after the choice. With CRRA reward and an i.i.d. gross
    return ``R exp(eps)``, the optimal rule is ``c = kappa a`` with
    ``1 - kappa = (beta E[(R exp(eps))^(1 - gamma)])^(1 / gamma)`` and value
    ``kappa^(-gamma) a^(1 - gamma) / (1 - gamma)``. At that rule each draw's
    residual varies with ``eps`` while its mean is zero, so an unbiased
    estimate of the squared mean residual averages to zero, and one that
    shares ``eps`` between its two factors averages to the variance.
    """

    beta, gamma, R, sigma = 0.9, 2.0, 1.05, 0.2
    n = 20_000

    def setUp(self):
        torch.manual_seed(TEST_SEED)
        b, g = self.beta, self.gamma
        mean_return_power = self.R ** (1 - g) * np.exp((1 - g) ** 2 * self.sigma**2 / 2)
        self.kappa = 1 - (b * mean_return_power) ** (1 / g)
        hidden_return = block.DBlock(
            name="hidden_return",
            shocks={"eps": (Normal, {"sigma": "sigma"})},
            dynamics={
                "c": block.Control(["a"], agent="consumer"),
                "u": lambda c, gamma: c ** (1 - gamma) / (1 - gamma),
                "a": lambda a, c, eps, R: R * torch.exp(eps) * (a - c),
            },
            reward={"u": "consumer"},
        )
        calibration = {"beta": b, "gamma": g, "R": self.R, "sigma": self.sigma}
        self.bp = bellman.BellmanPeriod(hidden_return, "beta", calibration)
        self.grid = grid.Grid.from_dict(
            {
                "a": 1.0 + 4.0 * torch.rand(self.n),
                "eps_0": self.sigma * torch.randn(self.n),
                "eps_1": self.sigma * torch.randn(self.n),
            }
        )
        self.optimal = lambda s, sh, p: {"c": self.kappa * s["a"]}

    def _value(self, s, sh, p):
        g = self.gamma
        return self.kappa ** (-g) * s["a"] ** (1 - g) / (1 - g)

    def _assert_unbiased(self, loss, residual_a):
        # Mean zero within 0.05 of the residual variance: about 7 standard
        # errors at this n, against a variance-sized bias.
        variance = (residual_a**2).mean()
        self.assertGreater(variance.item(), 0.0)
        self.assertLess(abs(loss.mean().item()), 0.05 * variance.item())

    def test_the_premise_the_decision_does_not_see_the_shock(self):
        roles = self.bp.block.shock_roles(self.bp.calibration)
        self.assertEqual(roles, {"c": {"eps": "hidden"}})

    def test_the_euler_loss_is_unbiased_at_the_optimum(self):
        euler = EulerEquationLoss(self.bp)
        states, shocks = euler._extract_states_and_shocks(self.grid)
        res_a, *_ = euler._aio_residual_pair(self.optimal, states, shocks)

        self._assert_unbiased(euler(self.optimal, self.grid), res_a["c"])

    def test_the_bellman_loss_is_unbiased_at_the_optimum(self):
        bellman_loss = BellmanEquationLoss(self.bp, value_function=self._value)
        states, shocks = bellman_loss._extract_states_and_shocks(self.grid)
        residual = bellman.estimate_bellman_residual(
            self.bp, self._value, self.optimal, states, shocks, self.bp.calibration
        )

        self._assert_unbiased(bellman_loss(self.optimal, self.grid), residual)

    def test_a_suboptimal_rule_fails_the_same_check(self):
        # Rejection test for _assert_unbiased: off the optimum the estimate of
        # the squared mean residual is far from zero.
        euler = EulerEquationLoss(self.bp)
        wrong = lambda s, sh, p: {"c": 2 * self.kappa * s["a"]}  # noqa: E731
        states, shocks = euler._extract_states_and_shocks(self.grid)
        res_a, *_ = euler._aio_residual_pair(wrong, states, shocks)

        with self.assertRaises(AssertionError):
            self._assert_unbiased(euler(wrong, self.grid), res_a["c"])


def _split_shock_bp():
    """Agent A chooses ``c`` from ``a`` alone; agent B chooses ``d`` after seeing
    ``eps``, and ``d`` enters A's next arrival state."""
    blk = block.DBlock(
        name="two_agents",
        shocks={"eps": Normal(mu=0.0, sigma=1.0)},
        dynamics={
            "c": block.Control(["a"], agent="A"),
            "d": block.Control(["eps"], agent="B"),
            "u_a": lambda c: torch.log(c),
            "u_b": lambda d, eps: -((d - eps) ** 2),
            "a": lambda a, c, d, R: R * (a - c) + d,
        },
        reward={"u_a": "A", "u_b": "B"},
    )
    return bellman.BellmanPeriod(blk, "beta", {"beta": 0.9, "R": 1.03})


class TestAiOAcrossAgents(unittest.TestCase):
    """The second Euler factor moves another agent's control with a redrawn shock.

    In the block of :func:`_split_shock_bp`, A does not observe ``eps``, so A's
    second factor redraws it, and B's ``d`` has to move with it.
    """

    n = 64

    def setUp(self):
        torch.manual_seed(TEST_SEED)
        self.bp = _split_shock_bp()
        self.df = lambda s, sh, p: {"c": 0.5 * s["a"], "d": sh["eps"]}
        self.grid = grid.Grid.from_dict(
            {
                "a": 2.0 + torch.rand(self.n),
                "eps_0": torch.randn(self.n),
                "eps_1": torch.randn(self.n),
            }
        )

    def test_the_premise_eps_is_hidden_from_c_and_observed_by_d(self):
        roles = self.bp.block.shock_roles(self.bp.calibration)
        self.assertEqual(roles, {"c": {"eps": "hidden"}, "d": {"eps": "observed"}})

    def test_the_second_factor_recomputes_the_other_agents_control(self):
        euler = EulerEquationLoss(self.bp, agent="A")
        draws = []
        redraw = euler._redraw_next_shocks

        def recorded(states_t, shocks):
            draws.append(redraw(states_t, shocks))
            return draws[-1]

        euler._redraw_next_shocks = recorded
        states, shocks = euler._extract_states_and_shocks(self.grid)
        _, res_b, controls_t, _ = euler._aio_residual_pair(self.df, states, shocks)

        second = draws[0]
        args = (self.bp, self.df, states, second, self.bp.calibration, "A")
        # B's rule d = eps, evaluated at the second draw's eps.
        moved = {"c": controls_t["c"], "d": second["eps_0"]}
        expected = bellman.estimate_euler_residual(*args, controls_t=moved)
        stale = bellman.estimate_euler_residual(*args, controls_t=controls_t)

        torch.testing.assert_close(res_b["c"], expected["c"])
        # Rejection test: keeping d from the first draw changes the residual.
        self.assertFalse(torch.allclose(stale["c"], expected["c"]))

    def test_a_loss_over_both_agents_refuses_the_split_roles(self):
        with self.assertRaisesRegex(ValueError, "has roles"):
            EulerEquationLoss(self.bp)


class TestAiORefusesAPartlyObservedShock(unittest.TestCase):
    """The loss refuses a shock that the decision sees only through a noisy signal."""

    def test_a_shock_behind_a_noisy_signal_raises(self):
        blk = block.DBlock(
            name="noisy_signal",
            shocks={
                "eps": Normal(mu=0.0, sigma=1.0),
                "nu": Normal(mu=0.0, sigma=1.0),
            },
            dynamics={
                "s": lambda eps, nu: eps + nu,
                "c": block.Control(["a", "s"], agent="A"),
                "u": lambda c: torch.log(c),
                "a": lambda a, c, eps: torch.exp(eps) * (a - c),
            },
            reward={"u": "A"},
        )
        bp = bellman.BellmanPeriod(blk, "beta", {"beta": 0.9})
        self.assertEqual(bp.block.shock_roles(bp.calibration)["c"]["eps"], "mixed")

        with self.assertRaisesRegex(ValueError, "has roles"):
            EulerEquationLoss(bp)


class TestLossAgentChecks(unittest.TestCase):
    """Both losses refuse, at construction, an agent setup they cannot use."""

    def test_a_bellman_loss_refuses_split_shock_roles(self):
        with self.assertRaisesRegex(ValueError, "has roles"):
            BellmanEquationLoss(
                _split_shock_bp(), value_function=lambda s, sh, p: s["a"]
            )

    def test_both_losses_refuse_an_agent_that_decides_no_control(self):
        blk = block.DBlock(
            name="observer",
            dynamics={
                "c": block.Control(["a"], agent="A"),
                "u_a": lambda c: torch.log(c),
                "u_c": lambda c: c,
                "a": lambda a, c: a - c,
            },
            reward={"u_a": "A", "u_c": "C"},
        )
        bp = bellman.BellmanPeriod(blk, "beta", {"beta": 0.9})
        build = {
            "euler": lambda: EulerEquationLoss(bp, agent="C"),
            "bellman": lambda: BellmanEquationLoss(
                bp, value_function=lambda s, sh, p: s["a"], agent="C"
            ),
        }
        for name, make in build.items():
            with self.subTest(loss=name):
                with self.assertRaisesRegex(ValueError, "agent 'C' decides none"):
                    make()
