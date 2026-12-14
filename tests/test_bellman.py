from conftest import case_1, case_2, count_calls
import numpy as np
import pytest
import skagent.bellman as bellman
from skagent.distributions import Normal
import skagent.block as model
import torch
import unittest

# Deterministic test seed; changing it reseeds every test in this file
TEST_SEED = 10077693

# Device selection (but no global state modification at import time)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parameters = {"q": 1.1, "beta": 0.9}


def _make_consumption_savings_bp():
    """Consumption-savings block used by several test classes."""
    block = model.DBlock(
        name="consumption_savings",
        shocks={"income": Normal(mu=1.0, sigma=0.1)},
        dynamics={
            "wealth": lambda wealth, income, consumption: wealth + income - consumption,
            "consumption": model.Control(iset=["wealth"], agent="consumer"),
            "utility": lambda consumption: torch.log(consumption + 1e-8),
        },
        reward={"utility": "consumer"},
    )
    return block, bellman.BellmanPeriod(block, "beta", {"beta": 0.9})


def _make_multi_control_bp():
    """Two-control block used by Euler and FOC residual tests."""
    block = model.DBlock(
        name="multi_control",
        dynamics={
            "c1": model.Control(["a"]),
            "c2": model.Control(["a"]),
            "a": lambda a, c1, c2: a - c1 - c2,
            "u": lambda c1, c2: torch.log(c1 + 1e-8) + torch.log(c2 + 1e-8),
        },
        reward={"u": "consumer"},
    )
    return block, bellman.BellmanPeriod(block, "beta", {"beta": 0.9})


block_data = {
    "name": "test block - maliar",
    "dynamics": {
        "c": model.Control(["a"]),
        "a": lambda a, c, e, q: q * a - c + e,
        "e": lambda e: e,
        "u": lambda c: np.log(c),
    },
    "reward": {"u": "consumer"},
}

states_0 = {
    "a": 1,
    "e": 0.1,
}

# a dummy policy
decision_rules = {"c": lambda a: a / 2}
decisions = {"c": 0.5}


class TestBellmanPeriodFunctions(unittest.TestCase):
    def setUp(self):
        self.bp = bellman.BellmanPeriod(model.DBlock(**block_data), "beta", parameters)

    def test_transition_function(self):
        states_1 = self.bp.transition_function(states_0, decisions)

        self.assertAlmostEqual(states_1["a"], 0.7)
        self.assertEqual(states_1["e"], 0.1)

    def test_decision_function(self):
        decisions_0 = self.bp.decision_function(
            states_0, parameters=parameters, decision_rules=decision_rules
        )

        self.assertEqual(decisions_0["c"], 0.5)

    def test_reward_function(self):
        reward_0 = self.bp.reward_function(states_0, decisions, parameters=parameters)

        self.assertAlmostEqual(reward_0["u"], -0.69314718)

    def test_estimate_discounted_lifetime_reward(self):
        dlr_0 = bellman.estimate_discounted_lifetime_reward(
            self.bp,
            decision_rules,
            states_0,
            0,
            parameters=parameters,
        )

        self.assertEqual(dlr_0, 0)

        dlr_1 = bellman.estimate_discounted_lifetime_reward(
            self.bp,
            decision_rules,
            states_0,
            1,
            parameters=parameters,
        )

        self.assertAlmostEqual(dlr_1, -0.69314718)

        dlr_2 = bellman.estimate_discounted_lifetime_reward(
            self.bp,
            decision_rules,
            states_0,
            2,
            parameters=parameters,
        )

        self.assertAlmostEqual(dlr_2, -1.63798709)

    def test_estimate_bellman_residual(self):
        """Test the Bellman residual helper function."""

        def simple_value_function(states_t, shocks_t, parameters):
            wealth = states_t["wealth"]
            return 10.0 * wealth  # Linear value function

        def simple_decision_function(states_t, shocks_t, parameters):
            wealth = states_t["wealth"]
            consumption = 0.5 * wealth
            return {"consumption": consumption}

        _, test_bp = _make_consumption_savings_bp()

        # Test states and shocks - need combined object with both periods
        states_t = {"wealth": torch.tensor([2.0, 4.0])}
        shocks = {
            "income_0": torch.tensor([1.0, 1.0]),  # Period t
            "income_1": torch.tensor([1.2, 0.8]),  # Period t+1 (independent)
        }

        # Estimate Bellman residual
        residual = bellman.estimate_bellman_residual(
            test_bp,
            simple_value_function,
            simple_decision_function,
            states_t,
            shocks,
        )

        # Check that we get a tensor with the right shape
        self.assertIsInstance(residual, torch.Tensor)
        self.assertEqual(residual.shape, (2,))  # Should match input batch size

        # Check that residuals are finite (not NaN or inf)
        self.assertTrue(torch.all(torch.isfinite(residual)))


class TestLifetimeReward(unittest.TestCase):
    """
    More tests of the lifetime reward function specifically.
    """

    def setUp(self):
        self.states_0 = {"a": 0}

    def test_block_1(self):
        dlr_1 = bellman.estimate_discounted_lifetime_reward(
            bellman.BellmanPeriod(case_1["block"], "beta", {"beta": 0.9}),
            case_1["optimal_dr"],
            self.states_0,
            1,
            shocks_by_t={"theta": torch.FloatTensor(np.array([[0]]))},
        )

        self.assertEqual(dlr_1, 0)

        # big_t is 2
        dlr_1_2 = bellman.estimate_discounted_lifetime_reward(
            bellman.BellmanPeriod(case_1["block"], "beta", {"beta": 0.9}),
            case_1["optimal_dr"],
            self.states_0,
            2,
            shocks_by_t={"theta": torch.FloatTensor(np.array([[0], [0]]))},
        )

        self.assertEqual(dlr_1_2, 0)

    def test_block_2(self):
        dlr_2 = bellman.estimate_discounted_lifetime_reward(
            bellman.BellmanPeriod(case_2["block"], "beta", {"beta": 0.9}),
            case_2["optimal_dr"],
            self.states_0,
            1,
            shocks_by_t={
                "theta": torch.FloatTensor(np.array([[0]])),
                "psi": torch.FloatTensor(np.array([[0]])),
            },
        )

        self.assertEqual(dlr_2, 0)


class TestGradRewardFunction(unittest.TestCase):
    """
    Test suite for the get_grad_reward_function and grad_reward_function functionality.
    """

    def setUp(self):
        """Set up test blocks and common test data."""
        # Simple consumption block for testing gradients
        self.simple_block = model.DBlock(
            name="simple_consumption",
            dynamics={
                "c": model.Control(["a"]),
                "a": lambda a, c: a - c,  # Simple wealth dynamics
                "u": lambda c: torch.log(c),  # Log utility
            },
            reward={"u": "consumer"},
        )

        self.simple_bp = bellman.BellmanPeriod(self.simple_block, "beta", {"beta": 0.9})

        # Block with multiple rewards
        self.multi_reward_block = model.DBlock(
            name="multi_reward",
            dynamics={
                "c1": model.Control(["w"], agent="consumer1"),
                "c2": model.Control(["w"], agent="consumer2"),
                "w": lambda w, c1, c2: w - c1 - c2,  # Shared wealth
                "u1": lambda c1: torch.log(c1),  # Consumer 1 utility
                "u2": lambda c2: -0.5 * c2**2,  # Consumer 2 quadratic utility
            },
            reward={"u1": "consumer1", "u2": "consumer2"},
        )

        self.multi_reward_bp = bellman.BellmanPeriod(
            self.multi_reward_block, "beta", {"beta": 0.9}
        )

        # Block with shocks and parameters
        self.shock_block = model.DBlock(
            name="consumption_with_shocks",
            shocks={"theta": Normal(mu=0.0, sigma=0.1)},
            dynamics={
                "c": model.Control(["a"], agent="consumer"),
                "a": lambda a, c, theta, gamma: gamma * a - c + theta,
                "u": lambda c, theta: torch.log(c + theta + 1e-8),
            },
            reward={"u": "consumer"},
        )
        self.shock_bp = bellman.BellmanPeriod(self.shock_block, "beta", {"beta": 0.9})

    def _simple_inputs(self):
        """Create standard (c, a) inputs for the simple block."""
        c = torch.tensor(0.5, requires_grad=True)
        a = torch.tensor(1.0, requires_grad=True)
        states_t = {"a": a}
        controls_t = {"c": c}
        return states_t, controls_t, c, a

    def _multi_reward_inputs(self):
        """Create standard (c1, c2, w) inputs for the multi-reward block."""
        c1 = torch.tensor(0.3, requires_grad=True)
        c2 = torch.tensor(0.2, requires_grad=True)
        w = torch.tensor(1.0, requires_grad=True)
        states_t = {"w": w}
        controls_t = {"c1": c1, "c2": c2}
        return states_t, controls_t, c1, c2, w

    def test_get_grad_reward_function_basic(self):
        """Test basic functionality of get_grad_reward_function."""
        states_t, controls_t, c, a = self._simple_inputs()

        gradients = self.simple_bp.grad_reward_function(states_t, controls_t, {"c": c})

        # For u = log(c), du/dc = 1/c = 1/0.5 = 2.0
        expected_grad = 1.0 / c

        self.assertIn("u", gradients)
        self.assertIn("c", gradients["u"])
        self.assertTrue(torch.allclose(gradients["u"]["c"], expected_grad, atol=1e-6))

    def test_get_grad_reward_function_multiple_variables(self):
        """Test gradients with respect to multiple variables."""
        states_t, controls_t, c, a = self._simple_inputs()

        gradients = self.simple_bp.grad_reward_function(
            states_t, controls_t, {"c": c, "a": a}
        )

        # For u = log(c), du/dc = 1/c; du/da = 0 because u is structurally
        # independent of a, given the control
        expected_grad_c = 1.0 / c

        self.assertIn("u", gradients)
        self.assertIn("c", gradients["u"])
        self.assertIn("a", gradients["u"])

        self.assertTrue(torch.allclose(gradients["u"]["c"], expected_grad_c, atol=1e-6))
        self.assertTrue(torch.equal(gradients["u"]["a"], torch.zeros_like(a)))

    def test_get_grad_reward_function_multiple_rewards(self):
        """Test gradients for multiple rewards."""
        states_t, controls_t, c1, c2, w = self._multi_reward_inputs()

        gradients = self.multi_reward_bp.grad_reward_function(
            states_t, controls_t, {"c1": c1, "c2": c2}
        )

        # For u1 = log(c1), du1/dc1 = 1/c1, du1/dc2 = 0
        # For u2 = -0.5*c2^2, du2/dc1 = 0, du2/dc2 = -c2
        expected_grad_u1_c1 = 1.0 / c1
        expected_grad_u2_c2 = -c2

        self.assertIn("u1", gradients)
        self.assertIn("u2", gradients)

        self.assertTrue(
            torch.allclose(gradients["u1"]["c1"], expected_grad_u1_c1, atol=1e-6)
        )
        # u1 does not depend on c2, and u2 does not depend on c1
        self.assertTrue(torch.equal(gradients["u1"]["c2"], torch.zeros_like(c2)))
        self.assertTrue(torch.equal(gradients["u2"]["c1"], torch.zeros_like(c1)))
        self.assertTrue(
            torch.allclose(gradients["u2"]["c2"], expected_grad_u2_c2, atol=1e-6)
        )

    def test_get_grad_reward_function_with_agent_filter(self):
        """Test agent filtering in grad_reward_function."""
        states_t, controls_t, c1, c2, w = self._multi_reward_inputs()

        gradients = self.multi_reward_bp.grad_reward_function(
            states_t, controls_t, {"c1": c1}, agent="consumer1"
        )

        # Should only contain u1 (consumer1's reward)
        self.assertIn("u1", gradients)
        self.assertNotIn("u2", gradients)

        expected_grad = 1.0 / c1
        self.assertTrue(torch.allclose(gradients["u1"]["c1"], expected_grad, atol=1e-6))

    def test_get_grad_reward_function_with_shocks_and_parameters(self):
        """Test gradients with shocks and parameters."""
        # Create test inputs
        c = torch.tensor(0.5, requires_grad=True)
        a = torch.tensor(1.0, requires_grad=True)
        theta = torch.tensor(0.1, requires_grad=True)

        states_t = {"a": a}
        shocks_t = {"theta": theta}
        controls_t = {"c": c}
        parameters = {"gamma": 0.95}
        wrt = {"c": c, "theta": theta}

        gradients = self.shock_bp.grad_reward_function(
            states_t, controls_t, wrt, shocks=shocks_t, parameters=parameters
        )

        # For u = log(c + theta + eps), du/dc = du/dtheta = 1/(c + theta + eps)
        eps = 1e-8
        expected_grad = 1.0 / (c + theta + eps)

        self.assertIn("u", gradients)
        self.assertIn("c", gradients["u"])
        self.assertIn("theta", gradients["u"])

        self.assertTrue(torch.allclose(gradients["u"]["c"], expected_grad, atol=1e-6))
        self.assertTrue(
            torch.allclose(gradients["u"]["theta"], expected_grad, atol=1e-6)
        )

    def test_get_grad_reward_function_error_handling(self):
        """A wrt variable without requires_grad raises ValueError."""
        c_no_grad = torch.tensor(0.5, requires_grad=False)
        a = torch.tensor(1.0, requires_grad=True)

        states_t = {"a": a}
        controls_t = {"c": c_no_grad}
        wrt = {"c": c_no_grad}

        with self.assertRaises(ValueError):
            self.simple_bp.grad_reward_function(states_t, controls_t, wrt)

    def test_zero_transition_gradient_masks_nonfinite_pre_state(self):
        """An all-zero transition gradient skips its chain-rule term, so a
        non-finite pre-state factor on that path cannot inject NaN."""
        block = model.DBlock(
            name="two_state",
            dynamics={
                "c": model.Control(["a"]),
                "a": lambda a, c: a - c,
                "b": lambda b: 0.9 * b,
                "u": lambda c: torch.log(c),
            },
            reward={"u": "consumer"},
        )
        bp = bellman.BellmanPeriod(block, "beta", {"beta": 0.9})

        like = torch.ones(3)
        transition_gradients = {"a": -torch.ones(3), "b": torch.zeros(3)}
        pre_state_gradients = {
            "m": {"a": 1.05 * torch.ones(3), "b": torch.full((3,), float("inf"))}
        }

        total = bellman._chain_rule_return_factor(
            bp, "c", transition_gradients, pre_state_gradients, like
        )

        self.assertTrue(torch.allclose(total, -1.05 * torch.ones(3), atol=1e-7))

    def test_grad_reward_composes_through_intermediates(self):
        """The reward gradient flows through intermediate dynamics (#129)."""
        block = model.DBlock(
            name="indirect_reward",
            dynamics={
                "m": lambda a: 1.05 * a,
                "c": model.Control(["m"]),
                "u": lambda m, c: torch.log(m - 0.5 * c),
            },
            reward={"u": "consumer"},
        )
        bp = bellman.BellmanPeriod(block, "beta", {"beta": 0.9})
        a = torch.tensor(1.0, requires_grad=True)
        c = torch.tensor(0.5, requires_grad=True)

        gradients = bp.grad_reward_function({"a": a}, {"c": c}, {"c": c, "a": a})

        # u = log(1.05 * a - 0.5 * c), so du/da = 1.05 / 0.8 = 1.3125
        # and du/dc = -0.5 / 0.8 = -0.625 at (a, c) = (1.0, 0.5)
        self.assertTrue(
            torch.allclose(gradients["u"]["a"], torch.tensor(1.3125), atol=1e-7)
        )
        self.assertTrue(
            torch.allclose(gradients["u"]["c"], torch.tensor(-0.625), atol=1e-7)
        )


class TestGradTransitionFunction(unittest.TestCase):
    """Direct tests for grad_transition_function."""

    def test_transition_gradient_simple(self):
        """For a_next = a - c, ∂a_next/∂c should be -1."""
        block = model.DBlock(
            name="simple_savings",
            dynamics={
                "c": model.Control(["a"]),
                "a": lambda a, c: a - c,
            },
            reward={"a": "consumer"},
        )
        bp = bellman.BellmanPeriod(block, "beta", {"beta": 0.9})

        a = torch.tensor(2.0, requires_grad=True)
        c = torch.tensor(0.5, requires_grad=True)

        grads = bp.grad_transition_function(
            {"a": a}, {"c": c}, {"c": c}, create_graph=True
        )

        # ∂a_next/∂c = -1
        self.assertIn("a", grads)
        self.assertIn("c", grads["a"])
        self.assertTrue(torch.allclose(grads["a"]["c"], torch.tensor(-1.0), atol=1e-6))


class TestGradPreStateFunction(unittest.TestCase):
    """Direct tests for grad_pre_state_function."""

    def test_pre_state_gradient_simple(self):
        """For m = R*a + y, ∂m/∂a should be R."""
        R_val = 1.04
        block = model.DBlock(
            name="pre_state_test",
            dynamics={
                "m": lambda a, R: R * a,
                "c": model.Control(["m"]),
                "a": lambda m, c: m - c,
            },
            reward={"a": "consumer"},
        )
        bp = bellman.BellmanPeriod(block, "beta", {"beta": 0.9, "R": R_val})

        a = torch.tensor(2.0, requires_grad=True)

        grads = bp.grad_pre_state_function(
            {"a": a},
            {"a": a},
            parameters={"beta": 0.9, "R": R_val},
            control_sym="c",
            create_graph=True,
        )

        # ∂m/∂a = R = 1.04
        self.assertIn("m", grads)
        self.assertIn("a", grads["m"])
        self.assertTrue(torch.allclose(grads["m"]["a"], torch.tensor(R_val), atol=1e-6))

    def test_missing_iset_raises(self):
        """grad_pre_state_function should raise when the control lacks an iset."""
        block = model.DBlock(
            name="no_iset",
            dynamics={
                "x": lambda a: a * 2,  # not a Control, no iset
            },
            reward={},
        )
        bp = bellman.BellmanPeriod(block, "beta", {"beta": 0.9})
        a = torch.tensor(1.0, requires_grad=True)

        with self.assertRaises(ValueError, msg="No control with pre-state found"):
            bp.grad_pre_state_function({"a": a}, {"a": a})


class TestEulerResidualErrorHandling(unittest.TestCase):
    """Test error branches in estimate_euler_residual."""

    def setUp(self):
        self.block = model.DBlock(
            name="simple",
            dynamics={
                "c": model.Control(["a"]),
                "a": lambda a, c: a - c,
                "u": lambda c: torch.log(c),
            },
            reward={"u": "consumer"},
        )
        self.bp = bellman.BellmanPeriod(self.block, "beta", {"beta": 0.9})

    def test_multi_control_returns_dict(self):
        """Multiple controls should return a dict of residuals."""
        _, multi_bp = _make_multi_control_bp()

        def df(s, sh, p):
            a = s["a"]
            return {"c1": a * 0.3, "c2": a * 0.2}

        result = bellman.estimate_euler_residual(
            multi_bp,
            df,
            {"a": torch.tensor([1.0])},
            {},
            {"beta": 0.9},
        )
        self.assertIsInstance(result, dict)
        self.assertIn("c1", result)
        self.assertIn("c2", result)
        for v in result.values():
            self.assertIsInstance(v, torch.Tensor)


class TestComputeControlsTypeError(unittest.TestCase):
    """Test compute_controls error handling."""

    def test_invalid_df_type_raises(self):
        block = model.DBlock(
            name="test",
            dynamics={"c": model.Control(["a"]), "a": lambda a, c: a - c},
            reward={},
        )
        bp = bellman.BellmanPeriod(block, "beta", {"beta": 0.9})

        with self.assertRaises(TypeError, msg="callable decision function or a dict"):
            bp.compute_controls(42, {"a": torch.tensor(1.0)})


class TestGetRewardSymsErrors(unittest.TestCase):
    """Test get_reward_syms error handling."""

    def test_invalid_agent_raises(self):
        block = model.DBlock(
            name="test",
            dynamics={"u": lambda c: c},
            reward={"u": "consumer"},
        )
        bp = bellman.BellmanPeriod(block, "beta", {"beta": 0.9})

        with self.assertRaises(ValueError, msg="No reward variables found"):
            bp.get_reward_syms(agent="nonexistent_agent")

    def test_no_rewards_raises(self):
        block = model.DBlock(name="test", dynamics={"x": lambda a: a}, reward={})
        bp = bellman.BellmanPeriod(block, "beta", {"beta": 0.9})

        with self.assertRaises(ValueError, msg="No reward variables found"):
            bp.get_reward_syms()


class TestExtractPeriodShocksErrors(unittest.TestCase):
    """Test _extract_period_shocks error handling."""

    def setUp(self):
        self.block = model.DBlock(
            name="with_shocks",
            shocks={"income": Normal(mu=1.0, sigma=0.1)},
            dynamics={
                "c": model.Control(["a"]),
                "a": lambda a, c, income: a - c + income,
                "u": lambda c: torch.log(c),
            },
            reward={"u": "consumer"},
        )
        self.bp = bellman.BellmanPeriod(self.block, "beta", {"beta": 0.9})

    def test_missing_period_0_shock_raises(self):
        """Missing _0 shock key should raise KeyError."""
        shocks = {"income_1": torch.tensor([1.0])}
        with self.assertRaises(KeyError, msg="income_0"):
            bellman._extract_period_shocks(self.bp, shocks)

    def test_missing_period_1_shock_raises(self):
        """Missing _1 shock key should raise KeyError."""
        shocks = {"income_0": torch.tensor([1.0])}
        with self.assertRaises(KeyError, msg="income_1"):
            bellman._extract_period_shocks(self.bp, shocks)


class TestEstimateBellmanFocResidual(unittest.TestCase):
    """Test estimate_bellman_foc_residual."""

    def setUp(self):
        self.block, self.bp = _make_consumption_savings_bp()

    def test_value_independent_of_the_control_contributes_zero(self):
        # With V(s') flat in the arrival state, dV/dc = 0 and the FOC residual
        # is the marginal reward alone: u'(c) = 1/(c + 1e-8) for u = log(c).
        def flat_value(states, shocks, params):
            return torch.full_like(states["wealth"], 3.0)

        def df(states, shocks, params):
            return {"consumption": 0.5 * states["wealth"]}

        states_t = {"wealth": torch.tensor([2.0, 4.0])}
        shocks = {
            "income_0": torch.tensor([1.0, 1.0]),
            "income_1": torch.tensor([1.2, 0.8]),
        }
        residual = bellman.estimate_bellman_foc_residual(
            self.bp, flat_value, df, states_t, shocks
        )["consumption"]

        expected = 1.0 / (torch.tensor([1.0, 2.0]) + 1e-8)
        self.assertTrue(torch.allclose(residual, expected), residual)

    def test_infinite_value_derivative_raises(self):
        # sqrt(w - w) is 0 with an infinite derivative, so dV/dc is -inf.
        def value(states, shocks, params):
            w = states["wealth"]
            return torch.sqrt(w - w.detach())

        def df(states, shocks, params):
            return {"consumption": 0.5 * states["wealth"]}

        shocks = {"income_0": torch.ones(2), "income_1": torch.ones(2)}
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            bellman.estimate_bellman_foc_residual(
                self.bp, value, df, {"wealth": torch.tensor([2.0, 4.0])}, shocks
            )

    def test_returns_finite_tensor_with_correct_shape(self):
        """FOC residual should match batch size and change with different policies."""

        def value_fn(states, shocks, params):
            return 10.0 * states["wealth"]

        def decision_fn_half(states, shocks, params):
            return {"consumption": 0.5 * states["wealth"]}

        def decision_fn_quarter(states, shocks, params):
            return {"consumption": 0.25 * states["wealth"]}

        states_t = {"wealth": torch.tensor([2.0, 4.0])}
        shocks = {
            "income_0": torch.tensor([1.0, 1.0]),
            "income_1": torch.tensor([1.2, 0.8]),
        }

        result_half = bellman.estimate_bellman_foc_residual(
            self.bp, value_fn, decision_fn_half, states_t, shocks
        )
        result_quarter = bellman.estimate_bellman_foc_residual(
            self.bp, value_fn, decision_fn_quarter, states_t, shocks
        )
        self.assertIsInstance(result_half, dict)
        residual_half = next(iter(result_half.values()))
        residual_quarter = next(iter(result_quarter.values()))
        self.assertEqual(residual_half.shape, (2,))
        self.assertTrue(torch.all(torch.isfinite(residual_half)))
        self.assertTrue(torch.all(torch.isfinite(residual_quarter)))
        # Different policies should produce different FOC residuals
        self.assertFalse(
            torch.allclose(residual_half, residual_quarter),
            "Different policies should produce different FOC residuals",
        )

    def test_multi_control_returns_dict(self):
        """Multi-control model should return a dict of finite residuals per control."""
        _, multi_bp = _make_multi_control_bp()

        def value_fn(states, shocks, params):
            return 5.0 * states["a"]

        def df(s, sh, p):
            return {"c1": s["a"] * 0.3, "c2": s["a"] * 0.2}

        result = bellman.estimate_bellman_foc_residual(
            multi_bp,
            value_fn,
            df,
            {"a": torch.tensor([1.0, 2.0])},
            {},
        )
        self.assertIsInstance(result, dict)
        self.assertEqual(set(result.keys()), {"c1", "c2"})
        for key, residual in result.items():
            self.assertIsInstance(
                residual, torch.Tensor, f"residual[{key}] not a tensor"
            )
            self.assertEqual(residual.shape, (2,), f"residual[{key}] wrong shape")
            self.assertTrue(
                torch.all(torch.isfinite(residual)),
                f"residual[{key}] contains non-finite values",
            )


class TestEnsureGrad(unittest.TestCase):
    """Test _ensure_grad helper."""

    def test_non_tensor_raises(self):
        """Non-tensor values should raise TypeError."""
        with self.assertRaises(TypeError, msg="must be a torch.Tensor"):
            bellman._ensure_grad({"c": 0.5}, "c")

    def test_already_has_grad(self):
        """A tensor that already requires grad comes back unchanged."""
        c = torch.tensor(0.5, requires_grad=True)
        result, controls = bellman._ensure_grad({"c": c}, "c")
        self.assertIs(result, c)

    def test_adds_grad(self):
        """A tensor that does not require grad comes back requiring it."""
        c = torch.tensor(0.5, requires_grad=False)
        result, controls = bellman._ensure_grad({"c": c}, "c")
        self.assertTrue(result.requires_grad)


class TestResolveDiscountFactor(unittest.TestCase):
    """Test resolve_discount_factor error handling."""

    def test_missing_discount_variable_raises(self):
        """KeyError when discount variable is not in post dict."""
        block = model.DBlock(
            name="test",
            dynamics={"c": model.Control(["a"]), "a": lambda a, c: a - c},
            reward={},
        )
        bp = bellman.BellmanPeriod(block, "nonexistent_var", {"beta": 0.9})
        post = {"a": torch.tensor(1.0)}

        with self.assertRaises(KeyError, msg="nonexistent_var"):
            bp.resolve_discount_factor(post)

    def test_resolves_scalar(self):
        """Resolves a scalar discount factor from post dict."""
        block = model.DBlock(
            name="test",
            dynamics={"c": model.Control(["a"]), "a": lambda a, c: a - c},
            reward={},
        )
        bp = bellman.BellmanPeriod(block, "beta", {"beta": 0.9})
        post = {"beta": 0.95, "a": torch.tensor(1.0)}

        result = bp.resolve_discount_factor(post)
        self.assertEqual(result, 0.95)


class TestEstimateBellmanResidualNaN(unittest.TestCase):
    """Test NaN/Inf handling in estimate_bellman_residual."""

    def setUp(self):
        self.block, self.bp = _make_consumption_savings_bp()

    def test_nan_value_function_raises(self):
        """ValueError when value function returns NaN."""

        def nan_value_fn(states, shocks, params):
            return torch.full_like(states["wealth"], float("nan"))

        def df(states, shocks, params):
            return {"consumption": 0.5 * states["wealth"]}

        states_t = {"wealth": torch.tensor([2.0])}
        shocks = {
            "income_0": torch.tensor([1.0]),
            "income_1": torch.tensor([1.0]),
        }

        with self.assertRaises(ValueError, msg="NaN or Inf"):
            bellman.estimate_bellman_residual(
                self.bp, nan_value_fn, df, states_t, shocks
            )

    def test_inf_value_function_raises(self):
        """ValueError when value function returns Inf."""

        def inf_value_fn(states, shocks, params):
            return torch.full_like(states["wealth"], float("inf"))

        def df(states, shocks, params):
            return {"consumption": 0.5 * states["wealth"]}

        states_t = {"wealth": torch.tensor([2.0])}
        shocks = {
            "income_0": torch.tensor([1.0]),
            "income_1": torch.tensor([1.0]),
        }

        with self.assertRaises(ValueError, msg="NaN or Inf"):
            bellman.estimate_bellman_residual(
                self.bp, inf_value_fn, df, states_t, shocks
            )


class TestSingleControlEulerReturnsDict(unittest.TestCase):
    """estimate_euler_residual should always return a dict."""

    def test_single_control_returns_dict(self):
        _, bp = _make_consumption_savings_bp()

        def df(s, sh, p):
            return {"consumption": 0.5 * s["wealth"]}

        result = bellman.estimate_euler_residual(
            bp,
            df,
            {"wealth": torch.tensor([2.0])},
            {"income_0": torch.tensor([1.0]), "income_1": torch.tensor([1.0])},
            {"beta": 0.9},
        )
        self.assertIsInstance(result, dict)
        self.assertIn("consumption", result)
        self.assertIsInstance(result["consumption"], torch.Tensor)


class TestOnePassPerObjective(unittest.TestCase):
    """An objective evaluation runs the block dynamics once.

    The reward symbols, the discount variable and the next-period arrival
    states are all entries of one ex post result, so reading them costs one
    pass over the dynamics rather than one pass each. The answers come out the
    same either way. These tests assert the pass count.
    """

    def test_lifetime_reward_runs_one_pass_per_period(self):
        bp = bellman.BellmanPeriod(model.DBlock(**block_data), "beta", parameters)

        def df(states_t, shocks_t, params):
            return {"c": states_t["a"] / 2}

        big_t = 4
        with count_calls(bp.block, "transition") as passes:
            bellman.estimate_discounted_lifetime_reward(
                bp, df, states_0, big_t, parameters=parameters
            )
        self.assertEqual(passes["n"], big_t)

    def test_bellman_residual_runs_one_pass(self):
        _, bp = _make_consumption_savings_bp()

        def vf(states_t, shocks_t, params):
            return 10.0 * states_t["wealth"]

        def df(states_t, shocks_t, params):
            return {"consumption": 0.5 * states_t["wealth"]}

        states_t = {"wealth": torch.tensor([2.0, 4.0])}
        shocks = {
            "income_0": torch.tensor([1.0, 1.0]),
            "income_1": torch.tensor([1.2, 0.8]),
        }
        with count_calls(bp.block, "transition") as passes:
            bellman.estimate_bellman_residual(bp, vf, df, states_t, shocks)
        self.assertEqual(passes["n"], 1)


class TestOnePassPerGradient(unittest.TestCase):
    """The marginal reward and the transition read one pass per control.

    One forward computation at one point gives both the reward's and the
    arrival states' derivatives with respect to a control. A single block pass
    serves both. The residuals come out the same either way. These tests
    assert the pass count; the residual tests check the numbers. Each control's pre-decision state here is an arrival state, so the
    envelope term doesn't need a pass of its own.
    """

    def _single(self):
        _, bp = _make_consumption_savings_bp()
        return (
            bp,
            lambda s, sh, p: {"consumption": 0.5 * s["wealth"]},
            lambda s, sh, p: 10.0 * s["wealth"],
            {"wealth": torch.tensor([2.0, 4.0])},
            {
                "income_0": torch.tensor([1.0, 1.0]),
                "income_1": torch.tensor([1.2, 0.8]),
            },
        )

    def _double(self):
        _, bp = _make_multi_control_bp()
        return (
            bp,
            lambda s, sh, p: {"c1": 0.2 * s["a"], "c2": 0.3 * s["a"]},
            lambda s, sh, p: 10.0 * s["a"],
            {"a": torch.tensor([2.0, 4.0])},
            {},
        )

    def test_euler_residual_runs_one_plus_two_passes_per_control(self):
        # One pass for the arrival states and discount factor, then per
        # control one at t (reward and transition together) and one at t+1.
        for n, case in ((1, self._single), (2, self._double)):
            bp, df, _, states, shocks = case()
            with count_calls(bp.block, "transition") as passes:
                bellman.estimate_euler_residual(bp, df, states, shocks)
            self.assertEqual(passes["n"], 1 + 2 * n, f"{n} control(s)")

    def test_foc_residual_runs_one_pass_per_control(self):
        # The per-control pass also yields the discount factor. All of the
        # FOC residual's work happens in the loop over controls.
        for n, case in ((1, self._single), (2, self._double)):
            bp, df, vf, states, shocks = case()
            with count_calls(bp.block, "transition") as passes:
                bellman.estimate_bellman_foc_residual(bp, vf, df, states, shocks)
            self.assertEqual(passes["n"], n, f"{n} control(s)")


def _decomposed_and_fused_bps():
    """One payoff in two parts, and the same payoff written as one symbol.

    The block declares ``upkeep`` FIRST, and it does not move with the control,
    what a decomposed utility looks like at its most awkward: reading one
    symbol reads the wrong one, and reading the wrong one here reads a payoff
    the decision cannot affect at all.
    """
    decomposed = model.DBlock(
        name="decomposed",
        dynamics={
            "c": model.Control(["a"]),
            "upkeep": lambda a: -0.3 * a,
            "u": lambda c: torch.log(c) - 0.1 * c,
            "a": lambda a, c: a - c,
        },
        reward={"upkeep": "consumer", "u": "consumer"},
    )
    fused = model.DBlock(
        name="fused",
        dynamics={
            "c": model.Control(["a"]),
            "u": lambda a, c: -0.3 * a + torch.log(c) - 0.1 * c,
            "a": lambda a, c: a - c,
        },
        reward={"u": "consumer"},
    )
    return (
        bellman.BellmanPeriod(decomposed, "beta", {"beta": 0.9}),
        bellman.BellmanPeriod(fused, "beta", {"beta": 0.9}),
    )


class TestAPayoffWrittenInSeveralParts(unittest.TestCase):
    """An additively decomposed utility is one payoff, and each estimator reads all of it.

    Every case here is the same claim under a different estimator: the
    decomposed block and the block whose single reward symbol is their sum are
    the same model, so they must return the same number.
    """

    def setUp(self):
        self.decomposed, self.fused = _decomposed_and_fused_bps()
        self.states = {"a": torch.tensor([2.0, 4.0])}
        self.df = lambda s, sh, p: {"c": 0.5 * s["a"]}
        self.vf = lambda s, sh, p: 10.0 * s["a"]

    def test_the_bellman_residual_reads_the_whole_payoff(self):
        # This one reads the reward LEVEL, so the part that does not move with
        # the control still belongs in it.
        both = bellman.estimate_bellman_residual(
            self.decomposed, self.vf, self.df, self.states, {}
        )
        one = bellman.estimate_bellman_residual(
            self.fused, self.vf, self.df, self.states, {}
        )

        self.assertTrue(torch.allclose(both, one))

    def test_the_euler_residual_differentiates_the_whole_payoff(self):
        # And this one reads the MARGINAL, so the part that does move with the
        # control belongs in it: the -0.1c term, which shifts the residual.
        both = bellman.estimate_euler_residual(
            self.decomposed, self.df, self.states, {}, {"beta": 0.9}
        )
        one = bellman.estimate_euler_residual(
            self.fused, self.df, self.states, {}, {"beta": 0.9}
        )

        self.assertEqual(set(both), {"c"})
        self.assertTrue(torch.allclose(both["c"], one["c"]))

    def test_the_foc_residual_differentiates_the_whole_payoff(self):
        both = bellman.estimate_bellman_foc_residual(
            self.decomposed, self.vf, self.df, self.states, {}
        )
        one = bellman.estimate_bellman_foc_residual(
            self.fused, self.vf, self.df, self.states, {}
        )

        self.assertTrue(torch.allclose(both["c"], one["c"]))

    def test_a_part_the_control_cannot_move_is_not_an_independent_payoff(self):
        # ``upkeep`` alone is structurally independent of ``c``, which is the
        # refusal these estimators raise. It is not a payoff on its own, so the
        # test belongs on the sum, and the sum does move with the control.
        residual = bellman.estimate_euler_residual(
            self.decomposed, self.df, self.states, {}, {"beta": 0.9}
        )

        self.assertTrue(torch.all(torch.isfinite(residual["c"])))


def _two_owner_bp():
    """Two agents, each drawing down its own stock at gross return R.

    B's payoff also counts A's control, so the sum of the two payoffs is not
    A's payoff. Each agent's optimal rule is the same constant share of its
    own stock, ``(1 - beta)``, whatever the other does.
    """
    block = model.DBlock(
        name="two_owners",
        dynamics={
            "c": model.Control(["a"], agent="A"),
            "d": model.Control(["b"], agent="B"),
            "uA": lambda c: torch.log(c),
            "uB": lambda c, d: torch.log(d) + 0.5 * c,
            "a": lambda a, c, R: R * (a - c),
            "b": lambda b, d, R: R * (b - d),
        },
        reward={"uA": "A", "uB": "B"},
    )
    calibration = {"beta": 0.9, "R": 1.05}
    return bellman.BellmanPeriod(block, "beta", calibration), calibration


class TestEulerResidualsBelongToTheirOwners(unittest.TestCase):
    """Each control's Euler residual differentiates its own agent's payoff."""

    def setUp(self):
        self.bp, self.calibration = _two_owner_bp()
        self.states = {"a": torch.tensor([1.0, 3.0]), "b": torch.tensor([2.0, 5.0])}

    def _rule(self, share):
        return lambda s, sh, p: {"c": share * s["a"], "d": share * s["b"]}

    def test_each_control_is_differentiated_against_its_owners_payoff(self):
        optimal = self._rule(1 - self.calibration["beta"])

        residual = bellman.estimate_euler_residual(
            self.bp, optimal, self.states, {}, self.calibration
        )

        self.assertEqual(set(residual), {"c", "d"})
        for sym in ("c", "d"):
            self.assertTrue(
                torch.allclose(residual[sym], torch.zeros(2), atol=1e-6), sym
            )

    def test_an_agent_gets_residuals_for_its_own_controls_only(self):
        optimal = self._rule(1 - self.calibration["beta"])

        residual = bellman.estimate_euler_residual(
            self.bp, optimal, self.states, {}, self.calibration, agent="A"
        )

        self.assertEqual(set(residual), {"c"})
        self.assertTrue(torch.allclose(residual["c"], torch.zeros(2), atol=1e-6))

    def test_a_suboptimal_rule_leaves_a_residual(self):
        # Rejection test for the two above: the same check fails a wrong rule.
        wrong = self._rule(0.5 * (1 - self.calibration["beta"]))

        residual = bellman.estimate_euler_residual(
            self.bp, wrong, self.states, {}, self.calibration
        )

        for sym in ("c", "d"):
            self.assertTrue(torch.all(residual[sym].abs() > 1e-2), sym)

    def _block_with(self, control, reward):
        block = model.DBlock(
            name="one_control",
            dynamics={
                "c": control,
                "uA": lambda c: torch.log(c),
                "uC": lambda c: c,
                "a": lambda a, c, R: R * (a - c),
            },
            reward=reward,
        )
        return bellman.BellmanPeriod(block, "beta", self.calibration)

    def test_an_agent_that_decides_no_control_is_refused(self):
        bp = self._block_with(model.Control(["a"], agent="A"), {"uA": "A", "uC": "C"})
        rule = lambda s, sh, p: {"c": 0.5 * s["a"]}  # noqa: E731

        with self.assertRaisesRegex(ValueError, "agent 'C' decides none"):
            bellman.estimate_euler_residual(
                bp, rule, {"a": self.states["a"]}, {}, self.calibration, agent="C"
            )

    def test_an_unattributed_control_among_several_owners_is_refused(self):
        bp = self._block_with(model.Control(["a"]), {"uA": "A", "uC": "C"})
        rule = lambda s, sh, p: {"c": 0.5 * s["a"]}  # noqa: E731

        with self.assertRaisesRegex(ValueError, "no agent attribution"):
            bellman.estimate_euler_residual(
                bp, rule, {"a": self.states["a"]}, {}, self.calibration, agent="A"
            )


class TestDerivativesThroughAnAggregate:
    """A per-sample derivative does not exist through an average of a population."""

    n = 16

    def tensors(self, **arrays):
        return {k: torch.tensor(v, dtype=torch.float64) for k, v in arrays.items()}

    def aiyagari(self):
        from skagent.models import aiyagari

        rng = np.random.default_rng(0)
        calibration = aiyagari.aiyagari_calibration(size=self.n)
        period = bellman.BellmanPeriod(aiyagari.aiyagari_block, "DiscFac", calibration)
        states = self.tensors(a=rng.uniform(1, 9, self.n))
        shocks = self.tensors(
            theta_0=rng.lognormal(0, 0.3, self.n), theta_1=rng.lognormal(0, 0.3, self.n)
        )
        return period, states, shocks

    def test_the_euler_residual_refuses_the_return_through_capital(self):
        period, states, shocks = self.aiyagari()
        with pytest.raises(
            ValueError,
            match=r"'z' depends on 'a' through \['K'\].*\['household'\], the batch axis",
        ):
            bellman.estimate_euler_residual(
                period, {"c": lambda z: 0.8 * z}, states, shocks, period.calibration
            )

    def test_the_bellman_foc_residual_refuses_it_too(self):
        period, states, shocks = self.aiyagari()
        with pytest.raises(ValueError, match=r"'z' depends on 'a' through \['K'\]"):
            bellman.estimate_bellman_foc_residual(
                period,
                lambda a: torch.log(a + 1),
                {"c": lambda z: 0.8 * z},
                states,
                shocks,
                period.calibration,
            )

    def off_path(self):
        """A population whose one aggregate reads income, which saving never moves."""
        person = model.Entity("person")
        income = model.DBlock(
            name="income",
            shocks={"eps": (Normal, {"sigma": "sigma"})},
            dynamics={"y": lambda y, eps: 0.5 * y + eps},
        )
        market = model.DBlock(
            name="market", dynamics={"Theta": lambda y: (y * y).mean() + 1}
        )
        household = model.DBlock(
            name="household",
            dynamics={
                "z": lambda a, y, Theta, R: R * a + 1 + y / Theta,
                "c": model.Control(["z"], upper_bound=lambda z: z, agent="person"),
                "u": lambda c: -1 / c,
                "a": lambda z, c: z - c,
            },
            reward={"u": "person"},
        )
        block = model.RBlock(
            name="economy",
            blocks=[
                model.RBlock(name="incomes", entity=person, blocks=[income]),
                market,
                model.RBlock(name="households", entity=person, blocks=[household]),
            ],
        )
        calibration = {"person": self.n, "R": 1.03, "sigma": 0.1, "DiscFac": 0.96}
        rng = np.random.default_rng(0)
        states = self.tensors(a=rng.uniform(1, 3, self.n), y=rng.normal(0, 0.1, self.n))
        shocks = self.tensors(
            eps_0=rng.normal(0, 0.1, self.n), eps_1=rng.normal(0, 0.1, self.n)
        )
        return bellman.BellmanPeriod(block, "DiscFac", calibration), states, shocks

    def test_an_aggregate_off_the_controls_path_leaves_the_return_per_sample(self):
        period, states, shocks = self.off_path()
        residual = bellman.estimate_euler_residual(
            period, {"c": lambda z: 0.5 * z}, states, shocks, period.calibration
        )
        assert torch.isfinite(residual["c"]).all()

        tracked = {k: v.clone().requires_grad_() for k, v in states.items()}
        grads = period.grad_pre_state_function(
            tracked, wrt={"a": tracked["a"]}, shocks={"eps": shocks["eps_0"]}
        )
        assert torch.allclose(
            grads["z"]["a"], torch.full((self.n,), 1.03, dtype=torch.float64)
        )

    def test_the_derivative_that_crosses_it_is_refused(self):
        period, states, shocks = self.off_path()
        tracked = {k: v.clone().requires_grad_() for k, v in states.items()}
        with pytest.raises(ValueError, match=r"'z' depends on 'y' through \['Theta'\]"):
            period.grad_pre_state_function(
                tracked, wrt=tracked, shocks={"eps": shocks["eps_0"]}
            )


class TestTheBatchIsOnePopulation:
    """On a block that averages over a class, the batch is that class's instances."""

    def period(self, **calibration):
        from skagent.models import aiyagari

        return bellman.BellmanPeriod(aiyagari.aiyagari_block, "DiscFac", calibration)

    def calibration(self):
        from skagent.models import aiyagari

        return aiyagari.aiyagari_calibration(size=16)

    @pytest.mark.parametrize(
        "shape", [(8,), (2, 16)], ids=["fewer-households", "two-economies"]
    )
    def test_a_batch_that_is_not_one_population_is_refused(self, shape):
        period = self.period(**self.calibration())
        states = {"a": torch.full(shape, 5.0, dtype=torch.float64)}
        theta = torch.ones(shape, dtype=torch.float64)

        with pytest.raises(ValueError, match=r"its 16 instances.*'a'"):
            period.post_function(
                states, {"c": 0.5 * states["a"]}, shocks={"theta": theta}
            )

    def test_a_class_without_a_size_is_refused(self):
        calibration = self.calibration()
        del calibration["household"]
        period = self.period(**calibration)
        states = {"a": torch.full((16,), 5.0, dtype=torch.float64)}

        with pytest.raises(
            ValueError, match="no integer size for it under 'household'"
        ):
            period.compute_pre_state(
                "c", states, shocks={"theta": torch.ones(16, dtype=torch.float64)}
            )

    def krusell_smith(self):
        from skagent.models import krusell_smith

        return bellman.BellmanPeriod(
            krusell_smith.krusell_smith_block,
            "DiscFac",
            krusell_smith.paper_calibration(size=6),
        )

    def test_an_aggregate_shock_is_drawn_once_for_the_population(self):
        from skagent.algos import maliar

        period = self.krusell_smith()

        def save_a_third(states, shocks, parameters):
            w = period.compute_pre_state(
                "c", states, shocks=shocks, parameters=parameters
            )["w"]
            return {"c": 0.7 * w}

        states = {
            "a": torch.full((6,), 3.0, dtype=torch.float64),
            "y": torch.zeros(6, dtype=torch.float64),
            "Z": torch.zeros(6, dtype=torch.float64),
        }
        final = maliar.simulate_forward(
            states, period, save_a_third, period.calibration, 3
        )

        assert final["Z"].unique().numel() == 1
        assert final["Z"][0] != 0
        assert final["y"].unique().numel() == 6

    def test_an_aggregate_state_that_varies_along_the_batch_is_refused(self):
        period = self.krusell_smith()
        states = {
            "a": torch.full((6,), 3.0, dtype=torch.float64),
            "y": torch.zeros(6, dtype=torch.float64),
            "Z": torch.tensor([0.0, 0.0, 0.0, 0.01, 0.01, 0.01], dtype=torch.float64),
        }
        shocks = period.draw_shocks(6)

        with pytest.raises(ValueError, match=r"These vary along it: \['Z'\]"):
            period.compute_pre_state("c", states, shocks=shocks)
