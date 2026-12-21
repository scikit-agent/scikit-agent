from conftest import (
    case_0,
    case_1,
    case_2,
    case_3,
    case_5,
    case_6,
    case_7,
    case_8,
    case_9,
    case_10,
    case_11,
)
import math
import numpy as np
import os
import skagent.ann as ann
import skagent.bellman as bellman
import skagent.grid as grid
import skagent.loss as loss
import skagent.models.perfect_foresight as pfm
import torch
import unittest

from skagent.block import Control, DBlock

# Deterministic test seed - change this value to modify all seeding
# Using same seed as test_maliar.py for consistency across test suite
TEST_SEED = 10077693

# Device selection (but no global state modification at import time)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def empty_iset_period():
    """Return a Bellman period whose one control has an empty information set."""
    block = DBlock(
        name="empty_iset",
        dynamics={
            "c": Control([], lower_bound=0.0, upper_bound=1.0, agent="a"),
            "a": lambda a, c: a - c,
            "u": lambda c: torch.log(c),
        },
        reward={"u": "a"},
    )
    return bellman.BellmanPeriod(block, "beta", {"beta": 0.9})


class test_ann_lr(unittest.TestCase):
    def setUp(self):
        # Set deterministic state for each test (avoid global state interference in parallel runs)
        torch.manual_seed(TEST_SEED)
        np.random.seed(TEST_SEED)
        # Ensure PyTorch uses deterministic algorithms when possible
        torch.use_deterministic_algorithms(True, warn_only=True)
        # Set CUDA deterministic behavior for reproducible tests
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    def test_case_0(self):
        edlrl = loss.EstimatedDiscountedLifetimeRewardLoss(case_0["bp"], big_t=1)

        states_0_N = case_0["givens"]

        bpn = ann.BlockPolicyNet(case_0["bp"], width=16)
        ann.train_block_nn(bpn, states_0_N, edlrl, epochs=250)

        c_ann = bpn.decision_function(states_0_N.to_dict(), {}, {})["c"]

        # Is this result stochastic? How are the network weights being initialized?
        self.assertTrue(
            torch.allclose(c_ann, torch.zeros(c_ann.shape).to(device), atol=0.0015)
        )

    def test_case_1(self):
        edlrl = loss.EstimatedDiscountedLifetimeRewardLoss(case_1["bp"], big_t=1)

        given_0_N = case_1["givens"][1]

        bpn = ann.BlockPolicyNet(case_1["bp"], width=16)
        ann.train_block_nn(bpn, given_0_N, edlrl, epochs=500)

        c_ann = bpn.decision_function(
            # TODO -- make this from the Grid
            {"a": given_0_N["a"]},
            {"theta": given_0_N["theta_0"]},
            {},
        )["c"]

        errors = c_ann.flatten() - given_0_N.to_dict()["theta_0"]

        # Is this result stochastic? How are the network weights being initialized?
        self.assertTrue(
            torch.allclose(errors, torch.zeros(errors.shape).to(device), atol=0.03)
        )

    def test_case_1_2(self):
        """
        Running case 1 with big_t == 2
        """
        edlrl = loss.EstimatedDiscountedLifetimeRewardLoss(case_1["bp"], big_t=2)

        given_0_N = case_1["givens"][2]

        bpn = ann.BlockPolicyNet(case_1["bp"], width=16)
        ann.train_block_nn(bpn, given_0_N, edlrl, epochs=500)

        c_ann = bpn.decision_function(
            {"a": given_0_N["a"]},
            {"theta": given_0_N["theta_0"]},
            {},
        )["c"]

        errors = c_ann.flatten() - given_0_N["theta_0"]

        # Is this result stochastic? How are the network weights being initialized?
        self.assertTrue(
            torch.allclose(errors, torch.zeros(errors.shape).to(device), atol=0.03)
        )

    def test_case_2(self):
        edlrl = loss.EstimatedDiscountedLifetimeRewardLoss(case_2["bp"], big_t=1)

        given_0_N = case_2["givens"]

        bpn = ann.BlockPolicyNet(case_2["bp"], width=8)
        ann.train_block_nn(bpn, given_0_N, edlrl, epochs=100)

        # optimal DR is c = 0 = E[theta]

        # Just a smoke test. Since the information set to the control
        # actually gives no information, training isn't effective...

    def test_case_3(self):
        # A period of its own, seeded, so the draws are reproducible.
        bp = bellman.BellmanPeriod(
            case_3["block"],
            "beta",
            case_3["calibration"],
            rng=np.random.default_rng(TEST_SEED),
        )

        edlrl = loss.EstimatedDiscountedLifetimeRewardLoss(bp, big_t=1)

        given_0_N = case_3["givens"][1]

        bpn = ann.BlockPolicyNet(case_3["bp"], width=8)
        ann.train_block_nn(bpn, given_0_N, edlrl, epochs=300)

        c_ann = bpn.decision_function(
            {"a": given_0_N["a"]},
            {
                "theta": given_0_N["theta_0"],
                "psi": given_0_N["psi_0"],
            },
            {},
        )["c"]
        given_m = given_0_N["a"] + given_0_N["theta_0"]

        self.assertTrue(torch.allclose(c_ann.flatten(), given_m.flatten(), atol=0.03))

    def test_case_3_2(self):
        edlrl = loss.EstimatedDiscountedLifetimeRewardLoss(case_3["bp"], big_t=2)

        given_0_N = case_3["givens"][2]

        bpn = ann.BlockPolicyNet(case_3["bp"], width=8)
        ann.train_block_nn(bpn, given_0_N, edlrl, epochs=300)

        c_ann = bpn.decision_function(
            {"a": given_0_N["a"]},
            {
                "theta": given_0_N["theta_0"],
                "psi": given_0_N["psi_0"],
            },
            {},
        )["c"]
        given_m = given_0_N["a"] + given_0_N["theta_0"]

        self.assertTrue(torch.allclose(c_ann.flatten(), given_m.flatten(), atol=0.04))

    def test_case_5_double_bounded_upper_binds(self):
        edlrl = loss.EstimatedDiscountedLifetimeRewardLoss(case_5["bp"], big_t=1)

        given_0_N = case_5["givens"]

        bpn = ann.BlockPolicyNet(case_5["bp"], width=8)
        ann.train_block_nn(bpn, given_0_N, edlrl, epochs=300)

        c_ann = bpn.decision_function(
            {"a": given_0_N["a"]},
            {"theta": given_0_N["theta_0"]},
            {},
        )["c"]

        self.assertTrue(
            torch.allclose(c_ann.flatten(), given_0_N["a"].flatten(), atol=0.03)
        )

    def test_case_6_double_bounded_lower_binds(self):
        edlrl = loss.EstimatedDiscountedLifetimeRewardLoss(case_6["bp"], big_t=1)

        given_0_N = case_6["givens"]

        bpn = ann.BlockPolicyNet(case_6["bp"], width=8)
        ann.train_block_nn(bpn, given_0_N, edlrl, epochs=300)

        c_ann = bpn.decision_function(
            {"a": given_0_N["a"]},
            {"theta": given_0_N["theta_0"]},
            {},
        )["c"]

        self.assertTrue(
            torch.allclose(c_ann.flatten(), given_0_N["a"].flatten(), atol=0.03)
        )

    def test_case_7_only_lower_bound(self):
        edlrl = loss.EstimatedDiscountedLifetimeRewardLoss(case_7["bp"], big_t=1)

        given_0_N = case_7["givens"]

        bpn = ann.BlockPolicyNet(case_7["bp"], width=8)
        ann.train_block_nn(bpn, given_0_N, edlrl, epochs=300)

        c_ann = bpn.decision_function(
            {"a": given_0_N["a"]},
            {"theta": given_0_N["theta_0"]},
            {},
        )["c"]

        self.assertTrue(
            torch.allclose(
                c_ann.flatten(), torch.zeros(c_ann.shape).to(device) + 1, atol=0.03
            )
        )

    def test_case_8_only_upper_bound(self):
        edlrl = loss.EstimatedDiscountedLifetimeRewardLoss(case_8["bp"], big_t=1)

        given_0_N = case_8["givens"]

        bpn = ann.BlockPolicyNet(case_8["bp"], width=8)
        ann.train_block_nn(bpn, given_0_N, edlrl, epochs=300)

        c_ann = bpn.decision_function(
            {"a": given_0_N["a"]},
            {"theta": given_0_N["theta_0"]},
            {},
        )["c"]

        self.assertTrue(
            torch.allclose(c_ann.flatten(), given_0_N["a"].flatten(), atol=0.03)
        )

    def test_numeric_bounds_match_callable_bounds(self):
        """Raw-number bounds build a policy network identical to one declared
        with equivalent zero-argument callables, and both respect the open
        bounds. Would fail if the numeric-bound path were dropped or scaled
        differently from the callable path."""

        def _block(lb, ub):
            return DBlock(
                **{
                    "name": "numeric-vs-callable bounds",
                    "shocks": {},
                    "dynamics": {
                        "c": Control(["a"], lower_bound=lb, upper_bound=ub),
                        "a2": lambda a, c: a - c,
                        "u": lambda c: c,
                    },
                    "reward": {"u": "consumer"},
                }
            )

        cal = {"beta": 0.9}
        bp_num = bellman.BellmanPeriod(_block(0.0, 1.0), "beta", cal)
        bp_cb = bellman.BellmanPeriod(_block(lambda: 0.0, lambda: 1.0), "beta", cal)

        net_num = ann.BlockPolicyNet(bp_num, width=8, init_seed=TEST_SEED)
        net_cb = ann.BlockPolicyNet(bp_cb, width=8, init_seed=TEST_SEED)

        states = {"a": torch.linspace(0.1, 2.0, 16, device=device)}
        c_num = net_num.decision_function(states, {}, {})["c"]
        c_cb = net_cb.decision_function(states, {}, {})["c"]

        self.assertTrue(
            torch.allclose(c_num, c_cb),
            "numeric and callable bound declarations gave different policies",
        )
        self.assertTrue(
            bool((c_num > 0.0).all()) and bool((c_num < 1.0).all()),
            f"numeric-bounded policy escaped the open interval (0, 1): {c_num}",
        )

    def test_case_9_empty_information_set(self):
        loss_fn = loss.EstimatedDiscountedLifetimeRewardLoss(case_9["bp"], big_t=2)

        given_0_N = case_9["givens"]

        bpn = ann.BlockPolicyNet(case_9["bp"], width=8)
        ann.train_block_nn(bpn, given_0_N, loss_fn, epochs=300)

        c_ann = bpn.decision_function(
            {"a": given_0_N["a"]},
            {},
            {},
        )["c"]

        self.assertTrue(
            torch.allclose(
                c_ann.flatten(), torch.full_like(c_ann.flatten(), 3.0), atol=0.04
            )
        )

    def test_lifetime_reward_perfect_foresight(self):
        ### Model data

        pfblock = pfm.block_no_shock
        pfbp = bellman.BellmanPeriod(pfblock, "DiscFac", pfm.calibration)

        ### Loss function
        edlrl = loss.EstimatedDiscountedLifetimeRewardLoss(pfbp, big_t=1)

        ### Setting up the training

        states_0_N = grid.Grid.from_config(
            {
                "a": {"min": 0, "max": 3, "count": 5},
                "p": {"min": 0, "max": 1, "count": 4},
            }
        )

        bpn = ann.BlockPolicyNet(pfbp, width=8)
        ann.train_block_nn(bpn, states_0_N, edlrl, epochs=100)

        ## This is just a smoke test.


class test_ann_multiple_controls(unittest.TestCase):
    def setUp(self):
        pass

    def test_case_10_multiple_controls(self):
        # Control policy networks for each control in the block.
        cpns = {}

        # Invent Policy Neural Networks for each Control variable.
        for control_sym in case_10["bp"].get_controls():
            cpns[control_sym] = ann.BlockPolicyNet(
                case_10["bp"], control_sym=control_sym
            )

        dict_of_decision_rules = {
            k: v
            for d in [
                cpns[control_sym].get_decision_rule(length=case_10["givens"].n())
                for control_sym in cpns
            ]
            for k, v in d.items()
        }

        # train for control_sym1 with decision rule from the other net
        # for 'c'
        ann.train_block_nn(
            cpns["c"],
            case_10["givens"],
            loss.StaticRewardLoss(case_10["bp"], other_dr=dict_of_decision_rules),
            epochs=200,
        )

        # train for control_sym2 with decision rule from other net
        ann.train_block_nn(
            cpns["d"],
            case_10["givens"],
            loss.StaticRewardLoss(case_10["bp"], other_dr=dict_of_decision_rules),
            epochs=200,
        )

        # Train the policy neural network for 'c' again to refine its decision rule.
        # This step ensures that 'c' is optimized with the updated decision rules
        # from the other networks, improving the overall policy performance.

        ann.train_block_nn(
            cpns["c"],
            case_10["givens"],
            loss.StaticRewardLoss(case_10["bp"], other_dr=dict_of_decision_rules),
            epochs=100,
        )

        rewards = case_10["bp"].reward_function(
            {"a": case_10["givens"]["a"]},
            {},
            parameters=case_10["calibration"],
            decision_rules=dict_of_decision_rules,
        )

        self.assertTrue(
            torch.allclose(
                rewards["u"], torch.zeros(rewards["u"].shape).to(device), atol=0.03
            )
        )


class test_block_policy_value_net(unittest.TestCase):
    """Test the new value function capabilities in ann.py"""

    def setUp(self):
        """Set up a simple test block for value function testing."""
        # Set deterministic state for each test (avoid global state interference in parallel runs)
        torch.manual_seed(TEST_SEED)
        np.random.seed(TEST_SEED)
        # Ensure PyTorch uses deterministic algorithms when possible
        torch.use_deterministic_algorithms(True, warn_only=True)
        # Set CUDA deterministic behavior for reproducible tests
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    def test_block_policy_value_net__case_1(self):
        """Joint training of the policy and value heads, set up as policy training is."""

        # Create networks
        policy_value_net = ann.BlockPolicyValueNet(case_1["bp"])

        drs, vf = policy_value_net.get_policy_and_value_functions(10)

        self.assertIn("c", drs)

        # Test value network predictions
        test_states = {"a": torch.tensor([2.0])}
        value_estimates = vf(test_states, {"theta": torch.tensor([1.0])}, {})
        self.assertIsInstance(value_estimates, torch.Tensor)
        self.assertEqual(value_estimates.shape, (1,))
        self.assertTrue(
            torch.all(torch.isfinite(value_estimates)),
            "Value head produced non-finite estimates",
        )

        # Shared backbone: the value head adds only a single Linear(width, 1)
        # on top of the policy network's parameters, rather than a second
        # full network. This pins down the defining property of the PR.
        policy_only = ann.BlockPolicyNet(case_1["bp"])
        n_shared = sum(p.numel() for p in policy_value_net.parameters())
        n_policy_only = sum(p.numel() for p in policy_only.parameters())
        width = policy_value_net.width
        self.assertEqual(
            n_shared,
            n_policy_only + width + 1,
            "BlockPolicyValueNet should add exactly one value head "
            "(width weights + 1 bias) on top of the shared policy backbone",
        )

    def test_block_policy_value_net__case_11(self):
        """BlockPolicyValueNet forward pass returns (policy, value) 2-tuple with correct shapes."""
        pvnet = ann.BlockPolicyValueNet(case_11["bp"])

        # Build an input tensor matching the iset size on the same device as the network
        n_samples = 5
        n_iset = len(pvnet.iset)
        x = torch.randn(n_samples, n_iset, device=device)

        policy, value = pvnet(x)

        self.assertEqual(policy.shape, (n_samples, 1))
        self.assertEqual(value.shape, (n_samples, 1))
        self.assertIsInstance(policy, torch.Tensor)
        self.assertIsInstance(value, torch.Tensor)
        self.assertTrue(
            torch.all(torch.isfinite(policy)), "Policy head produced non-finite output"
        )
        self.assertTrue(
            torch.all(torch.isfinite(value)), "Value head produced non-finite output"
        )

    def test_block_value_net__case_1(self):
        """BlockValueNet maps the control's information set to finite scalar values."""
        value_net = ann.BlockValueNet(case_1["bp"])

        # Inputs are exactly the control's information set (the states visible
        # to the policy), never the control itself, and set the network's input
        # width.
        self.assertEqual(set(value_net.iset), set(value_net.cobj.iset))
        self.assertNotIn(value_net.control_sym, value_net.iset)
        self.assertEqual(value_net.n_inputs, len(value_net.iset))

        test_states = {"a": torch.tensor([2.0, 3.0])}
        test_shocks = {"theta": torch.tensor([1.0, 1.0])}
        values = value_net.value_function(test_states, test_shocks, {})
        self.assertIsInstance(values, torch.Tensor)
        self.assertEqual(values.shape, (2,))
        self.assertTrue(
            torch.all(torch.isfinite(values)),
            "BlockValueNet produced non-finite value estimates",
        )
        # get_value_function returns a callable equivalent to value_function.
        vf = value_net.get_value_function()
        self.assertTrue(torch.allclose(vf(test_states, test_shocks, {}), values))

        # Standalone value net: one unconstrained scalar output, separate from
        # any policy network (not the shared-backbone BlockPolicyValueNet).
        self.assertEqual(value_net.n_outputs, 1)
        x = torch.randn(4, len(value_net.iset), device=device)
        self.assertEqual(value_net(x).shape, (4, 1))


class TestTrainBlockNNValidation(unittest.TestCase):
    """Test input validation in train_block_nn."""

    def setUp(self):
        torch.manual_seed(TEST_SEED)
        self.bpn = ann.BlockPolicyNet(case_0["bp"], width=8)
        self.inputs = case_0["givens"]
        # Loss function that produces gradients: mean-square of the network output
        self.loss_fn = lambda df, g: df["c"](*[g[k].flatten() for k in ["a"]]) ** 2

    def test_zero_epochs_raises(self):
        with self.assertRaises(ValueError, msg="epochs must be a positive integer"):
            ann.train_block_nn(self.bpn, self.inputs, self.loss_fn, epochs=0)

    def test_negative_epochs_raises(self):
        with self.assertRaises(ValueError):
            ann.train_block_nn(self.bpn, self.inputs, self.loss_fn, epochs=-1)

    def test_numpy_integer_epochs_train(self):
        # maliar_training_loop accepts any numbers.Integral for
        # epochs_per_iteration and passes it straight through, so a count read
        # off a numpy array has to be a valid epoch count here as well.
        before = [p.detach().clone() for p in self.bpn.parameters()]
        ann.train_block_nn(self.bpn, self.inputs, self.loss_fn, epochs=np.int64(2))
        moved = any(
            not torch.equal(b, p) for b, p in zip(before, self.bpn.parameters())
        )
        self.assertTrue(moved, "two epochs of training left every parameter fixed")

    def test_zero_lr_raises(self):
        with self.assertRaises(ValueError, msg="lr must be > 0"):
            ann.train_block_nn(self.bpn, self.inputs, self.loss_fn, lr=0.0)

    def test_negative_lr_raises(self):
        with self.assertRaises(ValueError):
            ann.train_block_nn(self.bpn, self.inputs, self.loss_fn, lr=-0.001)

    def test_zero_grad_clip_raises(self):
        with self.assertRaises(ValueError, msg="grad_clip must be > 0 or None"):
            ann.train_block_nn(self.bpn, self.inputs, self.loss_fn, grad_clip=0.0)

    def test_none_grad_clip_allowed(self):
        _, loss, _ = ann.train_block_nn(
            self.bpn, self.inputs, self.loss_fn, epochs=1, grad_clip=None
        )
        # grad_clip=None must be accepted and still produce a real, finite
        # loss (confirms a training step actually ran, not just that it
        # returned non-None).
        self.assertIsInstance(loss, float)
        self.assertTrue(
            np.isfinite(loss), "grad_clip=None run produced a non-finite loss"
        )


class TestTrainBlockNNSampledInputs(unittest.TestCase):
    """A callable ``inputs`` draws a new training grid at every epoch."""

    def setUp(self):
        torch.manual_seed(TEST_SEED)
        self.bp = case_0["bp"]
        self.grid = case_0["givens"]

    def _grid_at(self, value, count=4):
        """Return a grid whose single state column is constant at *value*."""
        return grid.Grid.from_dict({"a": torch.full((count,), float(value))})

    def _recording_loss(self, seen):
        """Return a loss that records the state column of each grid it receives."""

        def loss_fn(df, g):
            seen.append(g["a"].detach().clone())
            return df["c"](g["a"]) ** 2

        return loss_fn

    def test_a_callable_is_drawn_once_per_epoch(self):
        calls = []

        def draw():
            calls.append(None)
            return self.grid

        bpn = ann.BlockPolicyNet(self.bp, width=8)
        ann.train_block_nn(bpn, draw, self._recording_loss([]), epochs=7)

        self.assertEqual(len(calls), 7)

    def test_each_epoch_trains_on_the_grid_drawn_for_it(self):
        drawn = []

        def draw():
            drawn.append(self._grid_at(len(drawn) + 1))
            return drawn[-1]

        seen = []
        bpn = ann.BlockPolicyNet(self.bp, width=8)
        ann.train_block_nn(bpn, draw, self._recording_loss(seen), epochs=5)

        self.assertEqual(len(seen), 5)
        for epoch, (states, grid_drawn) in enumerate(zip(seen, drawn)):
            self.assertTrue(
                torch.equal(states, grid_drawn["a"]),
                f"epoch {epoch} trained on {states}, drew {grid_drawn['a']}",
            )

    def test_a_fixed_grid_trains_as_a_callable_returning_it(self):
        # The Grid is the special case of a sampler that always returns the
        # same states, so the two runs must agree loss for loss and weight
        # for weight from the same initial network.
        runs = []
        for inputs in (self.grid, lambda: self.grid):
            torch.manual_seed(TEST_SEED)
            bpn = ann.BlockPolicyNet(self.bp, width=8)
            losses = []

            def loss_fn(df, g, losses=losses):
                value = df["c"](g["a"]) ** 2
                losses.append(value.mean().item())
                return value

            _, final_loss, _ = ann.train_block_nn(bpn, inputs, loss_fn, epochs=6)
            runs.append((losses, final_loss, list(bpn.parameters())))

        (losses_grid, final_grid, params_grid), (losses_fn, final_fn, params_fn) = runs
        self.assertEqual(losses_grid, losses_fn)
        self.assertEqual(final_grid, final_fn)
        for p_grid, p_fn in zip(params_grid, params_fn):
            self.assertTrue(torch.equal(p_grid, p_fn))

    def test_the_batch_length_follows_each_draw(self):
        # A control with an empty information set takes its batch length
        # from the grid, so a decision rule built for the first draw would
        # return the wrong number of values for a later, larger one.
        bp = empty_iset_period()
        counts = iter([3, 5, 3, 5])
        lengths = []

        def loss_fn(df, g):
            values = df["c"]()
            lengths.append(values.shape[0])
            return (values - g["a"]) ** 2

        bpn = ann.BlockPolicyNet(bp, width=8)
        ann.train_block_nn(
            bpn, lambda: self._grid_at(0.5, next(counts)), loss_fn, epochs=4
        )

        self.assertEqual(lengths, [3, 5, 3, 5])

    def test_a_callable_returning_no_grid_raises(self):
        # simulate_forward returns a dict of columns, so a sampler built on it
        # can hand back a dict by mistake.
        bpn = ann.BlockPolicyNet(self.bp, width=8)
        with self.assertRaisesRegex(TypeError, "Grid.*dict"):
            ann.train_block_nn(
                bpn,
                lambda: {"a": torch.ones(3)},
                self._recording_loss([]),
                epochs=1,
            )


class TestEmptyInformationSet(unittest.TestCase):
    """A control with an empty information set gets one value per state, all equal.

    With an empty information set the network is a constant, so the batch
    size has to come from the states it is evaluated at.
    """

    def setUp(self):
        torch.manual_seed(TEST_SEED)
        self.bp = empty_iset_period()
        self.states = {"a": torch.linspace(1.0, 5.0, 5, device=device)}

    def _assert_constant_batch(self, values):
        self.assertEqual(values.shape, (5,))
        self.assertTrue(torch.all(values == values[0]), values)

    def test_policy_net_decision(self):
        net = ann.BlockPolicyNet(self.bp, width=8)
        self._assert_constant_batch(net.decision_function(self.states, {}, {})["c"])

    def test_value_net_value(self):
        net = ann.BlockValueNet(self.bp, width=8)
        self._assert_constant_batch(net.value_function(self.states, {}, {}))

    def test_policy_value_net_decision_and_value(self):
        net = ann.BlockPolicyValueNet(self.bp, width=8)
        self._assert_constant_batch(net.decision_function(self.states, {}, {})["c"])
        self._assert_constant_batch(net.value_function(self.states, {}, {}))


class TestNetInitialisation(unittest.TestCase):
    """Seeded and copied initial weights reproduce the network they name."""

    def test_copy_weights_from_reproduces_the_source(self):
        source = ann.Net(n_inputs=2, n_outputs=1, width=8, init_seed=1)
        copy = ann.Net(n_inputs=2, n_outputs=1, width=8, copy_weights_from=source)
        x = torch.randn(4, 2, device=device)
        self.assertTrue(torch.equal(copy(x), source(x)))
        self.assertEqual(len(list(copy.parameters())), len(list(source.parameters())))

    def test_policy_value_net_seed_fixes_the_value_head(self):
        bp = case_0["bp"]
        first = ann.BlockPolicyValueNet(bp, width=8, init_seed=3)
        torch.randn(100)  # move the global RNG between the two constructions
        second = ann.BlockPolicyValueNet(bp, width=8, init_seed=3)
        for a, b in zip(first.parameters(), second.parameters()):
            self.assertTrue(torch.equal(a, b))

    def test_normal_scheme_is_the_default(self):
        default = ann.Net(n_inputs=3, n_outputs=2, width=8, init_seed=5)
        named = ann.Net(
            n_inputs=3, n_outputs=2, width=8, init_seed=5, init_scheme="normal"
        )
        for a, b in zip(default.parameters(), named.parameters()):
            self.assertTrue(torch.equal(a, b))
        for layer in [*default.layers, default.output]:
            self.assertTrue(torch.all(layer.bias == 0))

    def test_glorot_he_uniform_bounds(self):
        # TensorFlow takes a bias vector's length as its fan, so He-uniform biases lie
        # in +-sqrt(6 / out_features); the first layer's fan_in of 3 would give
        # a bound of 1.41, and its draws would overshoot 0.31.
        net = ann.Net(
            n_inputs=3,
            n_outputs=2,
            width=64,
            init_seed=5,
            init_scheme="glorot_he_uniform",
        )
        for layer in [*net.layers, net.output]:
            weight_bound = math.sqrt(6 / (layer.in_features + layer.out_features))
            bias_bound = math.sqrt(6 / layer.out_features)
            for values, bound in (
                (layer.weight.detach(), weight_bound),
                (layer.bias.detach(), bias_bound),
            ):
                self.assertLessEqual(values.abs().max().item(), bound)
                # With n >= 64 uniform draws, each tail beyond 0.8 of the
                # bound is missed with probability 0.9**n < 0.002; the normal
                # scheme's draws stay well inside these bounds.
                if values.numel() >= 64:
                    self.assertGreater(values.max().item(), 0.8 * bound)
                    self.assertLess(values.min().item(), -0.8 * bound)

    def test_seeded_construction_leaves_the_global_rng_unchanged(self):
        # torch.nn.Linear draws default weights when it is created, before
        # init_scheme redraws them; those draws must not move the global RNG.
        for scheme in ("normal", "glorot_he_uniform"):
            with self.subTest(init_scheme=scheme):
                state = torch.get_rng_state()
                ann.BlockPolicyValueNet(
                    case_0["bp"], width=8, init_seed=3, init_scheme=scheme
                )
                self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_glorot_he_uniform_seed_reproduces(self):
        bp = case_0["bp"]
        first = ann.BlockPolicyNet(
            bp, width=8, init_seed=3, init_scheme="glorot_he_uniform"
        )
        torch.randn(100)  # move the global RNG between the two constructions
        second = ann.BlockPolicyNet(
            bp, width=8, init_seed=3, init_scheme="glorot_he_uniform"
        )
        for a, b in zip(first.parameters(), second.parameters()):
            self.assertTrue(torch.equal(a, b))

    def test_unknown_init_scheme_raises(self):
        with self.assertRaisesRegex(ValueError, "init_scheme"):
            ann.Net(n_inputs=2, n_outputs=1, init_scheme="orthogonal")


class TestInputTransform(unittest.TestCase):
    """Hidden layers read a transformed information-set column; bounds read it raw.

    A transform rescales an input whose values span orders of magnitude, so the
    hidden layers can resolve it, while each bound is still evaluated at the
    value its constraint is written in.
    """

    def setUp(self):
        torch.manual_seed(TEST_SEED)
        self.a = torch.tensor([0.5, 20.0, 1e3, 1e6], device=device)
        self.theta = torch.tensor([-0.8, -0.1, 0.3, 0.9], device=device)

    def test_policy_hidden_layers_read_the_transformed_column(self):
        # case_1's control reads (a, theta) and is unbounded, so the output is
        # the network's own; transforming only `a` must equal feeding asinh(a).
        plain = ann.BlockPolicyNet(case_1["bp"], width=8, init_seed=1)
        scaled = ann.BlockPolicyNet(
            case_1["bp"], width=8, init_seed=1, input_transform={"a": torch.asinh}
        )
        torch.testing.assert_close(
            scaled.get_decision_rule()["c"](self.a, self.theta),
            plain.get_decision_rule()["c"](torch.asinh(self.a), self.theta),
        )

    def test_value_hidden_layers_read_the_transformed_column(self):
        for cls in (ann.BlockValueNet, ann.BlockPolicyValueNet):
            with self.subTest(net=cls.__name__):
                plain = cls(case_1["bp"], width=8, init_seed=1)
                scaled = cls(
                    case_1["bp"],
                    width=8,
                    init_seed=1,
                    input_transform={"a": torch.asinh},
                )
                shocks = {"theta": self.theta}
                torch.testing.assert_close(
                    scaled.value_function({"a": self.a}, shocks, {}),
                    plain.value_function({"a": torch.asinh(self.a)}, shocks, {}),
                )

    def test_bounds_read_the_raw_column(self):
        # case_8's control is capped at its information set, c <= a. A cap read
        # from asinh(a) would hold c under 7.6 at a = 1e3 and 14.5 at a = 1e6.
        net = ann.BlockPolicyNet(
            case_8["bp"], width=8, input_transform={"a": torch.asinh}
        )
        a = self.a[2:]
        c = net.get_decision_rule()["c"](a)
        self.assertTrue(torch.all(c < a), c)
        self.assertTrue(torch.all(c > torch.asinh(a)), c)

    def test_a_column_outside_the_information_set_is_refused(self):
        with self.assertRaisesRegex(ValueError, "'m'"):
            ann.BlockPolicyNet(case_8["bp"], input_transform={"m": torch.asinh})

    def test_a_transform_that_is_not_callable_is_refused(self):
        with self.assertRaisesRegex(TypeError, "callable"):
            ann.BlockPolicyNet(case_8["bp"], input_transform={"a": 2.0})
