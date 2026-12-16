"""
Tools for the implementation of the Maliar, Maliar, and Winant (JME '21) method.

This method relies on a simpler problem representation than that elaborated
by the skagent Block system.

.. note::
   Shock draws here are Monte Carlo only; structured draws (e.g. exact
   discretizations) could be supported via BellmanPeriod.

"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Callable, Optional

import torch

import skagent.ann as ann
import skagent.utils as utils
from skagent.grid import Grid

if TYPE_CHECKING:
    from skagent.bellman import BellmanPeriod


def generate_givens_from_states(
    states: Grid, bellman_period: BellmanPeriod, shock_copies: int
) -> Grid:
    """
    Generate omega_i values of the MMW JME '21 method.

    Parameters
    ----------
    states : Grid
        A grid of starting state values (exogenous and endogenous).
    bellman_period : BellmanPeriod
        The period whose shocks are drawn. It resolves them against its own
        calibration, so the draws follow its generator.
    shock_copies : int
        Number of copies of the shocks to be included. Must be >= 1.

    Returns
    -------
    Grid
        Grid containing states augmented with shock copies.
    """
    n = states.n()
    new_shock_values = {}

    for i in range(shock_copies):
        shock_values = bellman_period.draw_shocks(n)
        new_shock_values.update(
            {f"{sym}_{i}": shock_values[sym] for sym in shock_values}
        )

    givens = states.update_from_dict(new_shock_values)

    return givens


def _givens_sampler(
    states: Grid | Callable[[], Grid], bellman_period: BellmanPeriod, shock_copies: int
) -> Callable[[], Grid]:
    """Return a function that draws one training grid per call.

    Each call draws ``shock_copies`` new copies of every shock and attaches
    them to the states: the same states at every call when *states* is a
    Grid, and a new draw from it when *states* is a callable.
    """

    def draw() -> Grid:
        drawn = states if isinstance(states, Grid) else states()
        if not isinstance(drawn, Grid):
            raise TypeError(
                f"states must return a Grid at every draw, got {type(drawn).__name__}"
            )
        return generate_givens_from_states(drawn, bellman_period, shock_copies)

    return draw


def _next_training_states(
    states: Grid | Callable[[], Grid],
    bellman_period: BellmanPeriod,
    decision_function: Callable,
    parameters: dict,
    simulation_steps: int,
) -> Grid | Callable[[], Grid]:
    """Return the training states of the next iteration.

    A panel (a Grid) is simulated forward ``simulation_steps`` periods under
    *decision_function*. A sampler (a callable) is returned unchanged, since it
    draws new states at every epoch.
    """
    if callable(states):
        return states
    next_states = simulate_forward(
        states,
        bellman_period,
        decision_function,
        parameters,
        simulation_steps,
    )
    return Grid.from_dict({k: v.detach() for k, v in next_states.items()})


def simulate_forward(
    states_t: Grid | dict,
    bellman_period: BellmanPeriod,
    decision_function: Callable,
    parameters: dict,
    big_t: int,
) -> dict:
    """
    Simulate the model forward for a specified number of periods.

    Parameters
    ----------
    states_t : Grid or dict
        Initial state values.
    bellman_period : BellmanPeriod
        The Bellman period containing model dynamics.
    decision_function : Callable
        Function mapping (states, shocks, parameters) to controls.
    parameters : dict
        Model parameters.
    big_t : int
        Number of time periods to simulate forward. If 0, returns the
        initial states unchanged.

    Returns
    -------
    dict
        Final state values after big_t periods.

    Raises
    ------
    ValueError
        If big_t < 0 or if states_t is an empty dict.
    """
    if big_t < 0:
        raise ValueError(f"big_t must be non-negative, got {big_t}")

    if isinstance(states_t, Grid):
        n = states_t.n()
        states_t = states_t.to_dict()
    else:
        if not states_t:
            raise ValueError("states_t cannot be an empty dict")
        n = len(states_t[next(iter(states_t.keys()))])

    for _ in range(big_t):
        shocks_t = bellman_period.draw_shocks(n)

        # Reconcile shock dimensions with state dimensions (see Grid.from_dict())
        states_template = states_t[next(iter(states_t.keys()))]
        shocks_t = {
            sym: utils.reconcile(states_template, shocks_t[sym]) for sym in shocks_t
        }

        controls_t = decision_function(states_t, shocks_t, parameters)

        states_t = bellman_period.transition_function(
            states_t, controls_t, shocks=shocks_t, parameters=parameters
        )

    return states_t


def _validate_training_inputs(
    bellman_period,
    loss_function,
    parameters,
    max_iterations,
    tolerance,
    shock_copies,
    simulation_steps,
    network_width,
    epochs_per_iteration,
    states_0_n,
    lr,
    grad_clip,
    policy_net=None,
):
    """Validate all inputs for :func:`maliar_training_loop`."""
    if bellman_period is None:
        raise TypeError("bellman_period cannot be None")
    if not callable(loss_function):
        raise TypeError(
            f"loss_function must be callable, got {type(loss_function).__name__}"
        )
    if parameters is None:
        raise TypeError(
            "parameters cannot be None; pass an empty dict if no parameters are needed"
        )

    for name, val in [
        ("max_iterations", max_iterations),
        ("shock_copies", shock_copies),
        ("simulation_steps", simulation_steps),
        ("network_width", network_width),
        ("epochs_per_iteration", epochs_per_iteration),
    ]:
        utils.require_positive_integer(name, val)
    if tolerance <= 0:
        raise ValueError(f"tolerance must be > 0, got {tolerance}")
    ann._validate_train_args(epochs_per_iteration, lr, grad_clip)
    _validate_training_states(states_0_n)
    if policy_net is not None and not isinstance(policy_net, ann.BlockPolicyNet):
        raise TypeError(
            f"policy_net must be a BlockPolicyNet, got {type(policy_net).__name__}"
        )


def _validate_training_states(states_0_n):
    """Validate the panel or state sampler of :func:`maliar_training_loop`.

    A sampler is checked at each draw, by :func:`~skagent.ann.train_block_nn`.
    """
    if callable(states_0_n):
        return
    if not isinstance(states_0_n, Grid):
        raise TypeError(
            "states_0_n must be a Grid instance or a callable returning one, "
            f"got {type(states_0_n).__name__}"
        )
    if states_0_n.n() < 1:
        raise ValueError("states_0_n must contain at least one state")


def _check_convergence(prev_params, curr_params, tolerance, prev_loss, current_loss):
    """Decide whether the training loop has converged this iteration.

    Parameters
    ----------
    prev_params, curr_params : array-like
        Flattened network parameters before and after the iteration; their
        L2 difference drives parameter convergence.
    tolerance : float
        Threshold applied to both the parameter difference and the loss
        difference; satisfying either alone counts as converged.
    prev_loss : float or None
        Loss from the previous iteration. ``None`` on the first iteration,
        in which case loss convergence is skipped.
    current_loss : float or None
        Loss from this iteration. Must be a Python scalar (or ``None``);
        loss convergence is skipped when either loss is ``None``.

    Returns
    -------
    tuple
        ``(param_diff, loss_diff, param_converged, loss_converged)``; the
        loop has converged when either flag is set.
    """
    if current_loss is not None and not isinstance(current_loss, (int, float)):
        raise TypeError(
            f"current_loss must be a Python scalar (int or float), "
            f"got {type(current_loss).__name__}. "
            "Ensure the loss function returns a scalar via .item()."
        )
    param_diff = utils.compute_parameter_difference(prev_params, curr_params)
    param_converged = param_diff < tolerance

    loss_diff = None
    loss_converged = False
    if prev_loss is not None and current_loss is not None:
        loss_diff = abs(current_loss - prev_loss)
        loss_converged = loss_diff < tolerance

    return param_diff, loss_diff, param_converged, loss_converged


def _log_iteration(
    iteration,
    param_diff,
    loss_diff,
    current_loss,
    param_converged=False,
    loss_converged=False,
):
    """Emit a single log line for the current iteration."""
    if param_converged or loss_converged:
        reasons = []
        if param_converged:
            reasons.append(f"parameters (diff={param_diff:.2e})")
        if loss_converged:
            reasons.append(f"loss (diff={loss_diff:.2e})")
        reason_str = ", ".join(reasons)
        logging.info(f"Converged after {iteration + 1} iterations by {reason_str}")
    else:
        msg = f"Iteration {iteration + 1}: param_diff={param_diff:.2e}"
        if current_loss is not None:
            msg += f", loss={current_loss:.2e}"
            if loss_diff is not None:
                msg += f" (loss_diff={loss_diff:.2e})"
        logging.info(msg)


def maliar_training_loop(
    bellman_period: BellmanPeriod,
    loss_function: Callable,
    states_0_n: Grid | Callable[[], Grid],
    parameters: dict,
    shock_copies: int = 2,
    max_iterations: int = 5,
    tolerance: float = 1e-6,
    random_seed: Optional[int] = None,
    simulation_steps: int = 1,
    network_width: int = 16,
    epochs_per_iteration: int = 250,
    lr: float = 0.001,
    policy_net: Optional[ann.BlockPolicyNet] = None,
    grad_clip: Optional[float] = 1.0,
) -> tuple:
    r"""
    Run the Maliar, Maliar, and Winant (JME '21) training loop.

    Trains a single neural network policy to minimize empirical risk (loss)
    on a panel of states drawn forward through the model dynamics. This
    helper trains a :class:`~skagent.ann.BlockPolicyNet`, built internally
    unless *policy_net* supplies one; it builds a policy-only network. A
    shared-backbone :class:`~skagent.ann.BlockPolicyValueNet` is a
    subclass, so *policy_net* may be one: the optimizer then updates all of
    its weights, and the value head trains whenever *loss_function* depends
    on it, as a :class:`~skagent.loss.BellmanEquationLoss` built on the
    network's own value function does.

    The loop maps onto the MMW JME'21 algorithm steps as follows:
    :func:`_validate_training_inputs` and the network construction below
    cover Step 1 (initialize topology and coefficients); the per-iteration
    :func:`~skagent.ann.train_block_nn` call is Step 2 (minimize the
    empirical risk :math:`\Xi^n(\theta)`); the returned network is the Step 3
    trained approximation :math:`\varphi(\cdot, \theta)`.

    Every epoch trains on a new draw of the shocks, as Step 2 of MMW's
    Algorithm 1 prescribes. The states come from *states_0_n*. When it is a
    Grid, every epoch of an iteration uses that panel of states, and forward
    simulation moves the panel between iterations. When it is a callable, it
    draws new states at every epoch in place of the simulation; MMW (2021,
    Section 4) train this way, drawing a state uniformly from an interval at
    every epoch.

    Parameters
    ----------
    bellman_period : BellmanPeriod
        A model definition containing block dynamics and transitions.
    loss_function : Callable
        The empirical risk function :math:`\Xi^n` from MMW JME'21. This
        function is passed to the neural network training routine as
        ``loss_function(decision_function, input_grid) -> loss_tensor``.
    states_0_n : Grid or Callable[[], Grid]
        A panel of starting states for training, which must contain at least
        one state, or a function of no arguments that returns a Grid of
        states. The function is called at the start of every epoch.
    parameters : dict
        Given parameters for the model.
    shock_copies : int, optional
        Number of shock copies to include in the training set
        :math:`\{\omega_i\}`. Must match the expected number of shock copies
        in the loss function. Must be >= 1. Default is 2.
    max_iterations : int, optional
        Maximum number of training loop iterations before stopping.
        Must be >= 1. Default is 5.
    tolerance : float, optional
        Convergence tolerance. Training stops when either the L2 norm of
        parameter changes or the absolute difference in loss is below this
        threshold. Satisfying either criterion alone is sufficient.
        Must be > 0. Default is 1e-6.
    random_seed : int, optional
        Random seed for reproducibility. Default is None.
    simulation_steps : int, optional
        Number of time steps to simulate forward when determining the next
        training set :math:`\{\omega_i\}`. Higher values let the training
        states explore more of the state space at higher computational cost.
        Must be >= 1. Default is 1. Not used when *states_0_n* is a callable.
    network_width : int, optional
        Width of hidden layers in the policy neural network.
        Must be >= 1. Default is 16.
    epochs_per_iteration : int, optional
        Number of training epochs per iteration.
        Must be >= 1. Default is 250.
    lr : float, optional
        Learning rate for the internal Adam optimizer. The optimizer is
        created once and reused across iterations to preserve momentum.
        Must be > 0. Default is 0.001.
    policy_net : BlockPolicyNet or BlockPolicyValueNet, optional
        The network to train, which is trained in place and returned, so a
        decision rule solved earlier can be the starting point. Its weights are
        the loop's initial parameters, and *network_width* is not used. By
        default a network is built with *network_width* and initialized afresh.
    grad_clip : float or None, optional
        Largest gradient norm, over all network parameters, that an optimizer
        step uses: :func:`~skagent.ann.train_block_nn` rescales a larger
        gradient down to this norm before each step. None turns clipping off,
        as in Maliar, Maliar and Winant (2021). Must be > 0 or None. Default is
        1.0.

    Returns
    -------
    tuple
        ``(trained_policy_network, training_states)`` where
        ``trained_policy_network`` is the trained
        :class:`~skagent.ann.BlockPolicyNet` and ``training_states`` is the
        :class:`~skagent.grid.Grid` of states from the final iteration (the
        convergence point if training converged early, otherwise the states
        after ``max_iterations`` steps). When *states_0_n* is a callable,
        ``training_states`` is one more draw from it.

    Raises
    ------
    ValueError
        If max_iterations < 1, tolerance <= 0, shock_copies < 1,
        simulation_steps < 1, network_width < 1, epochs_per_iteration < 1,
        lr <= 0, grad_clip <= 0, or states_0_n contains no states.
    TypeError
        If bellman_period or parameters is None, loss_function is not
        callable, a count argument is not an integer, states_0_n is neither a
        Grid nor a callable, a callable states_0_n returns something other
        than a Grid, or policy_net is not a BlockPolicyNet.
    RuntimeError
        If training diverges: the loss becomes non-finite at some iteration.
    """
    _validate_training_inputs(
        bellman_period,
        loss_function,
        parameters,
        max_iterations,
        tolerance,
        shock_copies,
        simulation_steps,
        network_width,
        epochs_per_iteration,
        states_0_n,
        lr,
        grad_clip,
        policy_net,
    )

    if random_seed is not None:
        torch.manual_seed(random_seed)

    if policy_net is None:
        bpn = ann.BlockPolicyNet(bellman_period, width=network_width)
    else:
        bpn = policy_net
    optimizer = torch.optim.Adam(bpn.parameters(), lr=lr)
    states = states_0_n
    prev_loss = None

    for iteration in range(max_iterations):
        prev_params = utils.extract_parameters(bpn)

        bpn, current_loss, optimizer = ann.train_block_nn(
            bpn,
            _givens_sampler(states, bellman_period, shock_copies),
            loss_function,
            epochs=epochs_per_iteration,
            optimizer=optimizer,
            grad_clip=grad_clip,
        )

        # train_block_nn stops at the first non-finite loss with the last finite
        # weights. Checking before the convergence test stops a trainer that
        # halted before its first step from reading as a zero parameter change.
        if not math.isfinite(current_loss):
            raise RuntimeError(
                f"Training diverged at iteration {iteration + 1}: the loss is "
                f"{current_loss}. train_block_nn's warning names the epoch."
            )

        curr_params = utils.extract_parameters(bpn)
        param_diff, loss_diff, param_converged, loss_converged = _check_convergence(
            prev_params,
            curr_params,
            tolerance,
            prev_loss,
            current_loss,
        )

        _log_iteration(
            iteration,
            param_diff,
            loss_diff,
            current_loss,
            param_converged,
            loss_converged,
        )
        prev_loss = current_loss

        if param_converged or loss_converged:
            break

        states = _next_training_states(
            states,
            bellman_period,
            bpn.get_decision_function(),
            parameters,
            simulation_steps,
        )
    else:
        logging.warning(
            f"Training completed without convergence after {max_iterations} iterations."
        )

    if callable(states):
        return bpn, states()
    return bpn, states
