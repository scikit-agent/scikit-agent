from __future__ import annotations

import inspect
import logging
import numbers
from functools import lru_cache
import matplotlib.pyplot as plt
import numpy as np
import torch

# CO_VARARGS | CO_VARKEYWORDS: a function taking only ``*args`` or ``**kwargs``
# accepts arguments while its argument counts are zero.
_CO_VAR_ARGUMENTS = inspect.CO_VARARGS | inspect.CO_VARKEYWORDS


@lru_cache(maxsize=1024)
def _param_names_cached(fun):
    return tuple(inspect.signature(fun).parameters)


def param_names(fun):
    """
    The names of ``fun``'s parameters, in order.

    Equivalent to ``tuple(inspect.signature(fun).parameters)``, memoized on the
    function object. ``inspect.signature`` costs on the order of ten
    microseconds, and the block machinery asks the same functions for their
    argument names once per variable per pass.

    Parameters
    ----------
    fun : callable

    Returns
    -------
    tuple of str
    """
    try:
        return _param_names_cached(fun)
    except TypeError:
        # An unhashable callable cannot be memoized; answer it directly.
        return tuple(inspect.signature(fun).parameters)


def takes_arguments(fun):
    """
    Whether ``fun`` accepts at least one argument.

    For a plain Python function the answer is read off the code object, which
    is constant-time and needs no memo. Callers asking this question are often
    handed a function built fresh for the call -- a decision rule wrapping a
    candidate action, say -- for which a memo keyed on the function object
    would miss every time.

    Parameters
    ----------
    fun : callable

    Returns
    -------
    bool
    """
    if inspect.isfunction(fun) and not hasattr(fun, "__signature__"):
        code = fun.__code__
        return bool(
            code.co_argcount
            or code.co_kwonlyargcount
            or code.co_flags & _CO_VAR_ARGUMENTS
        )
    return bool(param_names(fun))


def apply_fun_to_vals(fun, vals):
    """
    Applies a function to the arguments defined in `vals`.
    This is equivalent to `fun(**vals)`, except
    that `vals` may contain keys that are not named arguments
    of `fun`.

    Parameters
    ----------
    fun: callable

    vals: dict
    """
    # TODO: Can this just be `fun(**vals)` ?
    return fun(*[vals[var] for var in param_names(fun)])


def reconcile(vec_a, vec_b):
    """
    Returns a new vector with the values of vec_b but with
    the object type and shape of vec_a.
    """
    target_shape = vec_a.shape

    if isinstance(vec_a, np.ndarray):
        if isinstance(vec_b, torch.Tensor):
            vec_b_np = vec_b.cpu().numpy()
        else:
            vec_b_np = vec_b

        if vec_b_np.shape == target_shape:
            return vec_b_np
        else:
            return vec_b_np.reshape(target_shape)
    if isinstance(vec_a, torch.Tensor):
        if isinstance(vec_b, np.ndarray):
            vec_b_torch = torch.FloatTensor(vec_b).to(vec_a.device)
        else:
            vec_b_torch = vec_b.to(vec_a.device)

        if vec_b_torch.shape == target_shape:
            return vec_b_torch
        else:
            return vec_b_torch.reshape(target_shape)


def create_vectorized_function_wrapper_with_mapping(lambda_func, param_to_column):
    """
    Create a vectorized wrapper that automatically maps lambda parameters
    to correct tensor columns based on a parameter-to-column mapping.

    Args:
        lambda_func: Original lambda function
        param_to_column: A mapping from parameter names to columns of a tensor
    """

    def wrapper(input_tensor):
        # Extract the relevant columns for each parameter
        param_tensors = {}
        for param_name, col_idx in param_to_column.items():
            param_tensors[param_name] = input_tensor[:, col_idx]

        # Apply function with correct parameter mapping
        try:
            # Try vectorized application first
            result = lambda_func(**param_tensors)
            if not torch.is_tensor(result):
                result = torch.tensor(
                    result, dtype=input_tensor.dtype, device=input_tensor.device
                )
            return result.unsqueeze(1) if result.dim() == 1 else result
        except Exception as e:
            # Fallback to row-by-row if vectorization fails
            logging.warning(f"Vectorization failed ({e}), falling back to row-by-row")
            results = []
            for i in range(input_tensor.shape[0]):
                row_params = {
                    param_name: input_tensor[i, col_idx].item()
                    for param_name, col_idx in param_to_column.items()
                }
                result = lambda_func(**row_params)
                results.append(result)
            return torch.tensor(
                results, dtype=input_tensor.dtype, device=input_tensor.device
            ).unsqueeze(1)

    return wrapper


def extract_parameters(network):
    """Extract all parameters from a PyTorch network into a flat tensor."""
    params = []
    for param in network.parameters():
        params.append(param.data.view(-1))
    return torch.cat(params) if params else torch.tensor([])


def compute_parameter_difference(params1, params2):
    """Compute the L2 norm of the difference between two parameter vectors."""
    if len(params1) != len(params2):
        return float("inf")
    return torch.norm(params1 - params2).item()


def fischer_burmeister(
    a: torch.Tensor, h: torch.Tensor, eps: float = 1e-12
) -> torch.Tensor:
    r"""Compute the Fischer-Burmeister function for smooth complementarity.

    The Fischer-Burmeister function replaces the complementarity conditions
    :math:`a \geq 0,\; h \geq 0,\; ah = 0` with the equivalent smooth equation:

    .. math::

        \text{FB}(a, h) = a + h - \sqrt{a^2 + h^2} = 0

    This is differentiable everywhere, unlike :math:`\min(a, h) = 0`.

    Following Maliar et al. (2021, JME) equation (25).

    Parameters
    ----------
    a : torch.Tensor
        First argument, a quantity that must be nonnegative.
        :class:`~skagent.loss.EulerEquationLoss` passes an optimality-condition
        residual, in the units of the reward's marginal, or a slack.
    h : torch.Tensor
        Second argument, the complementary quantity. The loss passes a slack, in
        the units of the control, or a nested Fischer-Burmeister term. The two
        arguments need not share units, and their relative scale moves the
        zero of the regularized function.
    eps : float, optional
        Regularization constant added inside the square root to keep the
        gradient finite at the origin. At the default ``eps=1e-12``,
        ``FB(0, 0) = -sqrt(eps) ≈ -1e-6`` rather than exactly zero.
        This is below typical convergence tolerances but should be
        accounted for in tests or with very tight tolerances.

    Returns
    -------
    torch.Tensor
        Fischer-Burmeister residual. Approximately zero when the
        complementarity conditions are satisfied.
    """
    if eps <= 0:
        raise ValueError(f"eps must be > 0, got {eps}")
    return a + h - torch.sqrt(a**2 + h**2 + eps)


def require_positive_integer(name: str, val) -> None:
    """Raise unless *val* is an integer of at least one.

    ``numbers.Integral`` accepts Python int and numpy integers (e.g.
    ``np.int64`` from array indexing), which a bare ``int`` check rejects.

    Raises
    ------
    TypeError
        If *val* is not an integer.
    ValueError
        If *val* is less than one.
    """
    if not isinstance(val, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    if val < 1:
        raise ValueError(f"{name} must be >= 1, got {val}")


def tracked(t: torch.Tensor) -> torch.Tensor:
    """Return *t* if it tracks gradients, else a detached copy that does.

    The copy is a new leaf, so it can stand in a ``wrt`` dict of
    :func:`compute_gradients_for_tensors`.
    """
    return t if t.requires_grad else t.detach().requires_grad_(True)


def compute_gradients_for_tensors(
    tensors_dict: dict[str, torch.Tensor],
    wrt: dict[str, torch.Tensor],
    create_graph: bool = False,
) -> dict[str, dict[str, torch.Tensor]]:
    """
    Compute gradients for a dictionary of tensors with respect to variables.

    This function computes gradients using PyTorch's autograd. It is used by
    the gradient methods on BellmanPeriod (``grad_reward_function``,
    ``grad_transition_function``, and ``grad_pre_state_function``).

    For batched inputs, this computes the diagonal of the Jacobian: for each
    batch element *i*, we compute ∂target[i]/∂var[i]. The implementation
    uses ``grad(target.sum(), var)``, which yields the correct diagonal
    whenever target[i] depends only on var[i] (sample-independence). This
    assumption holds when each batch element is computed independently,
    which is the case for element-wise reward and transition functions in
    this library.

    For scalar inputs, ``.sum()`` is a no-op, so the same code path handles
    both cases without branching.

    Parameters
    ----------
    tensors_dict : dict[str, torch.Tensor]
        Dictionary mapping symbol names to tensors to compute gradients for.
    wrt : dict[str, torch.Tensor]
        Dictionary of variables to compute gradients with respect to.
        Keys are variable names, values are tensors with ``requires_grad=True``.
    create_graph : bool, optional
        If True, the graph of the derivative is constructed, allowing
        higher-order derivatives and end-to-end training. Default: False.

    Returns
    -------
    dict[str, dict[str, torch.Tensor]]
        Nested dictionary of gradients for each tensor symbol and variable:
        ``{tensor_sym: {var_name: gradient}}``. A variable with no
        computational graph path to the target receives a zero tensor,
        which is the value of the partial derivative under structural
        independence.

    Raises
    ------
    ValueError
        If a ``wrt`` tensor does not have ``requires_grad=True``.
    """
    for var_name, var_tensor in wrt.items():
        if not var_tensor.requires_grad:
            raise ValueError(
                f"Variable '{var_name}' in wrt does not require gradients. "
                "Set requires_grad=True on the tensor before differentiating."
            )

    def _zeros(var_tensor: torch.Tensor) -> torch.Tensor:
        # Under create_graph=True the zero must be connected to the graph, for
        # higher-order differentiation through it.
        return var_tensor * 0 if create_graph else torch.zeros_like(var_tensor)

    gradients: dict[str, dict[str, torch.Tensor]] = {}
    for tensor_sym, target_tensor in tensors_dict.items():
        gradients[tensor_sym] = {}
        for var_name, var_tensor in wrt.items():
            if not target_tensor.requires_grad:
                # The target does not depend on any variable, so every
                # partial is zero.
                gradients[tensor_sym][var_name] = _zeros(var_tensor)
                continue

            grad_result = torch.autograd.grad(
                target_tensor.sum(),
                var_tensor,
                retain_graph=True,
                create_graph=create_graph,
                allow_unused=True,
            )[0]
            if grad_result is None:
                grad_result = _zeros(var_tensor)
            gradients[tensor_sym][var_name] = grad_result

    return gradients


def plot_block_diagram(
    block, title=None, calibration=None, figsize=(9, 7), discount=None
):
    """Render *block*'s model diagram into a new matplotlib figure.

    :meth:`~skagent.block.Block.display` shows the diagram in a notebook and
    returns the image; this puts the image on a figure instead, which is what a
    script or a documentation gallery needs. It also avoids ``display``'s side
    effect of emitting the SVG through IPython, which in a plain script prints a
    line of noise.

    Parameters
    ----------
    block : Block
        The block to draw.
    title : str, optional
        Figure title. Omitted if not given.
    calibration : dict, optional
        Passed to :meth:`~skagent.block.Block.visualize`, where it says which
        symbols are static rather than dynamic. Defaults to empty.
    figsize : tuple of float
        Figure size in inches, for diagrams that are wider than they are tall or
        the reverse.
    discount : str, optional
        The calibration symbol serving as the discount factor, passed to
        :meth:`~skagent.block.Block.visualize`.
    """
    img, _ = block.visualize(
        {} if calibration is None else calibration,
        title="",  # the figure's title is set below; the graph carries no second one
        discount=discount,
    ).get_image()

    plt.figure(figsize=figsize)
    plt.imshow(img)
    plt.axis("off")
    if title is not None:
        plt.title(title)
    plt.tight_layout()


def any_nan(value):
    """Whether *value* holds a NaN, whatever kind of number carries it.

    A guard spelled ``isinstance(value, np.ndarray) and np.any(np.isnan(value))``
    passes a Python float and a numpy scalar without looking at them, because
    neither is an ndarray: ``isinstance(np.float64("nan"), np.ndarray)`` is
    ``False``. So such a guard holds for the shapes a caller happens to produce
    rather than for the values it is checking, and a mechanism returning one
    number where another returns one per grid point is unguarded.

    Parameters
    ----------
    value : number, ndarray or torch.Tensor
        The value to look at. A type :func:`numpy.isnan` cannot read raises
        rather than being reported as free of NaN.

    Returns
    -------
    bool
    """
    if isinstance(value, torch.Tensor):
        return bool(torch.any(torch.isnan(value)))
    return bool(np.any(np.isnan(value)))
