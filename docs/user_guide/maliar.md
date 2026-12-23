# Solving Models with the Maliar Method

Grid-based methods such as {doc}`value backwards induction <algorithms>` solve a
model by covering its state space with points, and that approach collapses as
states accumulate. Ten points per state is 100 points in two states, and a
million in six. Refining the grid or adding a state multiplies the work rather
than adding to it, which is the curse of dimensionality.

The Maliar method (Maliar, Maliar, and Winant 2021) gets around it in two ways.
It represents the decision rule as a neural network, so the policy is stored in
a fixed set of weights instead of a structure that grows with the state space.
It then redraws its own training states by simulating the model forward, so the
network keeps being retrained on the region the model actually visits rather
than on whatever region a fixed grid happened to cover.

The method is also model-based, and that distinguishes it from the
reinforcement-learning approaches described in {doc}`algorithms`. An RL
algorithm such as PPO treats the model as a black box, learning only from
rewards it observes by interacting with it. The Maliar method takes the model's
equations directly and differentiates them, so what it drives to zero is the
model's own optimality condition rather than a return estimated from sampled
experience.

This page explains what the method minimizes, the two residual losses
scikit-agent provides, and how to run the training loop.

## The All-in-One Expectation Operator

Training a network means minimizing a number, so the first question is what
number measures a policy's badness. This section builds that number. It takes
one step that is not the obvious one, and the reason is worth following, because
skipping it silently produces the wrong answer.

Start with what the model gives you. An optimality condition here is a formula
that takes a state, the choice made in it, and one random draw of next period's
shocks, and returns a number called the _residual_, written $f$. The condition
does not say that $f$ is zero for each individual draw. It says $f$ is zero _on
average_ across draws. So the quantity to drive to zero is $(\mathbb{E}[f])^2$,
the squared average residual, and the square is there so overshooting counts as
badly as undershooting.

Now the trap. The obvious way to estimate this is to simulate one shock draw and
square the residual you get. That does not estimate $(\mathbb{E}[f])^2$; it
estimates $\mathbb{E}[f^2]$, and the two differ by a term that is positive
whenever the residual genuinely varies across draws:

$$
\mathbb{E}[f^2] = (\mathbb{E}[f])^2 + \mathrm{Var}(f).
$$

An optimizer handed $\mathbb{E}[f^2]$ can lower it two ways: by satisfying the
condition on average, which is the intent, or by making the residual vary less
from draw to draw, which is not. Nothing stops it from buying the cheaper of the
two. The result is a policy tuned partly to suppress the model's own randomness,
and in any model with real uncertainty that policy is wrong.

The fix costs one extra shock draw. Draw next period's shocks twice,
independently, evaluate the residual under each while holding this period's
control fixed, and multiply the two results rather than squaring either one.
Call them $f_a$ and $f_b$. Because the draws are independent, the expectation of
their product splits into the product of their expectations:

$$
\mathbb{E}[f_a\, f_b] = \mathbb{E}[f_a]\,\mathbb{E}[f_b] = (\mathbb{E}[f])^2,
$$

which is exactly the target, with no variance term added. scikit-agent calls
this the "all-in-one" operator. In a deterministic model the two draws coincide,
the product reduces to $f^2$, and nothing is lost, since there is no sampling
noise to be fooled by in the first place.

One piece of mechanics is easy to misread. The training grid does carry two
copies of every shock, so a shock `psi` appears as `psi_0` and `psi_1`, and
`shock_copies=2` is what requests them. Those two copies are the period $t$ and
period $t+1$ shocks, though, not the all-in-one pair: the residual spans two
periods and needs a draw for each. The second next-period draw, the one that
makes $f_b$ independent of $f_a$, is generated inside the loss itself, so you
never supply it.

## Two Residual Losses

scikit-agent provides two losses built on this operator. They differ in which
optimality condition the residual $f$ encodes.

### The Euler Loss

The Euler loss, {py:class}`~skagent.loss.EulerEquationLoss`, encodes the
first-order condition of the Bellman equation, which ties marginal rewards in
adjacent periods together. It applies to any block, not just consumption models,
so here it is in general form, as the solver differentiates it. Let $u$ be the
period reward, $x_t$ a control, $s_{t+1}$ the next-period arrival states, $m'$
the pre-decision states, and $\beta$ the discount factor (read from the model's
discount variable). The residual is

$$
f = u'(x_t) + \beta\, u'(x_{t+1}) \sum_s
    \frac{\partial s_{t+1}}{\partial x_t}\,
    \frac{\partial m'}{\partial s_{t+1}},
$$

and the policy is optimal where $\mathbb{E}_t[f] = 0$. The sum runs over every
channel by which today's control moves tomorrow's states, and each derivative in
it is taken from the block's own dynamics, so nothing has to be derived by hand
for a new model.

Consumption-saving is the special case most readers will recognize. The control
is consumption $c_t$, the reward is utility, and the single channel to next
period runs through savings earning a gross return $R$. Spending one more unit
today leaves one less unit of assets, so the derivative product in the sum is
just $-R$, and the general residual collapses to the textbook Euler equation

$$
f = u'(c_t) - \beta\, R\, u'(c_{t+1}),
$$

marginal utility today set against discounted marginal utility tomorrow.

The Euler equation ties today's control to tomorrow's, so on a range of states
where no bound binds, a whole family of policies satisfies it. A boundary
condition picks the optimal one: a bound that binds somewhere in the training
states, entered through `constrained=True` (see {doc}`constraints` for the bias
of the loss's estimate of it), or the transversality condition. No loss in
scikit-agent imposes transversality, so training the Euler loss only on states
where nothing binds can end at a policy that satisfies the equation at the wrong
level. The loss needs only a decision rule, so it pairs with a policy-only
network, {py:class}`~skagent.ann.BlockPolicyNet`.

### The Bellman Loss

The Bellman loss, {py:class}`~skagent.loss.BellmanEquationLoss`, encodes the
Bellman equation itself. Let $V$ be the value function, $s$ the current state,
and $s'$ next period's state. The residual is

$$
f = V(s) - \left[\,u(s, c) + \beta\, V(s')\,\right],
$$

the gap between the value a state is assigned and the reward-plus-continuation
it actually delivers. This residual alone does not identify the policy: any
policy, paired with its own value function, sets it to zero. The loss adds the
first-order condition with weight `foc_weight`. Its default of 0 leaves the
condition out; set it above zero, as Maliar, Maliar, and Winant (2021,
equation 14) do. With that term the loss has the same exact zeros as the Euler
loss on any range of states where no bound binds: differentiating the Bellman
equation and applying the first-order condition gives the Euler equation. A
boundary condition again picks the optimal policy among them, and the Bellman
loss does not include a term for a binding bound. It requires an explicit value
function, so it pairs with {py:class}`~skagent.ann.BlockPolicyValueNet`, a
shared-backbone network whose policy head and value head train together under
one optimizer.

### Choosing Between Them

| Property                  | Euler loss          | Bellman loss          |
| ------------------------- | ------------------- | --------------------- |
| Optimality condition      | first-order (Euler) | Bellman equation      |
| Requires a value function | no                  | yes                   |
| Pairs with                | `BlockPolicyNet`    | `BlockPolicyValueNet` |
| Term for a binding bound  | `constrained=True`  | none                  |

Use the Euler loss when a decision rule is all you need, or when a bound can
bind. Use the Bellman loss when you also want the value function, and set
`foc_weight` above zero. Trained only on states where no bound binds, neither
loss determines the policy's level. The Euler loss with `constrained=True`
determines it once the training states include states where a bound binds, up to
the bias that {doc}`constraints` describes.

## Running the Training Loop

One call to {py:func}`~skagent.algos.maliar.maliar_training_loop` runs the full
outer loop. It builds a {py:class}`~skagent.ann.BlockPolicyNet` and alternates a
batch of stochastic-gradient updates, each on a new draw of the shocks, with a
forward-simulation step that moves the training states under the current policy.
It stops once the parameters settle or a maximum iteration count is reached.

```python
import skagent.algos.maliar as maliar
import skagent.loss as loss

euler_loss = loss.EulerEquationLoss(bp, constrained=True)

policy, states = maliar.maliar_training_loop(
    bp,
    euler_loss,
    states_0,
    shock_copies=2,  # independent draws for the all-in-one operator
    max_iterations=40,
    tolerance=1e-6,
    network_width=32,
)
```

The loop returns the trained policy network and the final panel of training
states, the latter being where resampling has carried the training distribution
by the time training stops.

### Drawing States From a Distribution

The forward simulation is one way to choose training states. In the example of
their Section 4, Maliar, Maliar, and Winant skip it: at every step they draw the
model's one state uniformly from a fixed interval, 64 values on $[0.1, 4]$, as
the snippet below does. To train that way, pass a function of no arguments that
returns a {py:class}`~skagent.grid.Grid` of states where the starting grid would
go:

```python
import torch
from skagent.grid import Grid


def draw_states():
    return Grid.from_dict({"m": 0.1 + 3.9 * torch.rand(64)})


policy, states = maliar.maliar_training_loop(
    bp,
    euler_loss,
    draw_states,
    epochs_per_iteration=1000,
    max_iterations=50,
)
```

The loop calls the function at every epoch and adds new shock draws to the
states it returns. No forward simulation runs, so `simulation_steps` has no
effect, and the returned `states` are one more draw from the function.
{py:func}`~skagent.ann.train_block_nn` accepts such a function as its `inputs`
too, called at every epoch for a full grid of states and shocks.

### Setting the Arguments

One of these arguments is fixed by the method and the rest are genuinely tuned,
which is a useful distinction when a run misbehaves.

`shock_copies` is the fixed one. It sets how many independent realizations of
each shock are in the training grid, named `psi_0`, `psi_1`, and so on. Both
losses shipped with scikit-agent are two-period residuals, comparing period $t$
against period $t+1$, so both require exactly the two copies supplied by
`shock_copies=2`. In a model with shocks, passing fewer raises a `KeyError`
naming the shock keys it could not find. This is not a knob that trades accuracy
against cost. Raising it above 2 just draws shocks unused by the loss, and the
extra next-period draw behind the all-in-one product is generated inside the
loss rather than requested here. A custom loss spanning more periods would state
its own requirement.

The remaining arguments are ordinary training knobs. Start each one small,
confirm the model is set up correctly, and scale up from there:

- `network_width` is the hidden-layer width, and it sets how much curvature the
  policy can represent. Widen it when the learned rule looks flatter than the
  true one.
- `max_iterations` and `tolerance` govern the outer loop, which stops when
  either the parameters or the loss move by less than `tolerance` between
  iterations, or when the iteration cap is reached. Which of the two ended a run
  matters: stopping at the cap means training had not converged, so raise the
  cap before trusting the result.
- `simulation_steps` sets how far the states are simulated forward between
  resampling rounds. Larger values reach more of the state space per round, at
  proportionate cost.
- `epochs_per_iteration` and `lr` are the inner gradient-descent budget and step
  size, and behave as they do in any other network training loop.

By default {py:func}`~skagent.algos.maliar.maliar_training_loop` builds a
policy-only network, which suits the Euler loss. To train with a value head,
pass a {py:class}`~skagent.ann.BlockPolicyValueNet` as `policy_net`, with a
{py:class}`~skagent.loss.BellmanEquationLoss` built on that network's value
function; the optimizer then trains both heads. The known-solution example below
drives such a network with {py:func}`~skagent.ann.train_block_nn` directly
instead, resampling the states between batches itself.

A network passed as `policy_net` is trained in place, and the loop ignores
`network_width`. Building the network yourself is also how to rescale an input
that spans orders of magnitude, for example wealth in a heterogeneous-agent
model. On the raw input a saturated output can round a control to its bound, and
the loss turns non-finite. The `input_transform` argument of
{py:class}`~skagent.ann.BlockPolicyNet` maps an information-set symbol to an
elementwise function, such as `torch.asinh`, that the hidden layers read in
place of the raw value; the control's bounds still read the raw value.

```python
import torch
from skagent.ann import BlockPolicyNet

net = BlockPolicyNet(bp, width=32, input_transform={"m": torch.asinh})
policy, states = maliar.maliar_training_loop(bp, euler_loss, states_0, policy_net=net)
```

## Constrained Controls

When a control is bounded and the constraint can bind, pass `constrained=True`
to {py:class}`~skagent.loss.EulerEquationLoss`, as above. The loss then encodes
the complementarity condition that holds at the bound through a smooth
Fischer-Burmeister residual. The {doc}`constraints` page covers the mechanics,
and how the loss-side condition composes with feasibility built into the
network's output layer.

## Populations and Their Aggregates

A batch of states is usually a set of independent samples. On a block with an
equation that reduces over an entity class, as
{py:data}`~skagent.models.aiyagari.aiyagari_block` computes capital as the mean
of the households' assets, the batch is instead one population. Each household's
saving then moves the capital stock that sets every household's prices, and the
model does not say whether a household takes that into account. That is a
solution concept, which you choose with
{py:meth}`~skagent.bellman.BellmanPeriod.under`:

```python
bp = BellmanPeriod(aiyagari_block, "DiscFac", calibration)
bp = bp.under("mean-field")
euler_loss = EulerEquationLoss(bp, constrained=True)
```

Under `"mean-field"` every household takes the aggregates, and so the prices, as
given. This is the competitive equilibrium that Maliar, Maliar and Winant solve
for in the Krusell-Smith model. The period computes the same values as before,
with capital still the mean of the households' assets, and only its derivatives
change.

Without a concept, {py:class}`~skagent.loss.EulerEquationLoss` raises on such a
block, as does {py:class}`~skagent.loss.BellmanEquationLoss` when it includes
the first-order condition. The reward losses do not raise: they maximize the
population's total reward, which is the planner's choice.

## Worked Examples

Two runnable examples in the gallery carry these pieces end to end:

- {doc}`../auto_examples/algorithms/plot_maliar_training_loop` trains the Euler
  loop on U-3, Carroll's buffer-stock consumption-saving model, which has no
  closed form, and checks the learned consumption function against buffer-stock
  invariants.
- {doc}`../auto_examples/algorithms/plot_train_against_known_solution` trains
  the Bellman loss with a value head on U-2, a permanent-income model whose
  policy is known in closed form, and reports a mean relative error near one
  percent.

For the class and function reference, see {doc}`../api/algorithms` and
{doc}`../api/loss`.
