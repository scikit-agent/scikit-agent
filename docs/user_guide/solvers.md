# Solvers Guide

Most algorithms in scikit-agent solve _one_ decision: given everything else
about a model, they find the action, or the rule, that maximizes some payoff.
Most models ask for more than that. They have several decisions, several agents,
or a whole population of agents whose choices depend on one another. Someone
then has to say which decision is solved next, which rules the other decisions
are held at while it is solved, and when the process should stop.

That is the subject of this page. The {doc}`algorithms` guide covers the
numerical methods themselves; this page covers how a problem with more than one
decision is posed to them.

One solver is deliberately different. A
{py:class}`~skagent.algos.game.BimatrixSolver` solves both players in a finite
two-player game together, because a mixed Nash equilibrium is a pair of
probability distributions rather than one player's best response.

## Jointly solving a finite game

The bimatrix solver covers one-shot games with exactly two attributed scalar
controls and finite action spaces. It evaluates every pure action profile in the
block, enumerates possible supports, and verifies each equilibrium by checking
that neither player can gain through a unilateral deviation. Supply `states=` to
solve at fixed arrival states or authored observations. A returned policy checks
those observation values when it runs instead of silently applying that
equilibrium at another information cell.

```python
from skagent.algos.game import BimatrixSolver
from skagent.ground import GroundedBlock

solver = BimatrixSolver(GroundedBlock(game, calibration))
result = solver.solve()
equilibrium = result.unique_equilibrium()
policies = solver.as_policies(equilibrium)
```

`unique_equilibrium()` succeeds only when every support was classified at the
requested numerical tolerances and exactly one candidate remains. This is a
conservative numerical conclusion, not a proof of exact mathematical uniqueness.
Games with several isolated equilibria return all candidates for the caller to
choose between. A degenerate game may instead have a continuum of equilibria;
the result can contain verified representatives, but sets `exhaustive=False` and
makes no uniqueness claim.

The matrix calculation is available separately as
{py:func}`~skagent.algos.game.solve_bimatrix`. It accepts two payoff arrays and
has no block assumptions. Future dynamic code can therefore add continuation
values to stage payoffs before calling it; the block adapter currently supplies
one-period expected rewards only.

`states` may be omitted for an unconditional game, and `measure` may be omitted
when the model has no authored shocks. Otherwise, the expectation measure is
required so that sampled and discretized payoffs are not presented as having the
same numerical meaning. A sampled solve uses one common set of draws for all
pure profiles. Its equilibrium is verified against the resulting estimated
payoff matrices, not against an unknown population expectation.

`states=` fixes one complete-information game. If a supplied value is in a
control's authored information set, its returned rule checks that exact value;
nearby floating values are not merged into the same information cell. The solver
also accepts an observation computed inside the block when its transitive model
dependencies contain no control or shock. This structural condition establishes
that the observation is fixed across pure action profiles and expectation
points; equal values in a finite sample are not enough. It refuses a potentially
varying computed observation, because one probability vector would then
incorrectly stand for several information cells. The solver does not
independently solve a table of observation cells, infer that private
observations are public, or solve a Bayesian game over privately known types. A
caller must only use `states=` or a structurally invariant computed observation
where that value is common knowledge for the game being solved.

When a computed strategy mixes over several actions, its control must declare
`randomize=True`. The returned policy turns that control's private uniform draw
into one of its legal actions. At present, a solve returns one probability
vector for each control at one supplied observation cell. A history-dependent
game needs a collection of those vectors indexed by history,
continuation-adjusted payoffs and a dynamic equilibrium algorithm; the one-shot
solver supplies none of those pieces. For iterated games, cross-period relevance
must first expose how current decisions depend on previous actions. The separate
question of how a tabulated rule matches those discrete observations also
remains part of that integration, rather than part of this one-shot solver.

The two-control boundary follows from the current bimatrix adapter. A block with
more controls would require an n-player equilibrium method or an explicit
mapping from several controls into each player's composite action. The adapter
also excludes entity axes. This is an adapter limitation, rather than a
limitation of support enumeration: it does not yet map a population model to two
scalar players or choose how population rewards should be aggregated. Generated
private randomizers may feed their own controls and payoff-irrelevant diagnostic
equations. They may not affect either player's payoff through another equation:
in that case the action and shock are correlated and the pure-profile payoff
matrix no longer represents the model.

## Two pieces: a method and a schedule

A **method** solves a single decision, given a supplied profile of rules for
everyone else. A **schedule** decides which decision is solved next, and it
repeats that step until the model is solved.

The two are separate objects, and they pair freely, because any schedule accepts
any method. That separation is the point of the design: swapping a policy
network for an exact backup should change how accurately a decision is solved,
and it should not change which decision is solved when.

Each method carries whatever _its own algorithm_ needs, so the schedules do not
have to carry it:

| Method                                                       | What it uses              | What it needs to be built with    |
| ------------------------------------------------------------ | ------------------------- | --------------------------------- |
| {py:class}`~skagent.solver.NeuralBestResponse`               | a policy network          | a training panel, epochs          |
| {py:class}`~skagent.solver.ExactBestResponse`                | an exact backup on a grid | a state grid, a continuation      |
| {py:class}`~skagent.solver.ExactStationaryBestResponse`      | value-function iteration  | a state grid, a discount variable |
| {py:class}`~skagent.algos.tabular.TabularBestResponseSolver` | a tabulated payoff table  | candidate actions, a sample count |

Every method offers the same three operations. The first,
`best_response(decision, policies)`, solves one decision against the rules
supplied for the others. The second, `rule_distance(new, old, iset)`, measures
how far two rules differ. The third, `initial_policies()`, returns the profile
to start from, before anything has been solved.

## Choosing a schedule

### You know the order: `solve_in_order`

{py:func}`~skagent.solver.solve_in_order` solves the decisions you name, in the
order you name them. Repeating a symbol schedules a further pass over that
decision, once its neighbors have moved.

```python
import skagent.block as block
import skagent.grid as grid
from skagent.ground import GroundedBlock
from skagent.solver import NeuralBestResponse, solve_in_order

calibration = {"k": 3, "beta": 0.9}

b = block.DBlock(
    name="two controls",
    dynamics={
        "c": block.Control(["a"], agent="agent"),
        "d": block.Control([], agent="agent"),  # empty information set
        "u": lambda a, c, d, k: -((a - c) ** 2) - (k - d) ** 2,
    },
    reward={"u": "agent"},
)
states = grid.Grid.from_config({"a": {"min": -2, "max": 2, "count": 11}})

method = NeuralBestResponse(GroundedBlock(b, calibration), states, epochs=200)
decision_rules = solve_in_order(method, ["c", "d", "c"])
# optimal: c = a and d = 3, so the reward u is approximately 0
```

The return value maps each control symbol to its decision rule, which is ready
to pass to `reward_function` or to a simulation.

Two points are worth knowing about this schedule. First, a decision you leave
out of the order is returned at its _starting_ rule, which means that it has not
been solved, and the returned profile does not distinguish a solved rule from an
unsolved one. Second, the sweep stops because your list of decisions ran out,
and not because anything converged, so a repeated symbol buys a fixed number of
refinement passes rather than a fixed point.

### The model knows the order: `solve_in_relevance_order`

Which decision must be solved before which is usually a property of the model
rather than a choice the user makes. A decision that strategically relies on
another cannot be solved until that other decision has been solved. The block's
relevance graph records these dependencies (see {doc}`../api/analysis`), and
{py:func}`~skagent.solver.solve_in_relevance_order` reads the order off that
graph:

```python
from skagent.algos.tabular import TabularBestResponseSolver
from skagent.solver import solve_in_relevance_order

method = TabularBestResponseSolver(GroundedBlock(b, calibration))
decision_rules = solve_in_relevance_order(method)
```

When a control declares an `action_space`, the method searches exactly those
actions. Its `actions` and `action_count` arguments provide the candidate grid
only for controls without one.

One pass per decision suffices for an acyclic component, because everything a
decision relies on is already settled by the time its turn comes. If a component
contains a cycle, the schedule repeatedly computes every decision's best
response against the same previous profile and installs those responses
simultaneously. It returns a pure-strategy fixed point when the policies settle
within tolerance and raises on non-convergence. Mixed-strategy equilibria and
recurring cyclic games are not supported by this schedule.

A decision taken by every instance of an entity class may rely on the _other
instances of its own class_, which the graph reports as a self-loop:
`graph.plate("q")` names the class and how many instances it has, and
`graph.crosses_instances("q", "q")` is what the loop means. There is one
decision to solve and it is its own predecessor, so no order settles it and this
schedule refuses it, naming the projection and the fixed-point schedule below
instead.

### The decisions depend on each other: `solve_symmetric_equilibrium`

When every agent in a population responds to what the other agents do, no such
order exists. What is wanted instead is a _fixed point_, which is a rule that is
its own best response. {py:func}`~skagent.solver.solve_symmetric_equilibrium`
iterates toward one: it solves the decision, substitutes the answer back in as
everyone else's rule, and repeats until the rule stops moving.

This schedule first needs a **projection**, which the next section describes.

```python
import numpy as np
import skagent.models.cournot as cournot
from skagent.solver import ExactBestResponse, project_nash, solve_symmetric_equilibrium

market = GroundedBlock(cournot.cournot_block, cournot.collusion_calibration(size=3))
projected = project_nash(market)

method = ExactBestResponse(
    projected,
    {"c_actor": np.array([4.0])},
    scope={**projected.calibration, "c_other": 4.0},
)
rule, info = solve_symmetric_equilibrium(method, damping=0.5)

info["converged"]  # True; False would mean it did not settle, not a fallback answer
rule(np.array([4.0]))  # 4.5, the Cournot-Nash quantity for three firms
```

Damping is not optional here, and it is not a speed control. Each round moves
the rule only a fraction `L` of the way toward the best response:

```
next = (1 - L) * current + L * best_response(current)
```

Undamped iteration converges only when the best response is a contraction. In
Cournot competition the best response is not a contraction once there are enough
firms. With three firms the iterates oscillate between two quantities forever,
and with four firms they run out to the bounds declared on the control and then
bounce between them. Neither failure raises an error. A damped iteration reaches
the equilibrium instead, and damping cannot change the answer, because a rule
that equals its own damped update is also a rule that equals its own best
response. Damping therefore changes only how the iteration gets there.

Because the schedule tests whether the _rule_ has stopped moving rather than
counting iterations, a run that fails to settle reports `converged: False`
instead of handing back its last iterate.

## Projecting a population

A model with an entity class describes many agents at once, such as several
firms or many households. A method solves one decision, so something has to turn
the question "what should all the firms do?" into the question "what should
_this_ firm do, given what the others do?"

{py:func}`~skagent.solver.project_nash` performs that translation. It splits the
entity class into the instance being solved and the rest of the class, and it
returns an ordinary block with two controls, `<control>_actor` and
`<control>_other`.

The one thing worth understanding about the projection is that your aggregating
equations are **copied unchanged**. If your model says `Q = q.mean()`, the
projection does not rewrite that equation into a formula about one firm and
`N - 1` other firms. It reassembles the population and lets your own equation
run on it. A mean, a sum, a maximum, or any other reduction you wrote therefore
projects without the library needing to know which one you used, and the solved
firm's own share of the aggregate is present by construction rather than being
something the projection computes.

The projection has two current limits. The other instances are held at a single
shared rule, so the equilibrium it finds is a _symmetric_ one, and a game whose
only equilibria are asymmetric cannot be expressed in this shape. A masked
reduction, such as a mean taken over only the instances that meet some
condition, does not currently work with the neural method, although it does work
with the others.

The firm's own share is what makes this the Nash projection. In a model of many
small agents, such as households whose savings make up an economy's capital, the
share is negligible, and the agent takes the aggregate as given.
{py:func}`~skagent.solver.project_mean_field` builds that problem instead. It
removes each equation that reduces over the class and keeps the equations
downstream of it, so the aggregate becomes a value you supply, for instance with
{py:meth}`~skagent.ground.GroundedBlock.with_calibration`, and the result is a
single agent's problem that any one-agent solver accepts.

{py:func}`~skagent.solver.solve_mean_field` finds the value of the aggregate at
which the economy reproduces it. For each candidate value it solves the
projected problem to its stationary rule, simulates the full model under that
rule, and compares the aggregate the simulation settles at with the candidate.
The method must be a {py:class}`~skagent.solver.StationaryBestResponse`, such as
{py:class}`~skagent.solver.ExactStationaryBestResponse`, because a one-period
best response is not the stationary equilibrium's rule.

```python
import numpy as np
from skagent.ground import GroundedBlock
from skagent.models.aiyagari import aiyagari_block, aiyagari_calibration
from skagent.solver import (
    ExactStationaryBestResponse,
    project_mean_field,
    solve_mean_field,
)

population = GroundedBlock(
    aiyagari_block, {**aiyagari_calibration(sigma=0.3), "DiscFac": 0.96}
)
method = ExactStationaryBestResponse(
    project_mean_field(population),
    {"a": 60 * np.linspace(0, 1, 30) ** 2},
    "DiscFac",
    disc_params={"theta": {"N": 5}},
    confine_to_grid=True,
)
rule, info = solve_mean_field(method, population, bracket=(5.45, 6.0))

info["aggregate"]  # about 5.55, above the 5.45 the economy reaches without risk
```

---

_For runnable versions, see the
{doc}`Algorithms examples gallery </auto_examples/algorithms/index>`._
