# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `BellmanPeriod.under("mean-field")` returns the period in which each instance
  of an entity class takes the class's aggregates as given. The Euler, Bellman
  and reward losses then compute the price-taking equilibrium of a population
  block, such as Aiyagari's or Krusell-Smith's, where the residual losses
  otherwise raise.
- `skagent.models.krusell_smith`, the first-moment variant of the Krusell-Smith
  economy in Maliar, Maliar and Winant's formulation, as productivity, income,
  market and household blocks, with calibrations from their paper and their
  notebook and the closed-form capital map under a fixed savings rate.
- Controls may declare `randomize=True`. They receive a private, seeded uniform
  shock that decision rules can use when choosing actions.
- `maliar_training_loop` takes `policy_net`, a network to train in place of the
  one it builds, so a rule solved earlier can be the starting point.
- `BlockPolicyNet` and `BlockValueNet` take `input_transform`, a map from
  information-set symbols to elementwise functions such as `torch.asinh` that
  the hidden layers read; bounds still read the raw values. With such a network
  passed as `policy_net`, `maliar_training_loop` trains the Aiyagari model
  without a non-finite loss (#372).
- `aiyagari_calibration` takes a discount factor, `beta`, returned as `DiscFac`,
  so the household problem can be solved as well as simulated.
- A gallery page for the Aiyagari economy under a fixed savings rule, checking
  the simulated capital stock against its closed-form law of motion.
- `vfi.solve_step` and `vfi.solve_bellman` take `search="bounded"`: one bounded
  scalar search per gridpoint in place of the multi-start optimizer, several
  times faster. It applies to a single control with both bounds declared, and
  raises otherwise.

- `vfi.solve_bellman` takes `policy_evaluations=k`: after each backup, the
  Bellman operator is applied k times at the backup's policy (modified policy
  iteration), so the loop needs far fewer backups. For infinite horizons.

- `skagent.solver.solve_mean_field` finds a stationary mean-field equilibrium by
  root-finding the aggregate against a simulation of the full model.
  `ExactStationaryBestResponse` solves the projected problem by value-function
  iteration, under the new contract class `StationaryBestResponse`.

- A gallery page under Algorithms that solves the Aiyagari economy's mean-field
  equilibrium with `solve_mean_field` and shows income risk raising capital.
- `train_block_nn` takes a function as `inputs` and calls it at every epoch for
  a new training grid. `maliar_training_loop` takes a function as `states_0_n`,
  a state sampler called at every epoch in place of forward simulation, as in
  Maliar, Maliar and Winant (2021, Section 4).

- Training settings of Maliar, Maliar and Winant (2021), each opt-in: `Net`
  accepts `activation="leaky_relu"` and `init_scheme="glorot_he_uniform"`
  (Glorot-uniform weights, He-uniform biases), and `maliar_training_loop` takes
  `grad_clip`, which `None` turns off. Defaults are unchanged.

### Changed

- `maliar_training_loop` draws new shocks at every epoch, where it drew them
  once per iteration, following Step 2 of Maliar, Maliar and Winant's Algorithm
  1. Trained networks differ from earlier releases at the same seed.
- `Grid.from_dict` moves its values to the training device by default, as
  `Grid.from_config` does. Before, a grid built from a dict failed inside the
  model's own equations on a GPU. Pass `torched=False` for the old behaviour.
- `ModelAnalyzer`'s `calibration` is optional.
- `vfi.solve_bellman` warns when the period names no discount variable, since it
  then solves undiscounted.

- `vfi.value_array_to_function` interpolates a one-axis continuation with numpy
  rather than `RegularGridInterpolator`: the same values, at a fraction of the
  cost per call.

- `maliar_training_loop` no longer takes `parameters`; drop the fourth
  positional argument from calls. It simulates the next training states with
  `bellman_period.calibration`, as its losses do. Before, the simulation used
  `parameters`, so a call whose `parameters` differed from the period's
  calibration trained and simulated under different values.

### Added

- `GroundedBlock.with_calibration(values)` returns a copy with _values_ merged
  over the calibration; a `BellmanPeriod`'s copy recomputes its arrival states.

- `skagent.solver.project_mean_field` gives one instance's problem under
  price-taking: each equation reducing over the entity class is removed, so the
  aggregate becomes a value the caller supplies.

- Controls may declare an unordered finite `action_space`. Decision rules are
  validated against it during execution, and `TabularBestResponseSolver` uses
  its values as that control's candidate actions.

### Deprecated

- `skagent.solver.project` is renamed `skagent.solver.project_nash`, beside
  `project_mean_field`. The old name still works and warns, and will be removed.

- The `artificial_borrowing_constraint` argument of `vfi.solve_step` and
  `vfi.solve_bellman` is renamed `confine_to_grid`, since it keeps every arrival
  state on the grid, not only assets. The old name still works and warns.

### Fixed

- On a block with an equation that reduces over an entity class, `BellmanPeriod`
  reads its batch as one population of that class and refuses values that are
  not: a symbol of the class must have one entry per instance, with the class's
  size in the calibration. Before, any batch was silently taken as the
  population, including several economies stacked together. A shock outside the
  class, such as aggregate productivity, is now drawn once for the batch rather
  than once per instance, and an arrival state outside it that varies along the
  batch is refused.
- `BellmanPeriod`'s gradients, and so `estimate_euler_residual`,
  `estimate_bellman_foc_residual` and the losses built on them, refuse a
  derivative that runs through an equation reducing over an entity class, such
  as `K = a.mean()`. Taken per sample, it returned the sum of every instance's
  effect on the aggregate, which is no solution concept. The Euler residual now
  differentiates only through the arrival states its control reaches.
- `skagent.models.aiyagari` and `skagent.models.krusell_smith` evaluate on torch
  tensors that require grad. Their `np.exp` and `np.log` raised there, so
  Krusell-Smith's Euler residual could not be computed, nor Aiyagari's under log
  utility.
- A `Net` built with `init_seed` leaves the global RNG as it found it. Before,
  `torch.nn.Linear`'s own draws at construction advanced it.
- `estimate_euler_residual`, and so `EulerEquationLoss`, differentiates each
  control's residual against its deciding agent's payoff. Before, every control
  used the sum of all rewards, or the given `agent`'s, even another agent's
  control. With `agent` given, only that agent's controls get a residual. An
  unattributed control now raises when the block's rewards have more than one
  owner. An `agent` that decides no control raises here and when
  `EulerEquationLoss` or `BellmanEquationLoss` is built.

- `EulerEquationLoss` and `BellmanEquationLoss` redraw, in the second factor of
  their all-in-one product, each period-t shock that the loss's controls do not
  observe, and the Euler loss recomputes there any other agent's control that
  observes it. Before, a shock arriving after the decision was shared by both
  factors, and the loss estimated the mean squared residual, which adds its
  variance. Building either loss raises on a shock that one of its controls
  observes only in part, or that one of its controls observes and another does
  not.

- Relevance analysis no longer skips a block that declares classes `E` and
  `E_other` of its own: it refuses it as a block of several classes, where it
  had reported no reliance between instances. A projection is recognized by the
  equation it writes, which is marked `synthesized` and reported so in
  `ModelAnalyzer.node_meta`.
- `project_nash` names the author's symbol when it collides with a suffixed
  name, instead of two synthesized blocks.
- Diagrams rank nodes across plates (`newrank`), so an edge into a plate no
  longer points backwards.
- A VFI decision rule answers inputs past the range its grid covers instead of
  returning NaN: it extends linearly from the outermost segment, held within the
  control's declared bounds, and its `off_grid` attribute counts such queries. A
  simulation that visits states outside the solved grid previously stopped on
  NaN.
- `Lognormal.discretize`, and so `MeanOneLogNormal.discretize`, uses
  Gauss-Hermite quadrature on the log. It gave equal weights to evenly spaced
  nodes, which overstated the mean and standard deviation.
- `Lognormal` raises `ValueError` on a mean at or below zero, a negative
  standard deviation, or either one infinite or NaN. Before, `Lognormal(-6, 0)`
  drew a point mass at -6, and a negative mean with a positive standard
  deviation drew from the distribution of its absolute value.
- `maliar_training_loop` raises `RuntimeError` when the loss becomes non-finite,
  naming the iteration. It used to carry on: on the next iteration the trainer
  stopped at epoch 0 without changing the weights, and the loop reported the
  zero parameter change as convergence (#371).
- Documentation of the Maliar method now matches the code. The user guide called
  the constrained Euler loss unbiased; it states the bias (#372). It and the
  gallery example said the Bellman loss identifies the policy's level where the
  Euler loss cannot; both have the same exact zeros where no bound binds, and at
  `foc_weight=0` the Bellman loss does not identify the policy at all.
  Docstrings now say that `EulerEquationLoss`'s `weight` is one scalar, that
  `fischer_burmeister`'s arguments need not share units, and that
  `maliar_training_loop` accepts a `BlockPolicyValueNet`.

## [0.2.0] - 2026-09-30

### Breaking changes

Code written against 0.1.0 needs these changes. Each is described in full under
Changed or Removed below.

- `skagent.algos.best_response` is now `skagent.algos.tabular`, and
  `TabularBestResponseSolver.solve()` is now
  `skagent.solver.solve_in_relevance_order(solver)`.
- `TabularBestResponseSolver` takes a `GroundedBlock` in place of a block and a
  calibration, and `shock_samples` in place of `samples`. Its `payoff` method is
  removed in favor of `Block.payoff`.
- `skagent.solver.solve_multiple_controls` is removed in favor of
  `solve_in_order(method, order)`.
- `vfi.bellman_step` is now `vfi.solve_step`, `vfi.solve` is removed, and
  `vfi.Grid` is now `vfi.AxisSpec`.
- `BellmanPeriod` no longer takes `decision_rules`; pass them per call.
  `BellmanPeriod.get_reward_sym` is removed in favor of `get_reward_syms`.
- The losses in `skagent.loss` no longer take `parameters`, take their other
  arguments by keyword, and `CustomLoss` takes a `BellmanPeriod` rather than a
  block.
- `maliar.generate_givens_from_states` takes a `BellmanPeriod` rather than a
  block.
- `Simulator` takes `sample_count` in place of `agent_count`.
- A control in a YAML model declares its information set as `iset` rather than
  `info`.
- `Grid.shape()`, `skagent.grid.torched()` and
  `skagent.models.benchmarks.euler_equation_test` are removed.

### Added

- `docs/community/documentation.md`, the documentation standard: scikit-agent
  adopts scikit-learn's documentation guidelines. The page carries the docstring
  format, the page and example conventions, a terminology table with one
  definition per object, and the places this project's toolchain differs.
  `:arxiv:` and `:doi:` roles are configured so references can be cited by
  identifier.

- `AGENTS.md`, for AI coding assistants: the commands, the gotchas and a pointer
  to the project's AI policy. It carries no rules of its own, so there is
  nothing in it to drift from the contributor documents.

- `skagent.algos.vfi.numpy_decision_rule`, the mirror of `tensor_decision_rule`:
  it wraps a decision rule built in torch so the numpy-space machinery can call
  it. A torch rule stacks its arguments into a tensor, so it rejects numpy and
  scalars outright, and a trained policy could not be scored by
  `block.transition`, the tabular solver or the sampled expectations at all.
  Conversion severs the autograd graph in this direction too, so the result is a
  fixed policy rather than a trainable one, and it converts at `torch.float32`
  by default, which costs precision where the numpy computation is exact in
  double.

- A user guide page on the model diagram, `docs/user_guide/visualization.md`. It
  is a legend: what each shape, color and box means, what is deliberately not
  drawn, and where the drawing style is configured. Three diagrams of shipped
  models illustrate it — every shape at once, an entity class with an
  aggregation leaving it, and a two-agent game. The notation's two borrowed
  conventions are named: multi-agent influence diagrams (Koller and Milch) for
  the node shapes, and plate notation for entity classes.

- `Block.payoff(vals, agent)`, an agent's payoff at a set of values: the sum of
  the reward symbols they own. It was written out three times -- in the sampled
  expectation's integrand, in the tabular solver and in the state-rule value
  function -- and only two of the three refused an agent the block does not pay,
  so the third returned an empty sum as though it were zero.

- `skagent.models.fisher` is registered in `BENCHMARK_MODELS` as `D-5`, so the
  Fisher two-period problem is reachable through the registry accessors like any
  other benchmark. Its closed form is the period-0 rule of a two-period problem
  and the horizon is not in the block, which the registry has no key for: a
  solver iterated to a fixed point on `D-5` answers the infinite-horizon
  question instead. `skagent.models.fisher.T` is the number of backups that
  reproduce the closed form, and the entry says so beside itself.

- `skagent.models.privacy`: the two differential-privacy causal games of
  Benthall and Cummings (2026). Data subjects decide whether to share, an
  analyst estimates a population mean from the reports that arrive, and a
  designer chooses the noise scale both respond to. The local and central trust
  models differ only in whether each subject privatizes its own report or the
  analyst privatizes the estimate, and so in whether the noise is averaged down.
  Both equilibrium rules have closed forms, which is what makes the model an
  oracle: an exact backup on the projected block returns the paper's threshold
  rule exactly, since the subject's utility is linear in its decision. The
  analyst's rule is supplied instead, because its information set is the whole
  class. Its two reductions -- an average over those who shared, and a prior
  when nobody did -- are weighted sums rather than a selection and a branch, so
  a null report is a zero weight and the estimate differentiates and batches.

- A gallery page for it: the model as a causal game in both trust models, the
  subjects' rule solved rather than assumed, the paper's error curves, and the
  designer's sweep with the privacy guarantee it implies.

- `GroundedBlock.expected_payoff(policies, measure)`, what a policy profile is
  worth. The library could find an optimal policy four ways and could not say
  what a given one achieved. The measure is required and is a `Measure`, which
  carries its own configuration: `Sampled(n, rng=...)` reduces draws of the
  block's shocks, `Discretized(disc_params)` reduces the nodes of a
  discretization. The two carry different error, so the axis reduced and its
  size travel back with the number as an `ExpectedPayoff`.

- `skagent.parser.validate_block` refuses a block document whose keys are not a
  block's keys. A section indented one level too deep is valid YAML -- it
  becomes a variable of the section above it -- so the block loses that whole
  section and gains a symbol nothing declared, and nothing downstream can tell
  that apart from a block that never had one. A document holding `blocks` has
  its sub-blocks validated too.

- `skagent.models.aiyagari`, many households saving out of labor income whose
  average assets are the economy's capital, which sets the interest rate and
  wage they all face. The market block is declared before the households, so
  capital is read off the assets they arrived with and simulating T periods runs
  T rounds of the aggregate's law of motion. Under a fixed savings rate that law
  has a closed form, `capital_map`, whose fixed point is `stationary_capital`.
  The map is increasing and concave through the origin, so the aggregate
  converges to that point monotonically from any starting capital. The model
  therefore checks the arithmetic of a dynamic path through an entity class and
  not only its shape: once the realized average labor endowment is added back,
  every simulated period matches the closed form to rounding error. At a
  thousand households over two hundred periods the aggregate ends within 3% of
  its analytic stationary point; the remaining gap is sampling noise in the
  cross-sectional mean, about 1.2% across seeds. Capital depreciates, so the
  interest rate is a marginal product net of depreciation as in the paper, and
  the capital-output ratio is `s / (1 - s(1 - delta))` rather than the
  `s / (1 - s)` of an economy whose capital lasts forever. `savings_rate_for`
  inverts the relationship, since cash on hand includes a household's whole
  asset position and a savings rate here is not the textbook fraction of income.

- `skagent.models.lemons`, Akerlof's market for adverse selection, at the
  paper's own numbers: quality uniform on `[0, 2]` and buyers who value a car at
  three halves of what its owner does, so `lemons_calibration()` with no
  arguments is the model of the paper's section II and its answer is the
  paper's. The module is eight leaf blocks -- two quality distributions, two
  seller decisions, a seller payoff, the market, and a buyer's bid and surplus
  -- and each version of the market is a different composition of them, so no
  equation is written twice. Where the payoff block sits says which price a
  seller is paid at, and where the market block sits says whether the price is
  known when the seller decides, so declaration order is the whole of the
  timing. In `lemons_block` the sellers anticipate the price their own supply
  induces, and the equilibrium is a fixed point in rules that a solver has to
  find; in `naive_lemons_block` they respond to a price already posted, so
  simulating T periods runs T rounds of the clearing map; in `monopsony_block` a
  buyer commits to the price before supply, and the model is a single backward
  induction. All three have an acyclic relevance graph, and only one of them can
  be solved a decision at a time.
- `examples/models/plot_lemons_adverse_selection.py`, a gallery page for the
  lemons market. It plots each market's clearing map against the 45-degree line
  to show which prices reproduce themselves, simulates the walk down to each of
  them, and asks the relevance graph which of the four markets can be solved one
  decision at a time. The graph gives the same answer for three of them, and for
  one of those it is wrong; projecting the seller class separates all four.
- `peaches_block` and `naive_peaches_block`, the same market with Akerlof's
  automobiles in place of a spread of quality: a car is a peach or a lemon and
  nothing between. A uniform range makes the clearing map exactly linear, so the
  only prices it can reproduce are no trade, a corner, or every price at once.
  Two types give a market in lemons alone at a price that does not depend on
  what a peach is worth, and, where peaches are common enough, a second price at
  which everything trades. Which one a market reaches depends on where it
  starts. `peach_share_for_trade` is the share of peaches below which no price a
  buyer will pay is enough to bring one out.
- The clearing price is a weighted mean rather than a mean over the items that
  sold, so it carries no boolean index, no branch on the data and no dynamic
  shape. It differentiates and batches under `torch` where a masked mean
  refuses, and where the sell decision is 0 or 1 the two agree exactly.
- `skagent.solver.project` splits a population model's entity class into the
  instance being solved and the others, and `solve_symmetric_equilibrium` solves
  that instance's decision against the others' current rule, swaps the solved
  rule in as the others' rule, and repeats until the rule stops moving. The
  projection copies each per-instance equation once per side and synthesizes
  exactly one equation, which concatenates the two sides back into the original
  symbol; the aggregating equation is then copied verbatim and reads that
  symbol. The transform therefore reassembles the entity axis without inspecting
  the reduction, so a mean, a sum, a maximum and a masked mean all project
  alike. Only symmetric equilibria are supported, since the other instances
  share a single rule.
- `skagent.solver.NeuralBestResponse` and `ExactBestResponse` are two method
  objects that a schedule accepts interchangeably. Each one carries its own
  construction configuration beside its algorithm -- a training panel and an
  epoch count for the first, a state grid and a continuation for the second --
  so the schedule keeps only the damping, the residual and the swap. Both reach
  the Cournot-Nash quantity at two, three and four firms.
- `docs/user_guide/solvers.md` explains how a method pairs with a schedule, how
  to choose among the three schedules, and what projecting a population does.
- `examples/models/plot_cournot_equilibrium.py` diagrams the Cournot model and
  its projection, iterates best responses to the Nash quantity at two, three and
  four firms, and watches the undamped iteration cycle and then diverge.
- `Block.transition` and `Block.calc_reward`, moved up from `DBlock`, so a
  composed block executes its own dynamics and computes its own rewards. Both
  read the merged dynamics, so an `RBlock` behaves as a leaf block does; every
  multi-agent and entity model is an `RBlock`, and no solver could run one.
  `RBlock.dynamics` is a merged property alongside the existing `RBlock.reward`,
  since consumers reach for that attribute directly.
- `Block.get_control`, the `Control` declared at a symbol, raising when the
  symbol is not a control. The tabular solver and `GymEnv` each carried their
  own copy of that check; both now resolve through it.
- `Block.deciding_agent`, the agent whose payoff a control maximizes: read off
  the control's attribution and checked against the block's reward owners, so a
  solver is never left to guess. `TabularBestResponseSolver` and
  `solve_multiple_controls` both resolve through it.
- `skagent.block.Entity`, and an `entity` field on `DBlock` and `RBlock`. A
  variable defined in a block carrying an entity is an attribute of that entity
  class; one defined in a block carrying none is axis-free. An entity has a name
  and no size: how many instances exist is read from the calibration, under a
  key equal to the entity's name.
- `Block.signatures`, `Block.entities`, `Block.crossings` and
  `Block.agent_populations`, all derived from one walk of the block tree.
  `crossings` reports the equations that read out of an entity class, with the
  axes to reduce and the axes to broadcast.
- `skagent.models.cournot`: quantity competition among firms, the smallest model
  with an entity class, an agent role and an aggregation. Ships two calibrations
  -- many firms with heterogeneous costs, whose expected profit carries the
  variance of costs, and three identical firms with the Nash, joint-monopoly and
  single-defector profiles. The profiles are supplied, not found.
- `Simulator` allocates and records per-instance variables on their entity axes.
  A variable's history is `(T_sim, sample_count)` when axis-free and
  `(T_sim, sample_count, size)` when it is an attribute of a class with `size`
  instances; a block declaring no entity keeps the `(T_sim, sample_count)`
  histories it already had. Shapes are validated each period, and a non-finite
  value entering a reduction raises rather than becoming every instance's.
- Continuous one-shot and iterated Prisoner's Dilemma blocks, including
  per-player utilities, memory-one repeated-game state, strategic-relevance
  coverage, solver-boundary tests, and multi-period simulation tests.
- `solve_in_relevance_order` can iterate simultaneous best responses for cyclic
  relevance components, returning pure-strategy fixed points and raising on
  non-convergence within a configurable iteration limit and tolerance.
- `Distribution.icdf` and `Distribution.log_prob`, the quantile function and log
  density each backend already provides.
- `skagent.relevance` gains the four single-decision incentive criteria of
  Everitt et al. (AAAI-21): `admits_voi`, `admits_ri`, `admits_voc` and
  `admits_ici`, with the `is_requisite` test and `minimal_reduction` they rest
  on. Out-of-domain and multi-decision queries raise rather than answer.
- `SCIM.with_edge` and `SCIM.without_edges`, the transforms those criteria are
  posed over, and `SCIM.utilities`, the utilities an agent owns whether or not
  its decision reaches them.
- `skagent.models.safety`, a package for influence diagrams from the AI-safety
  literature, opening with `incentives.py`: the grade-prediction and
  content-recommendation diagrams of Everitt et al. (Figs. 3a, 3b, 4a, 4b), each
  paired with the redesign that drops an incentive, plus `print_incentive_table`
  and `draw_shocks` for reading them.
- `skagent.ground.GroundedBlock`: a block together with the calibration and
  generator it is read against, owning the resolution of the block's shock
  declarations -- seeded whether a shock is declared as a `(class, arguments)`
  pair or as a distribution instance. `BellmanPeriod` is one, plus a discount
  factor, arrival states and decision rules.
- `GroundedBlock.with_rng`, which returns a copy of the pair drawing from a new
  generator. `Simulator` uses it to restart its sample path; the original keeps
  its own, since the two share no distribution.
- `BellmanPeriod.select_arrival_states`, which names the projection from an ex
  post result to the next-period arrival states.
- `skagent.utils.plot_block_diagram`, which draws a block's model diagram onto a
  matplotlib figure rather than into a notebook.
- `skagent.models.fisher` is usable: its calibration was malformed (`CRRA` a
  tuple, `y` a list), so evaluating its reward raised `TypeError`. The control
  gained bounds, and the module gained `analytical_policy` for the two-period
  closed form.
- Two gallery examples reading incentives off those diagrams:
  `examples/models/plot_incentives_1_grade_prediction.py`, where value of
  information and the response incentive separate, and
  `plot_incentives_2_content_recommendation.py`, where the two control criteria
  do. Each shows only the pair of criteria it develops, then checks those
  readings numerically against the mechanisms.

### Changed

- `ann.train_block_nn` raises `TypeError` for a non-integer `epochs`, as
  `maliar_training_loop` does for its counts, since both now check with
  `skagent.utils.require_positive_integer`. A count below one still raises
  `ValueError`.

- `BlockPolicyValueNet` draws its value head inside the network's weight
  initialisation, which changes the random stream an unseeded network is drawn
  from. The U-2 gallery example now reaches 1.11% mean relative error where it
  reached 0.98%, both about one percent.

- The documentation build redraws the user guide's model diagrams from the
  shipped models on every build, and clears the gallery's cache when the code
  that draws a diagram has changed. sphinx-gallery re-executes an example when
  its source changes, so a library-only change used to leave every cached figure
  alone: the build stayed clean and the pictures went old. The user guide's
  figures are no longer kept in the source tree.

- `skagent.models.fisher.analytical_policy` takes the arrival state `a` and
  derives cash-on-hand itself, where it previously took `m`. Every closed form
  in `skagent.models.benchmarks` is a function of the arrival states, deriving
  any information set it needs from them, and this one was a function of the
  information set instead -- so a caller solving the block on `a` had to convert
  before asking the oracle what the answer was.

- `skagent.solver.project` keeps the rest of the class a population. The others
  are now an entity class of their own, named for the original and sized one
  short of it, and a rejoined symbol carries the author's own class at the
  author's own size. Before, every symbol of the projected block was axis-free:
  the rivals were one value broadcast to `N - 1`, so rivals drawing private
  types could not differ from one another, and the block reported no aggregation
  at all. On Akerlof's market that mattered rather than being untidy -- the
  clearing price is a ratio of sums over the sellers who sold, so under the
  equilibrium threshold rule one representative rival either sells or does not,
  and the projected market was either everybody or nobody. Simulated at four
  hundred sellers it now clears where the population's own fixed point is. The
  transform still never inspects the reduction, and the join still broadcasts a
  rule that is constant, which is exact.

- The equation `project` synthesizes to rejoin an entity axis puts that axis
  LAST, on both backends, which is the convention the aggregating equation was
  already read under. It disagreed with itself before: handed a batch, the numpy
  path concatenated the samples and the rivals into one flat axis, and handed a
  genuine spread of rivals, the torch path read them as samples and returned one
  market per rival instead of one market. Both are wrong answers that stay
  plausible downstream, since a population of the wrong size still averages to a
  number. A rival value that is constant, or one per sample, is broadcast across
  the class, which is exact where a rule is constant across it; a value that
  already carries the entity axis is used as it is. The one shape that reads
  both ways -- as many samples as rivals -- raises and asks for an explicit
  entity axis.

- `vfi.solve_step` refuses a block on the hazard rather than on the declaration.
  It raised for any entity class at all; it now raises when a decision it
  optimizes or an axis it grids is itself one value per member of a class, which
  is the confusion its leading axis can actually cause. A block that carries a
  population whose axis an equation reassembles -- what `project` returns -- is
  no longer refused.

- A model diagram draws an entity class as a plate: a box around the symbols the
  class declares per instance, labelled with the class. The box names the class
  and not how many instances it has, since no other value from the calibration
  reaches the figure and a number on one box reads as though the whole diagram
  were drawn for that calibration. `ModelAnalyzer` still reports the size, and
  `RelevanceGraph.plate` still returns it. `ModelAnalyzer` reads the class from
  the block tree's declarations rather than inferring one per agent role, so a
  model with several agents and one of each is no longer boxed as though it had
  a population of them, and the equation that reads out of a class is visibly
  the one crossing the box.
- A model diagram no longer draws a calibration parameter that no equation
  reads. A calibration written for a family of blocks carries the other blocks'
  parameters, which arrived on the diagram as nodes joined to nothing: seven of
  the nineteen in the consumption-saving figure. Only parameters are dropped, so
  an unread shock, state, control or reward stays visible.
- The shapes: a shock is a double-bordered ellipse rather than a triangle, a
  calibration parameter is unbordered, and the hexagon now means the discount
  factor. `Block.visualize`, `Block.display` and `utils.plot_block_diagram` take
  `discount`, since a block does not know which of its parameters a period
  discounts by, and that variable is drawn even though no equation reads it.
- `Block.visualize` takes a `title`, and `utils.plot_block_diagram` passes an
  empty one, so a figure carries its caption once instead of also carrying the
  block's name.
- A symbol the model assigns is no longer read as a parameter just because the
  calibration holds a value for it. In the consumption-portfolio model `b` reads
  the `R` that the portfolio block assigns later in the period, which is last
  period's `R`, and the calibration's entry is that symbol's first-period
  arrival value. The dependency is now classified as lagged, which is what the
  simulator has always done with it, and the diagram reads left to right instead
  of drawing the period's first equation at its right-hand end.
- `skagent.algos.best_response` is now `skagent.algos.tabular`, and its sweep
  over the relevance graph has moved out to
  `skagent.solver.solve_in_relevance_order`. The module is now named for its
  algorithm, as the rest of `algos` is, and it holds only the tabulated payoff
  table. Deciding when each decision is solved is a schedule's job, and the same
  schedule now serves any method. What was `solver.solve()` is now
  `solve_in_relevance_order(solver)`.

- Every loss in `skagent.loss` now takes the same shape:
  `Loss(bellman_period, *, agent=None, ...)`, with loss-specific arguments
  keyword-only. `parameters` is gone from all six: the period already carries
  the calibration a loss is evaluated at, and passing it separately let the two
  disagree. `CustomLoss` takes a period rather than a block, like its siblings.
  Previously the six disagreed on argument order and on whether `parameters` was
  required, optional or absent. What `__call__` takes still differs, and
  deliberately: `CustomLoss` and `StaticRewardLoss` require a mapping from
  control symbol to decision rule, because they merge it over `other_dr`, while
  the other four also accept a whole-period decision function.
- `EstimatedDiscountedLifetimeRewardLoss` takes the agent whose discounted
  payoff it maximizes, as the other losses do. It previously summed the reward
  symbols of every agent, so a two-player game trained through it optimized a
  planner's objective and no player's. `big_t` is now keyword-only.
- `maliar.generate_givens_from_states` takes a `BellmanPeriod` where it took a
  block.

- `TabularBestResponseSolver` and `vfi.solve_step` refuse a block that declares
  an entity class, naming the classes and which leading axis a reduction over
  the entity axis would be taken over instead -- the shock sample for the
  former, the state grid for the latter. Neither has an equilibrium concept, so
  on a model whose price or aggregate is a reduction over instances they would
  return a plausible number for a different model: solving Cournot at three
  firms this way gives each firm the joint-monopoly quantity rather than the
  Nash one. The refusal is deliberately broad -- any declared entity class, not
  only a detected reduction -- and will narrow once the detection mechanism is
  settled. Solving these models is the point, so the refusal is temporary; the
  condition for lifting it is recorded where the check is made.

- `vfi.bellman_step` is now `vfi.solve_step`. It applies to static and dynamic
  periods alike, so it is no longer named for Bellman; `solve_bellman`, which
  iterates it to a fixed point, keeps its name.
- `BellmanPeriod` takes `discount_variable=None` for a static period, where
  nothing is discounted; `resolve_discount_factor` then returns `1.0`. Passing a
  name that the post-transition output lacks still raises.
- `BellmanPeriod` no longer takes `decision_rules`. Rules for the controls not
  being optimized are passed per call, which `post_function` and the loss and
  environment modules already did; `solve_step` takes them too.
- `TabularBestResponseSolver` takes a `GroundedBlock` instead of a block and a
  calibration. It was already building one internally to draw its shocks.
- A shock argument referring to a symbol the scope does not assign now raises a
  `KeyError` naming the shock and the argument, not just the symbol.
- A control in a document declares its information set as `iset`, the name the
  Python constructor uses, rather than `info`.
- `Simulator.agent_count` is now `sample_count`, and
  `TabularBestResponseSolver`'s `samples` is now `shock_samples`. Neither axis
  was a population: `sample_count` counts independent trajectories, and
  `shock_samples` counts realizations of the block's shocks. The old names are
  no longer accepted.
- `solve_bellman` refuses a period with no arrival states, which is not a
  dynamic problem and has no fixed point to seek; the error names the static
  solvers. Its non-convergence warning no longer asserts a failure, since
  reaching `max_iter` is the expected outcome at a finite horizon set that way.
- `skagent.algos.vfi`'s local `Grid` alias is now `AxisSpec`, so it no longer
  shares a name with the unrelated `skagent.grid.Grid`. It is the `state_grid`
  parameter type of `solve_step` and `solve_bellman`.
- Every gallery page now opens with a short, page-specific summary, so the
  gallery's hover text distinguishes the examples instead of repeating shared
  framing, and each page that draws a model diagram uses it as its thumbnail.
- A Bellman objective runs the block dynamics once per evaluation instead of two
  or three times: `vfi.solve_step`, `estimate_discounted_lifetime_reward`,
  `estimate_bellman_residual` and `estimate_euler_residual` now read the reward
  symbols, the discount factor and the next-period arrival states off a single
  ex post result, and `reward_function` and `transition_function` are defined as
  those projections of `post_function`. Answers are unchanged; the lifetime
  reward and Bellman residual losses are about 2x faster and a D-4 VFI solve
  about 1.3x.
- The Euler and Bellman FOC residuals read a control's marginal reward and its
  effect on the next-period arrival states off one block pass instead of two.
  `BellmanPeriod.grad_post_function` differentiates a list of ex post variables
  from a single pass, and `grad_reward_function` and `grad_transition_function`
  are its projections onto the reward symbols and the arrival states. For `n`
  controls the Euler residual runs `1 + 2n` passes where it ran `1 + 3n`. The
  FOC residual runs `n` where it ran `1 + 2n`, reading the discount factor off
  the same per-control pass. Answers are unchanged.
- Preparing loss inputs no longer rebuilds a `Grid`'s dict once per shock; it
  indexes the dict it has already built. Answers are unchanged.
- Block dynamics no longer call `inspect.signature` once per variable per pass.
  `skagent.utils.param_names` memoizes a function's parameter names, and
  `takes_arguments` reads a decision rule's arity off its code object. Answers
  are unchanged; a block transition is about 3x faster, and value function
  iteration on the D-4 benchmark about 1.5x.

### Removed

- `TabularBestResponseSolver.payoff`. Use `Block.payoff`, which the solver now
  calls; broadcasting the result over the sample axis is the caller's, as it
  always was for everything else on that class.

- Three unused things: `Grid.shape()`, `skagent.grid.torched()`, and
  `skagent.models.benchmarks.euler_equation_test`. The last was a stub that
  tested nothing — it answered `NOT_IMPLEMENTED` for every model and `SKIPPED`
  for the one perfect-foresight case — so the missing check it stood in for is
  now recorded beside U-3's registration instead of reported as a result.

- `skagent.solver.solve_multiple_controls` has been replaced by
  `solve_in_order(method, order)`, which takes a method object. The old function
  fused a schedule with a method: the caller's `control_order` was the schedule,
  and the rest of the function was a policy network per control. Now that the
  two are separate, the same order can drive a tabular solver or an exact backup
  and not only a network. Removing the function also removes two defects. It
  returned untrained networks for the controls the caller left out of the order,
  and those networks were callable, numeric and indistinguishable from a solved
  rule; a starting profile is now a constant per control, so an unsolved
  decision is visibly provisional. It also derived no order of its own, so a
  repeated symbol amounted to an iterated best response with no convergence
  test. `solve_in_order` says as much and points to a schedule that does test
  for convergence.

- `vfi.solve`, the legacy value-backup entry point. `vfi.solve_step` replaces
  it: it carries an explicit discount factor rather than folding one into the
  continuation, and returns the value and policy as grids over the state grid
  rather than as dict-taking callables. A block with no control at all is out of
  its scope; `DBlock.get_arrival_value_function` still evaluates one.

### Fixed

- `BellmanEquationLoss` is the all-in-one objective of Maliar, Maliar and Winant
  (2021, Definition 2.10, eq. 15): the product of the Bellman residuals, and of
  the FOC residuals, at two independent next-period shock draws. It squared a
  single draw, which adds the variance of the continuation value to the
  objective, so in a stochastic model it scored the exact value function as
  wrong. `EulerEquationLoss` already used the product. Both losses now draw the
  second realization with one shared helper.

- The Euler and Bellman losses' second shock draw works for a period with no
  arrival states, where it raised `StopIteration`, and for an aggregate shock,
  whose single draw it could not convert. The batch shares the aggregate draw.

- `estimate_bellman_foc_residual` returns the marginal reward alone for a
  control the continuation value does not depend on. A value callable that
  ignores the arrival states made it raise a `RuntimeError` from autograd,
  although its own comment already treated a missing dependence as a zero
  gradient. An infinite `dV/dc` now raises the `ValueError` a NaN one did, where
  it had passed into the residual.

- `ann.train_block_nn` accepts a numpy integer for `epochs`. It had required a
  Python `int`, while `maliar_training_loop` accepts any integer type for
  `epochs_per_iteration` and passes it through, so a count read off a numpy
  array cleared the loop's check and then failed inside the first iteration.

- `loss.static_reward` called without `parameters` evaluates the period's
  calibration. It had defaulted `parameters` to an empty dict, which every
  `BellmanPeriod` method takes as supplied, so a reward reading a calibrated
  parameter raised a `KeyError`.

- A policy or value network for a control with an empty information set returns
  one value per state, taking the batch size from the states. `BlockPolicyNet`
  and `BlockPolicyValueNet` returned a single value whatever the batch, while
  both value functions raised on stacking no columns.
- `Net(copy_weights_from=source)` copies the source's weights. Storing the
  source as an attribute registered it as a submodule, so the new network
  counted the source's parameters as its own and every copy raised.
- `BlockPolicyValueNet(init_seed=...)` fixes the value head as well as the
  backbone and policy head. The value head was drawn after the seeded
  initialisation, from the global random state.

- `Block.display_formulas` renders a lambda's body. It had been taking the
  source line from the first colon onwards, which on the usual
  `dynamics={"u": lambda ...}` is the dict key's colon, so the "formula" kept
  the whole `lambda ...:` prefix, and trailing punctuation was trimmed by
  stripping characters, which cannot tell the dict's closing brace from a
  parenthesis the body ends with. The fragment is parsed now. 138 of the 147
  equations in the shipped models are affected.

- The lemons gallery page prints its fixed points to four places rather than
  raw, marks the steps in its clearing maps with the open and filled circles
  that say which value the market clears at, and draws each market's closed-form
  price behind its simulated paths, so a path that wobbles is visibly wobbling
  around the right answer rather than doing something unexplained.

- The resource-extraction gallery page drew a discounted problem without its
  discount factor. `DiscFac` is the block's one unread parameter, so the figure
  dropped it the way it drops any unread parameter; passing `discount=` draws it
  as the hexagon instead.

- `skagent.solver.project` no longer raises `TypeError` on a decision that reads
  out of the entity class it is splitting. Such a control is copied as the
  author wrote it: the joins the projection synthesizes are what its information
  set names, so it reads the reassembled class. It was being handed to the
  per-instance wrapper written for equations, which asks a `Control` for
  parameter names it does not have.

- The simulator refuses an arrival state that is an entity attribute but does
  not carry that entity's axis. Each instance's state next period has to be its
  own; a value standing for the whole class replaces the cross-section with a
  single number and leaves every aggregate of it unchanged, so the model goes on
  producing the same path and nothing downstream can report it. An ordinary
  per-instance equation may still return one value and broadcast.

- An agent that owns several reward symbols is paid their sum everywhere, not
  the first symbol declared.
  `Block.get_state_rule_value_function_from_continuation` took
  `calc_reward(vals).values()[0]`, and the three residual builders in
  `skagent.bellman` took `get_reward_sym`, the first symbol matching the agent.
  An additively decomposed utility -- the Tree Killer benchmark's Alice, paid
  `E + V` -- was therefore valued at one of its parts, and a part that does not
  move with the control made the Euler and FOC builders refuse the model as
  having a reward structurally independent of the decision. The value functions
  also take an `agent` now, and refuse one the block does not pay rather than
  returning the empty sum. `BellmanPeriod.get_reward_sym` is removed;
  `get_reward_syms` is what every caller wanted.

- The `rng` argument to `draw_shocks` reaches the distributions a shock draws
  through, so seeding at the draw is reproducible. It set the generator on the
  shock itself and stopped there, and an `IndexDistribution` draws through one
  child per condition while a `TimeVaryingDiscreteDistribution` has no generator
  of its own -- so on either, passing a seed silently changed nothing. Seeding
  now recurses, through `skagent.distributions.set_rng`, which is also what
  `Simulator` and `GroundedBlock` have always used; the library had two seeding
  paths that disagreed and now has one. `Environment` and `GymEnv` seed at the
  draw and were the reachable consumers.

- A VFI decision rule whose grid gives an information-set variable a single
  point is now constant along that variable, instead of returning NaN. One point
  fixes a level and says nothing about a slope, so interpolating along the axis
  divided by a zero spread. The NaN reached only the scalar calling path, so the
  same rule answered correctly when handed arrays.

- `Block.relevance_graph` answers on a projected block again. A projection
  declares the class beside the rest of itself, so it declares two, and the
  expansion step refused it as a model of several classes. An expansion is now
  read as it stands: the two sides are distinct symbols there, so the reliance
  between them is an ordinary pair of edges rather than a self-loop to derive.

- The NaN guard on a reward looks at the value rather than at the container it
  arrives in. It was spelled as a pair of `isinstance` checks against
  `torch.Tensor` and `np.ndarray`, and a Python float or a numpy scalar is
  neither, so `float("nan")` and `np.float64("nan")` passed it silently. That
  made the guard a property of the shapes a model happens to produce: the
  shipped models return one reward per grid point, so they were checked, and a
  mechanism returning a single number was not. Both sites now share
  `skagent.utils.any_nan` -- the static reward in `skagent.loss` and the
  lifetime-reward loop in `skagent.bellman`.

- Composing two blocks that declare the same symbol raises instead of keeping
  the later one. Every merged view of a composed block is a dict built in block
  order, so the earlier declaration was dropped without a trace: its equation
  never ran, and whatever read the symbol read something else. Where the
  sub-blocks carry entity classes the loss was larger than the symbol -- a class
  whose only variable was overwritten was not reported at all, so the model had
  one fewer population than it declared. No shipped model or projected block
  repeats a symbol, which is what makes this a refusal rather than a
  deprecation.

- `ExactBestResponse.rule_distance` compares two rules over a shock that is
  neither a state-grid axis nor pinned in scope, using the shock's own
  discretization nodes -- the points the backup integrates it over. A rival's
  private draw is such a symbol: it has no single value to compare at and no
  axis to vary along, and it raised `KeyError` before. Pinning it in scope was
  the only way to run a projected solve, and pinning is what stops the backup
  integrating it, so the schedule was forced onto the one path that conditions
  the decision on a realization the decider cannot see. On Cournot with private
  costs uniform on `[2, 6]` at three firms, the integrated solve reproduces the
  Bayesian-Nash rule exactly where the pinned one is wrong by 0.75 at the ends
  of the cost range -- it recovers the level and not the slope.

- `consumer.yaml`'s `portfolio choice` block declares its dynamics. `dynamics`
  was indented one level too deep, so it was a key of `shocks` and the block had
  no share and no return. The malformed version is kept as the fixture
  `validate_block` is tested against.

- `Block.relevance_graph` finds a decision's reliance on the other instances of
  its own entity class and reports it on the class's own symbol, as a self-loop.
  Cournot's three interdependent firms were reported as one decision with no
  edges, so the model read as one firm deciding alone. One symbol cannot refer
  to another instance of itself, so the criterion now runs on a split of the
  class -- `solver.project`'s -- and the projected names are read back. A class
  of one keeps its edgeless report, and a class the calibration does not size
  raises instead of being answered as though it held one instance.
- A `RelevanceGraph` says what a self-loop means instead of leaving it to the
  shape: `plate(decision)` gives the `Plate` -- the entity class and its size --
  that the decision is one rule per instance of, and `crosses_instances` says
  whether a reliance holds across that class's instances. `draw()` puts a plated
  decision in a labelled box, as the model diagram does, so the loop inside it
  reads as one instance relying on the others.
- `solve_in_relevance_order` refuses a decision that relies on itself, naming
  `project` and `solve_symmetric_equilibrium`. A component's member count is not
  on its own the cyclicity test: such a decision is a component of one, and one
  pass returns a rule inconsistent with the aggregate that rule induces.

- `RBlock.get_controls` returned a list of symbols where `Block.get_controls`
  returns a mapping from symbol to `Control`, so the accessor's type depended on
  whether a block was composed. `RBlock` no longer overrides it: the inherited
  implementation reads the merged dynamics and is correct for both. Every
  multi-agent and entity model is an `RBlock`, so `.items()` and indexing worked
  on single-block models and failed on exactly the composed ones.
- `static_reward` sums the reward symbols in scope instead of taking the first,
  so an agent owning several reward variables is optimized against all of them.
  A single agent whose reward was `u + v` was previously trained against `u`
  alone.
- `StaticRewardLoss` takes the agent whose payoff it maximizes, and
  `solve_multiple_controls` reads it off each control it trains, so a network no
  longer maximizes another agent's objective. Every control was previously
  trained against the block's first reward symbol: on a two-player game that
  trained player 2's network to maximize player 1's payoff, and the solved
  profile was neither player's best response. A control carrying no attribution
  on a block whose utilities have several owners now raises instead of picking
  an owner.
- A `Uniform` whose bounds coincide, and a `Normal` with zero spread, draw their
  point mass instead of `NaN`. Drawing by inverting the quantile function
  returns `NaN` for a zero-spread distribution where sampling directly does not.
- `!Control` produced a token that discarded its arguments, so a YAML-loaded
  block had no controls and the agent's name was parsed as an expression and
  reported as an arrival state. The tag now builds a `Control`, whose bounds may
  be declared as expressions, and refuses a malformed declaration.
- Draws did not couple: `Bernoulli` at p 0.5 against 0.5001 under one seed
  changed 100% of its draws, so a finite difference through a discrete shock
  measured the reshuffled sample path rather than the parameter. Distributions
  are now drawn by inverting them at uniforms from their own generator, which
  also makes the torch backend honour that generator at all.
- `extract_dependencies` had no branch for `Rule`, the type `DBlock` compiles
  string-valued dynamics into, so it returned no dependencies for them. Every
  structure derived from those edges -- the dependency graph,
  `get_arrival_states` and the relevance criteria over them -- was computed on a
  model that had lost them. `Rule` also gains a public `free_symbols`.

## [0.1.0] - 2026-08-12

First release.

### Fixed

- `tree_killer_block`'s chance mechanisms called torch's `.float()`, so the
  model could not be simulated on the numpy path its shocks declare. Its payoffs
  also left every decision optimal independently of the others: the patio's
  value now rises when the tree dies, and the magnitudes give the game strategic
  tension. Its shocks are now declared in constructor-tuple form, so
  `construct_shocks` can seed them.
- A continuation rebuilt by `vfi.value_array_to_function` read only the axes of
  the value grid, so an arrival state that was not gridded was silently
  discarded. It now raises `ValueError` when handed one. This was not academic:
  with D-3's survival state `liv` off the grid, the continuation could not
  depend on `liv'`, the survival probability cancelled out of the backup, and
  value iteration converged to the no-mortality MPC.

- `vfi.bellman_step` marks a grid point's optimum **unidentified** when two
  multi-start optima tie in value but disagree in the control, and the
  information-set projection now takes its invariance check and its surviving
  slice over identified points only. Previously an absorbing state with zero
  reward and continuation -- D-3's dead `liv = 0` slice, where every control is
  optimal and the optimizer returns its seed -- made the projection raise on a
  policy spread that carried no information.

- `vfi.bellman_step` seeds each per-point optimization from a _set_ of
  candidates (warm start, midpoint of finite bounds, and `x0` clamped into the
  bounds) and keeps the best optimum, instead of picking one seed by a priority
  rule. Under the old rule `x0` was reachable only when a bound was open, so a
  box like the natural borrowing limit's `[0, m + H]` was seeded at its midpoint
  -- far above the optimum and outside the optimizer's basin -- and in
  `solve_bellman` a collapsed iterate then re-seeded the next backup at its own
  bound. Candidates beyond the first are optimized only when their seed already
  matches or beats the incumbent optimum, which for a unimodal objective costs
  one extra function evaluation rather than an extra optimization.

- `d3_block` (Blanchard mortality) was unusable by the `vfi` solver and did not
  match its own analytical policy. Two fixes: the reward `liv * crra_utility(c)`
  now coerces `liv` with `as_tensor` (a bare `numpy * tensor` raised `TypeError`
  on the grid-backup path, same class as the `_clamp_min` fix); and utility is
  now computed from the _arrival_ `liv` (declared before the survival update
  `liv = liv * live`), the Blanchard "consume then face mortality" timing, so
  the solver recovers `c = kappa_s * (m + H)` exactly instead of drifting off by
  `O(1 - s)`. Perfect-foresight (`live = 1`) simulations are unchanged.

- `d1_block`'s consumption control declared an upper bound but no lower bound,
  so the `vfi` solver optimized over `[-1e12, W]` and its line search reached
  the `log(c < 0)` region. The optimizer then aborted and returned its own seed,
  which presented as a converged flat objective: `c = W` at every period,
  reported `converged=True` with a zero residual, and insensitive to grid
  refinement. `c` now has a `1e-4` floor, as `d4_block` and `u2_block` already
  do.

- `u2_block`'s cash-on-hand dynamic guarded a division with `torch.clamp`, which
  rejects the numpy/scalar inputs the VFI solver passes, so the block could not
  be solved by `vfi`. A `_clamp_min` helper now clamps on both torch tensors and
  numpy/Python scalars, leaving the tensor path unchanged.

- `u3_block`'s cash-on-hand dynamic carried the same `torch.clamp` guard and so
  was likewise unsolvable by `vfi`; it now uses `_clamp_min`. The tensor path is
  unchanged. Latent because no test had solved U-3 on the numpy path.

- Benchmark blocks `d2_block` and `d3_block` imposed a no-borrowing constraint
  (`c <= m`, i.e. end-of-period assets `a' >= 0`) that contradicts their
  unconstrained perfect-foresight closed-form policies, which borrow against
  human wealth. The blocks now use the natural borrowing limit `c <= m + H`,
  with `H = y / r` derived from each calibration as a module-level constant, so
  each coded model matches the analytical policy it is validated against. The
  mismatch was latent until a solver exercised the control bounds; single-step
  and analytical-policy tests missed it because their test states (`a >= 0.5`)
  never reach the borrowing region.

### Added

- D-3 (Blanchard mortality) VFI benchmark:
  `test_d3_single_backup_analytic_continuation` recovers `c = kappa_s * (m + H)`
  from a single `bellman_step`, integrating the hidden 2-node `Bernoulli`
  survival shock. `test_d3_iterated_converges_to_analytic` reaches the same
  policy by value iteration, with the survival state `liv` on the state grid.

- D-1 (finite-horizon log utility) VFI benchmark:
  `test_d1_finite_horizon_converges_to_analytic` recovers the non-stationary
  rule `c_t = (1 - beta)/(1 - beta^(T-t)) * W` to ~1% by ordinary value
  iteration, with the time counter `t` on the state grid. No finite-horizon code
  path is needed: `t` is an arrival state and the horizon is the reward's
  `(t < T)` cutoff, so backward induction is a fixed point in the extended state
  space, reached in O(T) iterations. The `t` axis must extend one slice past the
  last nonzero reward, so that the continuation's linear extrapolation off the
  top of the axis is flat at zero rather than a reflection of the last consuming
  period.

- U-1 (Hall random walk) VFI benchmark:
  `test_u1_continuous_shock_recovers_pih_closed_form` recovers
  `c = (r/R)(m + H)` from a single `bellman_step` under an analytic PIH
  continuation. The first benchmark with a continuous shock, and so the only
  benchmark-level exercise of `disc_params`: `eta ~ Normal` becomes a
  Gauss-Hermite node axis, and `m` then varies along both it and the asset axis.

- U-3 (buffer stock, two income shocks) VFI benchmarks. Both `psi` and `theta`
  feed the pre-state `m`, so both become node axes and `m` varies along all
  three grid axes while pinning down neither shock individually -- the case
  where the gather-and-fit consistency check is load-bearing.
  `test_u3_two_prestate_shocks_degenerate_limit` recovers the PIH closed form in
  the limit where U-3 reduces to U-2 (`sigma_theta = 0`, `CRRA = 1`), the only
  limit in which U-3 has one. `test_u3_two_prestate_shocks_properties` asserts,
  at U-3's own calibration, the properties that do not depend on the supplied
  continuation being the model's own.

- `skagent.information`: classifies each shock, per control, by whether the
  control's information set accounts for it -- `observed` (every route to the
  objective is intercepted, so a solver may condition on it), `hidden`
  (integrate inside the maximization), or `mixed` (partly informed _and_
  separately relevant, which needs filtering, so refuse). A d-separation test,
  not a syntactic one: a shock in no information set is still accounted for if
  it only reaches the objective through a pre-decision variable that is.
  `d_connected` is a Bayes-Ball sweep answering every candidate node in one
  traversal.
- `ModelAnalyzer.influence_graph(dynamic=True)` and `Block.shock_roles()`. The
  `dynamic` option makes a single-period diagram faithful to one period of a
  recurring problem: each reassigned variable's arrival value becomes its own
  `<name>*` node, and each deciding agent gets a continuation-value utility
  node. Without the first, conditioning on a variable's information-set entry
  conditions on next period's value; without the second, a shock reaching the
  objective only through the next period looks irrelevant.

- `skagent.relevance`: strategic-relevance analysis via the Koller & Milch
  s-reachability criterion. `is_s_reachable` and a `RelevanceGraph` wrapper
  (`relies_on`, `is_acyclic`, `sccs`, `condensation`, `draw`) over an
  influence-diagram `networkx.DiGraph`. Validated against Koller & Milch (2001)
  Fig. 3 (a)-(e).
- `ModelAnalyzer.influence_graph()`: returns the influence-diagram (SCIM) view
  consumed by `skagent.relevance` -- chance/decision/utility nodes with causal
  edges, parameter nodes dropped.
- `Block.relevance_graph()` and `Block.relies_on()`: strategic-relevance API on
  any block (`calibration` defaults to empty, since relevance is structural).
- `skagent.models.macid`: multi-agent influence diagram illustration models,
  starting with the Tree Killer (`tree_killer_block`), the Koller & Milch (2001)
  Fig. 1 MAID. Chance nodes are encoded as structural CPDs (deterministic
  mechanism plus an exogenous shock) and binary decisions relaxed to `[0, 1]`
  controls; cross-checked against PyCID's `tree_doctor` example.
- `skagent.algos.best_response`: solves a block's decisions one at a time in the
  order its relevance graph implies, each maximizing its own agent's payoff
  conditional on what it observes. `TabularBestResponseSolver` (`solve`,
  `best_response`, `conditional_payoffs`, `mixed_rule`) and `TabulatedRule`, a
  decision rule tabulated over information cells. A cyclic relevance graph
  raises rather than returning rules that are not best responses.
- `Block.calc_reward` takes an optional `agent`, computing only that agent's
  reward variables; their sum is the agent's payoff.
- `examples/models/plot_tree_killer_relevance.py`: computes the Tree Killer's
  relevance graph, reads a solution order off it, solves the game in that order,
  and checks each reliance claim numerically.
- `tests/test_benchmark_bound_consistency.py`: regression test asserting each
  unconstrained closed-form benchmark's analytical policy is feasible under the
  block's own control bounds on states that reach the borrowing region
  (`a' < 0`).
- Block guide: declaration order and symbol aliasing (a reward reads its inputs
  as of its own declaration point, so reward and transition can see different
  values for one symbol), plus three authoring rules for solvable blocks --
  declare both control bounds when the reward is undefined outside the feasible
  set, extend a terminal axis one slice past the last nonzero reward, and keep
  dynamics agnostic about torch vs numpy input.

### Changed

- New `skagent.influence` module owns the influence-diagram substrate: `SCIM` is
  now a class carrying the conditioning-context and objective vocabulary, a
  memoized Bayes-Ball d-separation engine, and the graph transforms, instead of
  a five-field namedtuple. `is_s_reachable(scim, d1, d2)`,
  `RelevanceGraph.from_scim(scim)` and `shock_roles(scim, shocks)` replace their
  positional-argument forms.

- `vfi` projects a policy onto an information-set variable that varies along
  **several** grid axes by gathering every `(coordinate, control)` pair,
  sorting, and fitting one 1-D rule, replacing the previous single-axis relabel
  plus monotonicity assert. Sorting supplies well-posedness, so monotonicity is
  no longer required; the guard is instead that samples sharing a coordinate
  must agree in the control, which checks the block's own claim that the control
  depends on nothing outside its information set. Restricted to a
  single-variable information set -- with other variables present, each of their
  slices would gather a different coordinate -- and raising otherwise.

- `ModelAnalyzer` classifies a dependency as `lag` by **declaration position**
  rather than by membership in the arrival-state set: a dependency reads its
  symbol's pre-assignment value unless that symbol is assigned earlier in the
  order. Whether that is a lag then depends on what supplies the pre-assignment
  value -- the previous period (`lag`), the calibration (`param`, even if the
  block reassigns the symbol later), or a within-period shock (`shock`). The
  membership test could not distinguish a variable read before its own update
  from one read after, so a dependency on a post-update value was reported as
  lagged.

- `ModelAnalyzer` assigns a control that declares no `agent` to the block's sole
  reward-owning agent when there is exactly one. Such a control was previously
  `"global"` while the reward belonged to a named agent, so the two never met
  and the control appeared to own no reward.
- Development and CI use [uv](https://docs.astral.sh/uv/) instead of pip: GitHub
  Actions installs via `astral-sh/setup-uv`, Read the Docs via asdf, both run
  `uv sync`; source/contributor docs use `uv sync` / `uv run`. The public PyPI
  install remains `pip install scikit-agent` (#166).

- `GymEnv._bounds_at` treats a single-point feasible set (`lo == hi`, which the
  natural borrowing limit produces at `m = -H`) as valid, returning that point;
  it now raises only on a genuinely inverted bound (`hi < lo`).

- `compute_gradients_for_tensors` returns a zero tensor (instead of `None`) for
  a variable with no computational path to the target, and raises `ValueError`
  when a `wrt` tensor does not require gradients; the `BellmanPeriod` gradient
  methods (`grad_reward_function`, `grad_transition_function`,
  `grad_pre_state_function`) inherit the tensor-only contract (#129)
- Declared `networkx >=3.3` as a dependency (previously transitive); the floor
  provides `is_d_separator`, used by `skagent.relevance`
- `ModelAnalyzer` now builds an annotated `networkx.DiGraph` (`self.G`) as its
  source of truth and derives `node_meta` / `edges` from it; `to_dict()` output
  is unchanged (byte-for-byte regression tested), so `ModelVisualizer` is
  unaffected
- Declared `torch >=2.0` as the minimum supported PyTorch version
- Refactored `BellmanPeriod` with type hints, docstrings, and improved parameter
  handling
- Introduced `_resolve_parameters`, `_resolve_decision_rules`, and
  `_resolve_shocks` helper methods for consistent fallback logic
- Added gradient computation methods (`grad_reward_function`,
  `grad_transition_function`, `grad_pre_state_function`) to `BellmanPeriod`
- Added shock resolution support in `BellmanPeriod` methods
- Moved `compute_gradients_for_tensors` tests from `test_bellman.py` to
  `test_utils.py`
- `EulerEquationLoss` no longer takes a `discount_factor` parameter; the
  discount factor is now resolved from `bellman_period.discount_variable`
- `EulerEquationLoss` constrained mode uses the Fischer-Burmeister function
  (equation 25) for both the lower-bound and upper-bound sides of the
  complementarity condition. A control with an `upper_bound` uses
  `FB(f, ub - x)`, a `lower_bound` uses `FB(-f, x - lb)`, and a control with
  both uses a two-sided form that reduces to either one-sided residual when the
  opposite bound is slack (#191)
- `EulerEquationLoss` now estimates the squared expected Euler residual with the
  all-in-one operator: the _product_ of two residuals at independent next-period
  shock draws (Maliar, Maliar, and Winant 2021, JME), rather than the square of
  a single draw. The product is an unbiased estimate of `(E[f])**2`, whereas
  squaring one draw adds `Var(f) >= 0` and biases the solution of any stochastic
  model. For deterministic models the two draws coincide and the loss is
  unchanged.
- `estimate_euler_residual` resolves the discount factor dynamically from the
  model and supports multi-control models (returns a dict for >1 controls)
- Control bounds (`lower_bound`, `upper_bound`) accept either a number (a
  constant bound) or a callable of the control's information-set variables.
  Numbers are normalized to zero-argument callables at the `Control` boundary,
  so every downstream consumer sees a uniform callable interface (#191).
- Introduced `mortality_block` (and `mortal_cons_problem`) to demonstrate how to
  encode stochastic mortality and agent rebirth as a composable `DBlock`.
- `train_block_nn` now always returns a 3-tuple
  `(network, final_loss, optimizer)`; previously it returned a 2-tuple unless an
  optimizer was passed in. Callers should unpack three values.
- `maliar_training_loop` accepts an `lr` argument controlling the learning rate
  of its internal Adam optimizer.
- Consolidated the open-bounds scaling and decision-function plumbing shared by
  `BlockPolicyNet` and `BlockPolicyValueNet` into `BellmanPeriodMixin`.
- `skagent.algos.vfi.ar_from_data` now produces decision rules that follow the
  library's calling convention — positional arguments in `control.iset` order
  (`dr(*iset_values)`) instead of the previous keyword form (`dr(m=…)`) — so a
  VFI-fitted rule is a drop-in for `BellmanPeriod`, `loss`, and `solver`.
  `vfi.solve` transposes each fitted policy to `control.iset` order to guarantee
  the positional argument order regardless of how the caller ordered the grid.
- Renamed `vfi.solve`'s `calibration` argument to `scope`. VFI uses it as the
  general evaluation scope (merged with each grid point to form `pre_states`),
  which legacy usage populates with fixed parameters _and_ fixed exogenous
  values such as a shock realization — broader than the parameters-only
  `calibration` used elsewhere in the library.
- Rewrote `skagent.algos.vbi` docstrings in numpy/scipy style; the module and
  `solve` docstrings now document VBI's full-observation assumption (the
  per-point optimization conditions on the complete information set and does not
  integrate over unobserved variables).

### Added

- `vfi.bellman_step`: one exact value backup on the `BellmanPeriod` protocol —
  the per-iteration update of value-function iteration on the interface the
  torch stack speaks, with explicit discount factor, multi-reward summation, and
  deterministic (empty-shock) handling. Returns
  `(dr_from_data, value_array, policy_array)`. Optimizes one or more controls
  jointly (`scipy.optimize.minimize` over the stacked control vector) and
  reprojects each policy onto its own information set (design §5): drops grid
  axes outside a control's iset (Mechanism A) and reindexes a derived pre-state
  like `m = a·R + y` onto its own coordinate (Mechanism B). Legacy `vfi.solve`
  is unchanged (the deliberate discount-folded-into-continuation path).
- `vfi.solve_bellman`: value-function iteration driving `bellman_step` to a
  fixed point — each backup takes the previous iterate's value grid as its
  continuation (via the new `vfi.value_array_to_function`) and warm-starts the
  optimizer from the previous policy. Stops on the sup-norm value change
  (`converged`, `n_iter`, `residual` reported on `value_array.attrs`);
  non-convergence warns, or raises under `raise_on_nonconvergence`.
- Discretized shock expectations in VFI (`disc_params`): `bellman_step`
  integrates _hidden_ shocks (in no control's information set) inside the
  per-point `max` via `Distribution.discretize` + `expected`, and
  `vfi.value_array_to_function` integrates _observed_-shock grid axes out of the
  arrival value (`W(s) = E_obs[V(s, obs)]`); `solve_bellman` threads
  `disc_params` through both. This lifts VFI's old full-observation restriction,
  so problems whose optimum is an expectation over an unobserved shock (and the
  U-2 log-utility permanent-income benchmark) are now solvable.
- **Constraints** user-guide page documenting the ways to constrain an
  optimization problem: bound declaration on `Control`, the open-bounds
  policy-network transforms, the bilateral Fischer-Burmeister complementarity
  loss, how the mechanisms compose, and VFI's box-constraint handling, with a
  table of where each mechanism is available (#191).
- **Maliar method** user-guide page explaining the all-in-one expectation
  operator, the Euler and Bellman residual losses (and the slope-versus-level
  identification difference between them), `maliar_training_loop`, and how
  bounded controls connect to the constraints page (#215). The Algorithms guide
  now links to it.
- `fischer_burmeister(a, h)` utility for smooth complementarity conditions
- `examples/algorithms/plot_train_against_known_solution.py` gallery example
  (renamed from `plot_maliar_training.py`): trains a shared-backbone
  policy/value network with `train_block_nn` and compares the trained policy
  against the U-2 analytical permanent-income solution. Its docstring now states
  that it uses direct SGD on the MMW'21 objective rather than the iterative
  `maliar_training_loop`.
- `examples/algorithms/plot_maliar_training_loop.py` gallery example: runs the
  full `maliar_training_loop` (all-in-one operator + forward-simulation
  resampling + inner SGD) on the U-3 buffer-stock model, which has no
  closed-form solution, and validates the trained policy against the
  buffer-stock properties `0 < c <= m` and an average propensity to consume that
  declines monotonically with wealth.
- `D-4` benchmark: a deterministic CRRA consumption-savings model with a binding
  borrowing constraint (`c <= m`) and impatience (`betaR = 0.9568 < 1`). The
  binding constraint precludes a closed form, so instead of an analytical policy
  it provides `d4_vfi_reference_policy` (a value-function-iteration oracle,
  reached via the new `get_reference_policy` accessor). The model dynamics and
  the constraint live entirely in the `DBlock`. The accompanying
  `TestD4ConstrainedEulerVFI` trains a policy-only network on the
  Fischer-Burmeister Euler/KKT residual (`EulerEquationLoss(constrained=True)`)
  and matches the oracle to a mean gap of 0.30% (max 0.83%): the in-package
  demonstration that the MMW'21 Euler method reaches benchmark accuracy on a
  constrained problem once the constraint anchors the consumption level.
- `get_reference_policy(model_id)` accessor for benchmarks that have a numerical
  oracle but no closed-form policy.
- `estimate_bellman_foc_residual` for the first-order condition from the Bellman
  equation, using autograd to differentiate the value network
- `BellmanEquationLoss` gains a `foc_weight` parameter for adding a weighted FOC
  term to the Bellman loss (Maliar et al. 2021, equation 14)
- `BlockPolicyValueNet` (shared-backbone single network with policy and value
  heads) for use with `BellmanEquationLoss` under a single optimizer
- PPO solution algorithm via Stable-Baselines3: `skagent.algos.sb3.PPOAgent`
  wraps a `BellmanPeriod` in a gymnasium environment, trains SB3's PPO, and
  emits a standard skagent decision rule (`#205`)
- `PPOAgent.snapshot()` and the `PolicySnapshot` class, capturing a frozen copy
  of the trained policy (unaffected by later `learn` calls) for comparing
  checkpoints during training
- `skagent.env` module with `Environment` (single-transition stepping of a
  `BellmanPeriod`) and `GymEnv` (gymnasium adapter for Stable-Baselines3)
- `skagent.env.discounted_rollout_reward` for scoring a decision rule by its
  realized discounted return over a rollout
- `skagent.models.benchmarks.d2_optimal_c`, the D-2 closed-form consumption
  function `c = κ(m + H)` keyed on cash-on-hand
- Gallery example `examples/algorithms/plot_sb3_ppo.py` demonstrating PPO on the
  D-4 benchmark (binding borrowing constraint, no closed form; validated against
  a VFI reference)
- NumFOCUS Code of Conduct adopted
- Created a working `Consumption-Saving Model` example in the documentation
  gallery
- Added a **Benchmark Models** user-guide page (a model-agnostic onramp: the
  registry roster and how to fetch and validate models) alongside a runnable
  `plot_benchmark_models.py` gallery tour that introduces each model with its
  equations and plots the lesson it teaches
- Added the public `has_analytical_policy` registry helper to
  `skagent.models.benchmarks`, replacing duplicated closed-form checks in the
  tests and the gallery
- Added an **Algorithms** user-guide page documenting the direct (non-recurring)
  solve workflow — training a `BlockPolicyNet` against reward-based losses
  (`StaticRewardLoss`, `EstimatedDiscountedLifetimeRewardLoss`) on benchmark
  models (D-2, U-2), including multiple-control solves — with a runnable
  `plot_direct_block_solve.py` gallery example
- Expanded the Algorithms API reference with the `skagent.solver` and
  `skagent.loss` modules and `skagent.ann.train_block_nn`
- `skagent.algos.vfi.tensor_decision_rule`, which wraps a numpy-space VFI
  decision rule so it accepts and returns torch tensors (float32 on the grid
  device, detached) for interop with the torch solving stack. Suitable as a
  fixed / ground-truth / warm-start policy, not as a trainable FOC/Euler policy.

### Removed

- `train_block_value_and_policy_nn` trainer and its alternating dual-optimizer
  pattern; value-aware training now uses the single shared-backbone
  `BlockPolicyValueNet` trained with one optimizer. The standalone
  `BlockValueNet` is retained for value-function approximation in future
  algorithms but is no longer used in the Maliar training path.
- `value_network` and `value_loss_function` parameters from
  `maliar_training_loop`
- Removed `AgentTypeMonteCarloSimulator`; mortality is now expressed
  declaratively via `mortality_block` (see Changed). The now-unused
  `calibration_by_age` helper and its API documentation entry were removed with
  it.

### Fixed

- The D-2 benchmark's consumption control had no lower bound, so an exact solver
  could drive `c` negative (where CRRA utility is unbounded); added the `c >= 0`
  floor the sibling blocks already carry.
- The U-1 (Hall random walk) benchmark passed `mean`/`std` to `Normal`, whose
  constructor takes `mu`/`sigma`, so `construct_shocks("U-1")` raised
  `TypeError` and the model was unusable. The income shock is now
  `Normal(mu=0.0, sigma=income_std)`.
- `get_benchmark_model` now returns an independent deep copy of the registered
  block. Previously it returned the shared module-level singleton, so
  `construct_shocks` (which rewrites a block's shock specs in place) leaked
  across callers: a non-default calibration was silently ignored once any other
  caller had constructed the same model, making results depend on execution
  order.
- Fixed the `CRRA` calibration in `perfect_foresight_normalized`: it was a
  1-tuple `(2.0,)`, which broke the CRRA utility power; it is now the scalar
  `2.0`.
- Fixed `skagent.solver.solve_multiple_controls`, which previously crashed on
  its default loss and passed incorrect arguments to `StaticRewardLoss`; it now
  trains a policy network per control via a best-response sweep and returns the
  trained decision rules.
- `train_block_nn` now halts early with a warning on a non-finite (NaN/Inf) loss
  instead of continuing to train on poisoned weights.
- Documentation correctness pass across `docs/` and the examples gallery: the
  `index.md` and quickstart simulation snippets ran `simulate()` without
  `initialize_sim()` and paired `consumption_block` with an initial state it
  does not carry (both crashed verbatim; they now simulate `cons_problem` and
  were verified by execution); the quickstart built `BlockPolicyNet` from a raw
  `DBlock` and read a nonexistent `hidden1` attribute; the parser API example
  used `gamma`, which SymPy parses as the gamma function; `blocks.md` live
  sections referenced a `portfolio_block` defined only inside a comment; the
  benchmark docs said six registry entries instead of seven (D-4 was
  undocumented); gallery narratives contradicted the actual calibrations
  (resource-extraction parameters, the U-2 policy's human-wealth intercept, the
  D-3 median lifetime, and the U-1 smoothing factor).
- New API reference pages for `skagent.bellman`, `skagent.loss`,
  `skagent.distributions`, `skagent.model_analyzer`/`model_visualizer`, and
  `skagent.rule`; added missing entries for `BlockValueNet`,
  `BlockPolicyValueNet`, `train_block_nn`, and `get_reference_policy`; the
  simulation API page no longer documents `MonteCarloSimulator` as a class
  distinct from `Simulator` (it is an alias).
- `solve_multiple_controls` default-loss path crashed (`AttributeError` on
  `None`) and called the loss constructor with a stray positional argument; it
  now resolves `skagent.loss.StaticRewardLoss` and matches its signature. The
  function still has no tests or callers.
- Importing `skagent.simulation.monte_carlo` or `skagent.models.benchmarks` on
  Python 3.9 raised `TypeError` from PEP 604 unions evaluated without
  `from __future__ import annotations`; the imports were added. The `Simulator`
  block parameter is annotated `Union[DBlock, RBlock]` to match documented
  usage.
- Docs build hygiene: `plot_gallery` is a bool; the unused
  `autosummary_generate` flag is gone; the copyright year derives from the build
  date; `sphinx-autobuild` joins the `docs` extra so `make livehtml` works; Read
  the Docs builds with `-W --keep-going` like CI; the empty
  `examples/simulation/` gallery section was removed.
- Project metadata: the PyPI description placeholder ("A great package.") was
  replaced and the Development Status classifier bumped from Planning to
  Pre-Alpha, matching the roadmap's v0.1 proof-of-concept status.

...

[Unreleased]: https://github.com/scikit-agent/scikit-agent/compare/v0.2.0...main
[0.2.0]: https://github.com/scikit-agent/scikit-agent/releases/tag/v0.2.0
[0.1.0]: https://github.com/scikit-agent/scikit-agent/releases/tag/v0.1.0
