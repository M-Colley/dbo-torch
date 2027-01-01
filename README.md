# dbo-torch

Dynamic Bayesian Optimization on [BoTorch](https://botorch.org/) — Bayesian
optimisation for objectives that **drift while you are optimising them**.

Standard BO assumes the system responds the same way to the same input today as
it did an hour ago. Human-in-the-loop problems break that assumption routinely:
people adapt, learn, fatigue, and habituate. When the objective moves, a
stationary GP explains the mismatch as noise, widens its error bars, and keeps
recommending an input that stopped being optimal.

DBO adds one thing — the covariance between two observations decays with how
far apart in time they were taken:

$$k\big((u,t),(u',t')\big) = k_u(u,u') \cdot \alpha^{|t-t'|}, \qquad \alpha \in (0,1]$$

`α` is fitted from the data by marginal likelihood alongside the length scales
and signal variance, so the optimiser **infers how fast the system is drifting**
rather than being told. At `α = 1` the temporal factor is identically one and
the method reduces exactly to stationary BO, which makes the baseline a
configuration flag rather than a separate implementation.

---

## Install

```bash
pip install -e ".[dev]"
```

Requires Python ≥ 3.10, PyTorch ≥ 2.0, BoTorch ≥ 0.12.

## Use

```python
from dbo_torch import DynamicBO, DBOConfig

opt = DynamicBO(
    bounds=[(-5.0, 9.0)],                        # one control parameter
    config=DBOConfig(
        seed_points=[[5.0], [7.0], [3.0]],       # fixed first iterations
        validation_every=10,                     # test the best estimate every 10
    ),
)

for _ in range(80):
    x = opt.suggest()                            # what to try next
    cost = run_one_trial(x)                      # your experiment
    opt.observe(x, cost)

print(f"fitted drift rate: alpha = {opt.alpha:.4f}")
```

`DynamicBO` **minimises** cost. Time is measured in iterations: the first
observation sits at `t = 1`, the second at `t = 2`, and so on. For trials that
are not evenly spaced, pass a time stamp in a unit of your choice with
`opt.observe(x, cost, time=...)`. `α` is then the decay per unit. An
observation without a time stamp is placed one unit after the latest one.

If you know that something changed between two iterations, for example a
participant announces a new goal, call `opt.advance_time(10)`. The next
suggestion then discounts all earlier observations by an extra `α ** 10`, before
any new measurement shows the change.

### The stationary baseline

To compare against ordinary BO on identical data, pin `α = 1`:

```python
from dbo_torch import as_stationary

baseline = DynamicBO(bounds=[(-5.0, 9.0)], config=as_stationary(cfg))
```

Same code path, same acquisition, same everything else — the only difference is
whether the model is allowed to discount the past.

### Validation iterations

Comparing optimisers on the cost they happen to incur is unfair: an optimiser
that explores more will look worse without being worse. A validation iteration
applies the optimiser's **current best estimate** instead of an exploratory
point, which removes that confound.

```python
DBOConfig(validation_every=10)
```

Every tenth iteration then applies the input minimising an upper confidence
bound on cost, and records what the model *predicted* before the measurement
arrives — at the time the measurement is taken, so the comparison is like for
like whatever `acquisition_time_offset` is set to:

```python
opt.prediction_error()
# [{'iteration': 10, 'predicted': 1.42, 'measured': 1.55, 'error': 0.13}, ...]
```

That error is a direct measure of model quality, independent of exploration
luck. It is the quantity that most clearly separates DBO from BO as a run
progresses.

### Context variables

Some drift has a measurable cause. The last symptom rating, a fatigue score or
the difficulty of the coming trial changes the cost of an input, and the
optimiser chooses none of them. Declare such quantities as context variables
and pass their current values with every call:

```python
opt = DynamicBO(
    bounds=[(0.0, 1.0)],                         # one control parameter
    context_bounds=[(0.0, 10.0), (0.0, 2.0)],    # two context variables
)

for trial in trials:
    context = [trial.last_rating, trial.road_amplitude]
    x = opt.suggest(context=context)             # best input for this context
    opt.observe(x, run_one_trial(x), context=context)
```

The covariance gains a factor over the context:

$$k\big((u,c,t),(u',c',t')\big) = k_u(u,u') \cdot k_c(c,c') \cdot \alpha^{|t-t'|}$$

`k_c` has one length scale per context variable, fitted with the other
hyperparameters, and the kernel family of `model.spatial_kernel`. Each context
length scale is bounded below at 2.5 % of the variable's range, the floor
BoTorch applies to its default kernels. A context with few distinct values,
such as a rating on an integer scale, can otherwise be fitted with a length
scale near zero, which relates no two distinct values of it.

The acquisition search covers the control parameters. Context and time are
held at their current values, and expected improvement is measured against the
lowest cost the model predicts for the current context. A recorded prediction
stays with an observation only if the input and the context both match the
suggestion.

`context_bounds` gives the expected range of each variable. The range scales
the variable to the unit interval for fitting, as `bounds` does for the control
parameters. Measured values outside the range are accepted.

A context that never varies leaves the model unchanged: `k_c` is then one for
every pair of observations, and the posterior equals that of an optimiser
without context. Without `context_bounds` the optimiser, its suggestions and
its saved files are the same as before. `DynamicMOBO` takes the same
arguments, and its drift-adjusted front is computed for a given context with
`opt.pareto_front(at_current_time=True, context=context)`.

Two limits apply. First, the optimiser is myopic. It returns the best input for
the context it is given and makes no plan for the effect of that input on later
contexts. When the optimiser's own choices drive the state, as with
accumulating symptoms, each suggestion is a one-step decision. Second, each
context variable adds a length scale that is estimated from the observations
of the run, and with few observations that estimate is uncertain.

---

## Does it work?

Four checks ship with the repo, in increasing order of looseness.

**The covariance matches MATLAB to machine precision.** `matlab_parity/`
generates reference matrices from MATLAB and compares:

```
case                       shape      max|dK|   max|dKrect|  result
1d_integer_time           (8, 8)    8.882e-16     8.882e-16  match
1d_alpha_one              (8, 8)    8.882e-16     8.882e-16  match
1d_fast_decay             (8, 8)    4.857e-17     4.857e-17  match
3d_ard                    (6, 6)    6.661e-16     6.661e-16  match
1d_fractional_time        (5, 5)    4.441e-16     4.441e-16  match
```

**The GP posterior matches MATLAB's `fitrgp`.** Same data, same pinned
hyperparameters, worst disagreement `1.6e-14` across posterior mean, latent
standard deviation, and response standard deviation — checked both at the
current time and back at `t = 1`, where the temporal kernel does its work.

**Fitting lands where MATLAB's does.** `fitrgp` fits five data sets exactly as
the reference implementation fits its GP; `DBOModelConfig.matlab_compatible()`
starts from the same point (to `5e-16`), reproduces MATLAB's log likelihood at
MATLAB's optimum (to `4e-14`), and its own fit reaches the same optimum:

```
case               LL matlab   LL python   alpha ml  alpha py
1d_drift_n10        -17.3868    -17.3868    1.00000   1.00000
1d_drift_n25        -32.0804    -32.0804    0.98875   0.98875
1d_drift_n40        -45.1800    -45.1800    0.98891   0.98891
1d_flat_n25          -9.6830     -9.6830    0.99980   0.99980
3d_drift_n30        -35.1692    -35.1692    0.97814   0.97814
```

**The published behaviour reproduces.** `examples/replicate_ral.py --seeds 10`
runs the RA-L protocol against ten simulated participants whose ideal input
falls from 5 Nm to 0 Nm over 80 iterations:

```
 iter |   DBO cost    BO cost |  DBO torque  BO torque |  ideal
   10 |      0.497      0.549 |       4.783      4.836 |   4.43
   20 |      0.812      0.910 |       4.729      4.827 |   3.80
   30 |      1.698      1.902 |       4.612      4.816 |   3.16
   40 |      1.724      2.285 |       4.238      4.799 |   2.53
   50 |      1.629      2.517 |       3.565      4.453 |   1.90
   60 |      1.087      1.589 |       2.362      2.880 |   1.27
   70 |      1.586      2.110 |       1.923      2.541 |   0.63
   80 |      1.007      2.424 |       0.824      2.248 |   0.00
```

Indistinguishable early, separating late — the reported pattern. The paper
gives final applied torque as 1.2 ± 0.33 Nm for DBO against 2.6 ± 0.25 Nm for
BO; this simulation gives 0.82 against 2.25.

Each entry averages one noisy measurement per participant, and optimisation
trajectories are chaotic: a different library version, or even a different
BLAS thread count, sends individual runs down different paths. Expect entries
to move by a few tenths between machines, and read the pattern rather than
the decimals.

See [matlab_parity/SETUP.md](matlab_parity/SETUP.md) to run the MATLAB side,
including which toolbox you need and how to install the reference
implementation without overwriting your MATLAB.

---

## Configuration

Everything lives in `DBOConfig` and `DBOModelConfig`. The settings that change
results most:

| Setting | Default | What it does |
|---|---|---|
| `validation_every` | `None` | Apply the best estimate every N iterations. |
| `validation_visited_only` | `True` | Restrict the best estimate to already-tried inputs. Matches the reference implementation; set `False` to search the full domain, which tracks fast drift better. |
| `exploration_ratio` | `0.1` | Re-searches with inflated variance when the acquisition function collapses onto a point the model is already sure about. `0` disables. |
| `acquisition_time_offset` | `0.0` | `0` scores candidates at the current time, as the reference does. `1` scores them at the time they will actually be evaluated, removing a one-step lag. |
| `model.stationary` | `False` | Pin `α = 1` for the BO baseline. |
| `model.alpha_parameterization` | `"decay"` | `"decay"` fits `1 − α` in log space, reproducing the reference. `"direct"` fits `α` under an interval constraint and behaves better when drift is fast. |
| `model.spatial_kernel` | `"rbf"` | Squared exponential with ARD, as the reference DBO kernel uses. `"matern52"` also available. |
| `refit_every` | `1` | Refit hyperparameters every N iterations; in between, the last fit is carried over. |
| `warm_start` | `False` | Start each refit from the previous fit instead of from fixed starting values. Faster, but a fit that reached a bound (`α` at 0 or 1, no signal variance, a length scale near zero) stays there. The reference restarts every fit. |
| `model.reference_init` | `False` | Start fitting from the reference's data-dependent values (lengthscale half the domain width, signal and noise SD `std(Y)/√2`). |
| `model.noise_floor_fraction` | `None` | Noise SD floor as a fraction of `std(Y)` (the reference uses `0.01`), instead of the absolute `noise_lower_bound`. |
| `model.lengthscale_starts` | `(1.0, 0.5, 0.25)` | Fit from the starting lengthscales scaled by each factor and keep the most likely fit. `(1.0,)` fits once, as the reference does. |
| `model.priors` | `False` | Fit with the priors of BoTorch's default model: dimension-scaled lengthscale priors, a noise prior and a fixed signal variance. Meant for sessions of a dozen noisy ratings, where plain maximum likelihood can send lengthscales to infinity and the noise to its floor. |

By default, hyperparameters are fitted by plain maximum likelihood with no
priors, as in the reference. Inputs are scaled so the optimisation domain is
the unit cube (the time column is never scaled), and costs are standardised.

With few observations that likelihood has several optima — typically one that
attributes the variation to the signal and one that attributes it to noise —
so each fit runs from three starting lengthscales and keeps the best. On
RA-L-like data at 10, 20 and 30 observations, a single start from the default
lengthscale fell more than 0.5 nats short of the best optimum in 17, 15 and 5
of 30 data sets; the three starts reached it in all 90.

`DBOModelConfig.matlab_compatible()` switches both transforms off, turns on
the reference's starting point and noise floor, and fits once, for parity
runs; the fitting tier above is run with it.

### Reproducibility and resuming

Each optimiser owns its random-number generator. A run is a function of its
`seed` and its observations alone: it neither reseeds nor consumes torch's
global generator, so a DBO arm and a BO arm in one process cannot perturb each
other, whatever order they run in.

One global setting still has an effect: torch's default dtype. PyTorch's Sobol
sampler computes its first point in that dtype and not in the optimiser's own.
One raw sample then differs by up to `3e-8` of the range, which can move a
suggestion where the acquisition function is flat. Use the same default dtype in
all programs whose runs must agree exactly.

A run does not depend on the warning filters either. BoTorch redraws its raw
samples when the acquisition function is flat over them, and it detects that
only by recording its own `BadInitialCandidatesWarning`. Under
`python -W ignore` it would record nothing and keep the first draw. The
acquisition search therefore holds the filter for that warning at Python's
default, and BoTorch's final warning that no useful raw sample was found is
shown even under `-W ignore`.

`save()` writes the full configuration, library versions, the outstanding
suggestion and the generator state, atomically. `load()` resumes:

```python
opt.save("participant_07.json")              # after every observation
...
opt = DynamicBO.load("participant_07.json")  # after a crash
```

With the defaults (`refit_every=1`, `warm_start=False`) the resumed run
continues exactly as the uninterrupted one would have. `DynamicMOBO` works the
same way.

### Differences from the reference implementation

Where this package departs from the patched MATLAB file, deliberately:

- **Over-exploitation guard.** `exploration_ratio` implements the stock
  "expected-improvement-plus" behaviour: inflate the signal variance and
  search again. In the patched reference file the code path that would do this
  reads the last kernel parameter as the signal amplitude, but in the DBO
  kernel that parameter is the decay rate, and as far as we can trace the
  adjusted value is then discarded by the refit. The same mix-up affects the
  reference's flat-model check, which can force a random point when drift is
  very fast (`α < 1 − exp(−σ)`, with `σ` the noise SD). In the RA-L
  simulation the guard rarely fires: it triggered 0, 5, 3 and 0 re-searches
  in the four runs we checked (two participants, DBO and BO), each run having
  69 acquisition steps.
  So the difference matters little there, but it is not nil.
- **Recorded predictions** are made at the time the point is measured. The
  reference scores candidates at the current time, one step earlier; that
  remains the default for acquisition (`acquisition_time_offset=0`).
- **Defaults are not the reference's.** Input scaling, outcome
  standardisation and three-start fitting are on by default; use
  `matlab_compatible()` to match.

---

## Multi-objective: `DynamicMOBO`

The multi-objective extension gives **each objective its own GP with its own
drift rate**: discomfort can habituate quickly while task time drifts slowly,
and a single global `α` cannot express that. Acquisition is
qLogNEHVI with the baseline points' time coordinates overwritten to *now*, so
the Pareto front being improved is the currently predicted one rather than the
stale observed one — the multi-objective analogue of DBO's posterior-based
incumbent.

```python
from dbo_torch import DynamicMOBO, MODBOConfig

opt = DynamicMOBO(
    bounds=[(-5.0, 5.0)],
    ref_point=[25.0, 25.0],          # worst acceptable value per objective
    config=MODBOConfig(validation_every=10),
)
for _ in range(40):
    x = opt.suggest()
    opt.observe(x, [measure_discomfort(x), measure_time(x)])

print(opt.alphas)                    # one fitted drift rate per objective
front = opt.pareto_front(at_current_time=True)   # the drift-adjusted front
```

Everything minimises, matching `DynamicBO`, and validation iterations use the
same risk-averse criterion: each visited design is scored by a per-objective
upper confidence bound, and the design contributing most hypervolume to the
front of those bounds is applied. On the test suite's benchmark with one
drifting and one stationary objective (16 iterations), the fitted rates
separate as they should: `alphas = [0.983, 0.99999999]`. Under drift,
`pareto_front(at_current_time=True)` and the raw observed front genuinely
differ — the raw front retains designs whose measured values are no longer
attainable, and the drift-adjusted one drops them.

## Unity

This repository is the pure Python library. The Unity integration lives in
[Bayesian Optimization for Unity](https://github.com/Pascal-Jansen/Bayesian-Optimization-for-Unity),
where DBO is a selectable backend alongside BoTorch, CABOP and MetaTAF — see
`docs/dbo-backend.md` there. That project vendors a snapshot of this package
under `Assets/StreamingAssets/BOData/BayesianOptimization/dbo_torch/`.

---

## When to reach for this

DBO helps when the objective genuinely moves during a session — motor
adaptation, learning effects, fatigue, habituation, or an experimental
manipulation that shifts the optimum on purpose. The cost is one extra
hyperparameter and a GP that discounts its own history.

It does **not** help when the objective is stationary and merely noisy. There,
`α` fits close to 1 and you have paid for nothing; ordinary BO is the right
tool. If you are unsure, run both arms with `as_stationary` and compare their
costs. The fitted `α` alone does not decide the question.

A caveat worth stating: `α` is a single global drift rate. If different regions
of your input space drift at different rates, or the drift is endogenous
(driven by the exposure the optimiser itself produces, rather than by time),
this model is misspecified in a way that a fitted `α` will not reveal. A
closed-loop test bed with endogenous drift shows the consequence
([motion-sickness-benchmark](https://github.com/M-Colley/motion-sickness-benchmark),
simulated passengers whose sickness accumulates over 20 to 40 trials, 48
passengers in each of five scenarios). On the cost level DBO fitted median `α`
values of 0.92 to 0.96 and still cost 0.04 to 0.08 rating points more per trial
than stationary BO in all five scenarios (95 % bootstrap intervals exclude
zero). On the change in cost it fitted `α` close to 1 and did no better than
stationary BO. A fitted `α` below 1 is therefore no evidence that DBO helps. If
a measured quantity tracks the cause of the drift, pass it as a
[context variable](#context-variables). In the same test bed the context did not
lower the cost either.

### When the change is announced

If a person tells you that their goal has changed, the time of the change is
known. `examples/goal_change.py` compares what to do with the earlier ratings.
A simulated person rates settings on a 1 to 7 scale, in a session of 12 trials
under one goal and in a second session under another. A strategy has recovered
at the first trial from which every later recommendation stays within one rating
point of the person's best. A run without recovery counts as 13 trials. The table
shows 100 simulated people, two parameters and a rating noise SD of 0.9:

| Second session | Recovered within 12 trials | Mean trials |
|---|---|---|
| Restart from the mean best setting of 30 earlier people | 84 % | 6.6 |
| Keep all ratings, goal as a [context variable](#context-variables) | 79 % | 7.4 |
| Restart without the old ratings | 72 % | 7.9 |
| Keep all ratings, fitted `α` | 70 % | 8.8 |
| That mean setting for everyone, no optimisation | 39 % | 8.3 |
| Keep all ratings, `α = 1` | 27 % | 11.4 |

The fitted drift did not beat a restart: it needed 12 % more trials (95 %
bootstrap interval −2 to +28 %). For an announced change, restart or pass the goal
as a context variable. The fitted drift remains the option for changes whose time
is unknown. Knowledge about earlier people helped most (17 % fewer trials than a
restart, interval 2 to 30 %). With three parameters no strategy recovered for more
than 57 % of the people at this noise level.

All rows use `model.priors=True`. With plain maximum likelihood, a restart needed
12 % more trials for two parameters (interval 3 to 23 %), 10 % more for three
(5 to 16 %), and as many for one (−16 to +14 %).

The table assumes that the two goals are unrelated. `--link` sets the correlation
between a person's best settings for both goals. The cells show the change in mean
trials compared with a restart, with 95 % bootstrap intervals:

| Second session | Correlation 0 | 0.5 | 0.9 |
|---|---|---|---|
| `context`: keep all ratings, goal as a context variable | −6 % (−18 to +8) | −16 % (−27 to −3) | −15 % (−24 to −4) |
| `population`: restart from the mean of earlier people | −17 % (−30 to −1) | −23 % (−34 to −11) | −23 % (−34 to −11) |
| `transfer`: restart from what earlier people with a similar first goal preferred | −13 % (−27 to +3) | −27 % (−38 to −15) | −37 % (−48 to −25) |
| `model`: known rating function, noise and population | −70 % (−75 to −64) | −69 % (−74 to −62) | −75 % (−80 to −69) |

Use `transfer` if earlier people have rated both goals and their best settings
correlate. `model` shows how much a policy trained on a population could gain. No
real session offers its knowledge. With a rating function that is narrower or wider
than it assumes (`--width 0.25` or `0.5` instead of 0.35), it still needed 48 % and
60 % fewer trials than a restart (intervals 39 to 57 % and 50 to 68 %).

---

## Citation

Cite the method papers, not this repository alone. The authors' stated
preference is that the primary citation is the computational paper:

```bibtex
@article{kim2025dbo,
  author  = {Kim, GilHwan and Chishty, Haider Ali and Sergi, Fabrizio},
  title   = {Using dynamic {Bayesian} optimization to induce desired effects in
             the presence of motor learning: a simulation study},
  journal = {Computer Methods in Biomechanics and Biomedical Engineering},
  year    = {2025},
  doi     = {10.1080/10255842.2025.2595150}
}

@article{kim2026validation,
  author  = {Kim, GilHwan and Sergi, Fabrizio},
  title   = {Validation of Dynamic {Bayesian} Optimization for a Non-Stationary
             Human-in-the-Loop Optimization Problem},
  journal = {IEEE Robotics and Automation Letters},
  volume  = {11}, number = {5}, pages = {5733--5740}, year = {2026},
  doi     = {10.1109/LRA.2026.3665072}
}
```

## Licence and provenance

BSD 3-Clause. This is an independent implementation written from the published
method; it contains no MathWorks code. That distinction matters, because the
reference implementation is a patched copy of a proprietary MATLAB toolbox file
and cannot be redistributed. [PROVENANCE.md](PROVENANCE.md) sets out exactly
what is derived from what, and why this repository is safe to publish.
