"""Tests for context variables.

A context variable is measured before each trial and changes the cost, and the
optimiser does not choose it. Three things are tested: an optimiser without
context variables is unchanged, the model and the search treat the context as
documented, and a run with context survives a save and a resume.
"""

from __future__ import annotations

import json
import struct

import pytest
import torch
from gpytorch.kernels import MaternKernel, RBFKernel

from dbo_torch import (
    DBOConfig,
    DBOModelConfig,
    DynamicBO,
    DynamicMOBO,
    MODBOConfig,
    as_stationary,
)
from dbo_torch.kernels import TemporalDecayKernel
from dbo_torch.model import (
    _lengthscale_kernels,
    _total_log_likelihood,
    build_model,
    fit_model,
    get_alpha,
    posterior_mean_std,
)

BOUNDS = [(0.0, 1.0)]
CONTEXT_BOUNDS = [(0.0, 1.0)]
LOW, HIGH = [0.2], [0.8]
N = 20


@pytest.fixture(autouse=True)
def _double_precision():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def fast_config(**overrides) -> DBOConfig:
    """Small acquisition budget, so the suite stays quick."""
    defaults = dict(num_seed_points=3, seed=0, num_restarts=2, raw_samples=32)
    defaults.update(overrides)
    return DBOConfig(**defaults)


def make_optimizer(**overrides) -> DynamicBO:
    return DynamicBO(bounds=BOUNDS, config=fast_config(**overrides), context_bounds=CONTEXT_BOUNDS)


def context_at(iteration: int) -> list[float]:
    """The context alternates between a low and a high value."""
    return LOW if iteration % 2 else HIGH


def cost(x: list[float], context: list[float]) -> float:
    """The best input equals the context value."""
    return (x[0] - context[0]) ** 2


def run(opt: DynamicBO, n: int, noise: float = 0.02, seed: int = 0) -> DynamicBO:
    gen = torch.Generator().manual_seed(seed)
    for _ in range(n):
        context = context_at(opt.next_iteration)
        x = opt.suggest(context=context)
        y = cost(x, context) + noise * float(torch.randn(1, generator=gen))
        opt.observe(x, y, context=context)
    return opt


@pytest.fixture(scope="module")
def context_run() -> DynamicBO:
    """One completed run on the context-dependent cost, shared by read-only tests."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        opt = run(make_optimizer(), N)
    finally:
        torch.set_default_dtype(previous)
    return opt


# -- without context variables nothing changes --------------------------


def test_an_optimiser_without_context_bounds_has_no_context():
    opt = DynamicBO(bounds=BOUNDS, config=fast_config())
    assert opt.context_dim == 0

    for _ in range(4):
        x = opt.suggest()
        observation = opt.observe(x, cost(x, LOW))
    assert observation.context is None
    assert "context" not in observation.as_dict()

    opt.suggest()
    assert "context" not in opt._pending
    # Signal variance times temporal decay: there is no context factor.
    assert len(opt._model.covar_module.kernels) == 2


def test_save_layout_without_context_is_unchanged(tmp_path):
    """Files written by an optimiser without context variables keep the layout
    they had before context variables existed, key for key."""
    opt = DynamicBO(bounds=BOUNDS, config=fast_config())
    for _ in range(4):
        x = opt.suggest()
        opt.observe(x, cost(x, LOW))
    opt.suggest()

    payload = json.loads(opt.save(tmp_path / "run.json").read_text(encoding="utf-8"))
    assert list(payload) == [
        "format",
        "kind",
        "versions",
        "bounds",
        "alpha",
        "config",
        "observations",
        "pending",
        "rng_state",
    ]
    assert payload["format"] == 2
    assert list(payload["observations"][0]) == [
        "iteration",
        "x",
        "y",
        "time",
        "is_validation",
        "predicted_y",
        "predicted_sd",
    ]
    assert list(payload["pending"]) == ["x", "is_validation", "predicted_y", "predicted_sd"]


def test_context_is_refused_without_context_bounds():
    opt = DynamicBO(bounds=BOUNDS, config=fast_config())
    with pytest.raises(ValueError, match="no context variables"):
        opt.suggest(context=LOW)
    with pytest.raises(ValueError, match="no context variables"):
        opt.suggest_validation(context=LOW)
    with pytest.raises(ValueError, match="no context variables"):
        opt.observe([0.5], 1.0, context=LOW)


# -- reduction to the context-free model --------------------------------


def constant_context_data(n: int = 12, value: float = 0.3):
    """Drifting data without a context column, and with one that never varies."""
    gen = torch.Generator().manual_seed(0)
    t = torch.arange(1.0, n + 1).unsqueeze(-1)
    u = torch.rand(n, 1, generator=gen)
    y = (u - 0.8 * (1.0 - (t - 1) / (n - 1))).abs() + 0.02 * torch.randn(n, 1, generator=gen)
    plain = torch.cat([u, t], dim=-1)
    with_context = torch.cat([u, torch.full_like(u, value), t], dim=-1)
    return plain, with_context, y


PLAIN_BOUNDS = torch.tensor([[0.0], [1.0]])
WITH_CONTEXT_BOUNDS = torch.tensor([[0.0, 0.0], [1.0, 1.0]])


def test_constant_context_gives_the_context_free_posterior():
    """A context that never varies carries no information: k_c is one for every
    pair of observations. With equal hyperparameters the model then has to
    predict exactly what the context-free model predicts."""
    X, X_context, Y = constant_context_data()
    plain = fit_model(build_model(X, Y, bounds=PLAIN_BOUNDS))
    ctx = build_model(X_context, Y, bounds=WITH_CONTEXT_BOUNDS, context_dim=1)

    # Same hyperparameters. The context lengthscale keeps its starting value.
    scale, temporal = plain.covar_module.kernels
    ctx_scale, _, ctx_temporal = ctx.covar_module.kernels
    with torch.no_grad():
        ctx_scale.raw_outputscale.copy_(scale.raw_outputscale)
        ctx_scale.base_kernel.raw_lengthscale.copy_(scale.base_kernel.raw_lengthscale)
        ctx_temporal.raw_alpha.copy_(temporal.raw_alpha)
        ctx.likelihood.noise_covar.raw_noise.copy_(plain.likelihood.noise_covar.raw_noise)
        ctx.mean_module.raw_constant.copy_(plain.mean_module.raw_constant)
    assert get_alpha(ctx) == get_alpha(plain)
    assert ctx.likelihood.noise.item() == plain.likelihood.noise.item()

    grid = torch.linspace(0.0, 1.0, 21).unsqueeze(-1)
    now = torch.full_like(grid, 13.0)
    mean, sd = posterior_mean_std(plain, torch.cat([grid, now], dim=-1))
    mean_ctx, sd_ctx = posterior_mean_std(
        ctx, torch.cat([grid, torch.full_like(grid, 0.3), now], dim=-1)
    )

    torch.testing.assert_close(mean_ctx, mean, rtol=0.0, atol=1e-9)
    torch.testing.assert_close(sd_ctx, sd, rtol=0.0, atol=1e-9)


def test_constant_context_fits_to_the_context_free_likelihood():
    """Under a constant context both models have the same likelihood surface,
    so both fits have to reach the same maximum."""
    X, X_context, Y = constant_context_data()
    starts = DBOModelConfig().lengthscale_starts
    plain = fit_model(build_model(X, Y, bounds=PLAIN_BOUNDS), lengthscale_starts=starts)
    ctx = fit_model(
        build_model(X_context, Y, bounds=WITH_CONTEXT_BOUNDS, context_dim=1),
        lengthscale_starts=starts,
    )
    assert _total_log_likelihood(ctx) == pytest.approx(_total_log_likelihood(plain), abs=1e-4)


# -- the model ----------------------------------------------------------


def two_context_data(n: int = 8):
    """One control parameter, two context variables, time."""
    gen = torch.Generator().manual_seed(1)
    u = torch.rand(n, 1, generator=gen)
    c = torch.rand(n, 2, generator=gen) * torch.tensor([10.0, 2.0])
    t = torch.arange(1.0, n + 1).unsqueeze(-1)
    y = (u - c[:, :1] / 10.0).abs() + 0.1 * c[:, 1:]
    return torch.cat([u, c, t], dim=-1), y


TWO_CONTEXT_BOUNDS = torch.tensor([[0.0, 0.0, 0.0], [1.0, 10.0, 2.0]])


def test_covariance_is_the_product_of_control_context_and_time_factors():
    X, Y = two_context_data(n=5)
    config = DBOModelConfig(normalize_inputs=False, standardize_outcome=False)
    model = build_model(X, Y, config, context_dim=2)

    scale, context, temporal = model.covar_module.kernels
    scale.outputscale = 1.7
    scale.base_kernel.lengthscale = 0.6
    context.lengthscale = torch.tensor([[4.0, 0.9]])
    temporal.alpha = 0.9

    u, c, t = X[:, :1], X[:, 1:3], X[:, 3]
    k_u = torch.exp(-0.5 * ((u - u.T) / 0.6) ** 2)
    scaled = (c.unsqueeze(1) - c.unsqueeze(0)) / torch.tensor([4.0, 0.9])
    k_c = torch.exp(-0.5 * scaled.pow(2).sum(dim=-1))
    k_t = 0.9 ** (t.unsqueeze(1) - t.unsqueeze(0)).abs()

    K = model.covar_module(X, X).to_dense().detach()
    torch.testing.assert_close(K, 1.7 * k_u * k_c * k_t, rtol=0.0, atol=1e-12)


def test_context_factor_has_one_lengthscale_per_context_variable():
    X, Y = two_context_data()
    scale, context, temporal = build_model(X, Y, context_dim=2).covar_module.kernels

    assert scale.base_kernel.lengthscale.shape[-1] == 1
    assert scale.base_kernel.active_dims.tolist() == [0]
    assert context.lengthscale.shape[-1] == 2
    assert context.active_dims.tolist() == [1, 2]
    assert isinstance(temporal, TemporalDecayKernel)
    assert temporal.active_dims.tolist() == [3]


def test_context_is_normalised_against_its_bounds_and_time_is_not():
    X, Y = two_context_data()
    transform = build_model(X, Y, bounds=TWO_CONTEXT_BOUNDS, context_dim=2).input_transform

    probe = torch.tensor([[0.5, 5.0, 0.5, 6.0]])
    torch.testing.assert_close(transform(probe), torch.tensor([[0.5, 0.5, 0.25, 6.0]]))


@pytest.mark.parametrize(("name", "kind"), [("rbf", RBFKernel), ("matern52", MaternKernel)])
def test_context_factor_uses_the_spatial_kernel_family(name, kind):
    X, Y = two_context_data()
    model = build_model(X, Y, DBOModelConfig(spatial_kernel=name), context_dim=2)
    scale, context, _ = model.covar_module.kernels
    assert isinstance(scale.base_kernel, kind)
    assert isinstance(context, kind)


def test_stationary_model_keeps_the_context_factor():
    X, Y = two_context_data()
    model = build_model(X, Y, DBOModelConfig(stationary=True), context_dim=2)
    scale, context = model.covar_module.kernels
    assert context.active_dims.tolist() == [1, 2]
    assert get_alpha(model) == 1.0


def test_reference_init_sets_context_lengthscales_to_half_the_range():
    X, Y = two_context_data()

    raw = build_model(
        X, Y, DBOModelConfig.matlab_compatible(), bounds=TWO_CONTEXT_BOUNDS, context_dim=2
    )
    scale, context, _ = raw.covar_module.kernels
    assert scale.base_kernel.lengthscale.reshape(-1).tolist() == pytest.approx([0.5])
    assert context.lengthscale.reshape(-1).tolist() == pytest.approx([5.0, 1.0])

    normalised = build_model(
        X, Y, DBOModelConfig(reference_init=True), bounds=TWO_CONTEXT_BOUNDS, context_dim=2
    )
    assert normalised.covar_module.kernels[1].lengthscale.reshape(-1).tolist() == pytest.approx(
        [0.5, 0.5]
    )


def test_lengthscale_starts_scale_the_context_lengthscales(monkeypatch):
    import dbo_torch.model as model_module

    monkeypatch.setattr(model_module, "_fit_once", lambda model, *args: model)

    X, Y = two_context_data()
    model = build_model(X, Y, context_dim=2)
    before = [kernel.lengthscale.detach().clone() for kernel in _lengthscale_kernels(model)]
    assert len(before) == 2

    fit_model(model, lengthscale_starts=(0.25,))
    for kernel, start in zip(_lengthscale_kernels(model), before, strict=True):
        torch.testing.assert_close(kernel.lengthscale.detach(), 0.25 * start)


# Observations from a simulated journey: cue intensity, last symptom rating on
# an integer 0-10 scale, road amplitude in m/s^2, and change in cost. The rating
# takes five distinct values in 25 trials, and maximum likelihood wants a
# rating lengthscale below 2.5 % of the scale.
JOURNEY = [
    (0.2566, 0.0, 1.4, 2.0),
    (0.7178, 2.0, 1.365, -2.0),
    (0.2007, 0.0, 1.312, 3.0),
    (0.9406, 3.0, 1.394, 0.417),
    (0.5786, 3.0, 1.343, 1.144),
    (0.9412, 4.0, 1.304, -0.667),
    (0.7333, 3.0, 1.021, 1.2),
    (1.0, 4.0, 0.991, -0.984),
    (1.0, 3.0, 0.8, 0.38),
    (0.0, 3.0, 0.82, 1.424),
    (0.0, 4.0, 0.8, -1.0),
    (1.0, 3.0, 0.8, 0.409),
    (1.0, 3.0, 0.8, 0.181),
    (1.0, 3.0, 0.8, 0.528),
    (1.0, 3.0, 0.8, 0.419),
    (1.0, 3.0, 0.961, 0.482),
    (0.3065, 3.0, 1.482, 1.125),
    (0.0, 4.0, 1.434, -0.508),
    (1.0, 3.0, 1.7, 2.111),
    (0.9925, 5.0, 1.634, -0.884),
    (1.0, 4.0, 1.698, 1.042),
    (0.0, 5.0, 1.754, 0.183),
    (1.0, 5.0, 1.785, 1.032),
    (0.0, 6.0, 1.915, 0.0),
    (1.0, 6.0, 1.804, -0.563),
]
JOURNEY_CONTEXT_BOUNDS = [(0.0, 10.0), (0.0, 2.0)]


def test_context_lengthscales_are_bounded_below():
    """The floor is 2.5 % of each variable's range, in the units the kernel
    sees: the unit cube with normalisation, the raw range without."""
    X, Y = two_context_data()

    normalised = build_model(X, Y, bounds=TWO_CONTEXT_BOUNDS, context_dim=2)
    floor = normalised.covar_module.kernels[1].raw_lengthscale_constraint.lower_bound
    assert floor.tolist() == pytest.approx([0.025, 0.025])

    raw = build_model(
        X, Y, DBOModelConfig.matlab_compatible(), bounds=TWO_CONTEXT_BOUNDS, context_dim=2
    )
    floor = raw.covar_module.kernels[1].raw_lengthscale_constraint.lower_bound
    assert floor.tolist() == pytest.approx([0.25, 0.05])

    # The control parameters keep their unbounded positive lengthscale.
    spatial = normalised.covar_module.kernels[0].base_kernel
    assert spatial.raw_lengthscale_constraint.lower_bound.item() == 0.0


def test_fit_keeps_an_integer_valued_context_above_the_floor():
    """Without the floor this fit puts the rating lengthscale below 2.5 % of
    the scale, and on some journeys near zero. At that point the scaled inputs
    are so large that their squared distances lose all precision, the
    covariance turns indefinite, and the next suggestion fails."""
    X = torch.tensor([[x, r, a, float(i + 1)] for i, (x, r, a, _) in enumerate(JOURNEY)])
    Y = torch.tensor([[y] for *_, y in JOURNEY])
    model = fit_model(
        build_model(X, Y, bounds=TWO_CONTEXT_BOUNDS, context_dim=2),
        lengthscale_starts=DBOModelConfig().lengthscale_starts,
    )

    scale, context, _ = model.covar_module.kernels
    assert torch.all(context.lengthscale >= 0.025)

    with torch.no_grad():
        K = model.covar_module(model.input_transform(X)).to_dense() / scale.outputscale
    eigenvalues = torch.linalg.eigvalsh(K)
    assert eigenvalues.min() > -1e-9


def test_suggestion_survives_an_integer_valued_context():
    opt = DynamicBO(
        bounds=BOUNDS,
        config=fast_config(seed=13),
        context_bounds=JOURNEY_CONTEXT_BOUNDS,
    )
    for x, rating, amplitude, y in JOURNEY:
        opt.observe([x], y, context=[rating, amplitude])

    x = opt.suggest(context=[6.0, 1.8])
    assert 0.0 <= x[0] <= 1.0
    assert opt._pending["predicted_sd"] > 0.0


def test_scaled_starts_stay_inside_the_context_floor(monkeypatch):
    """A carried-over lengthscale near the floor, scaled down for a restart,
    must land just inside the bound instead of outside it."""
    import dbo_torch.model as model_module

    monkeypatch.setattr(model_module, "_fit_once", lambda model, *args: model)

    X, Y = two_context_data()
    model = build_model(X, Y, bounds=TWO_CONTEXT_BOUNDS, context_dim=2)
    context = model.covar_module.kernels[1]
    context.lengthscale = torch.tensor([[0.03, 0.6]])

    fit_model(model, lengthscale_starts=(0.5,))
    assert context.lengthscale.reshape(-1).tolist() == pytest.approx([0.025 * 1.01, 0.3])


def test_fitted_context_model_predicts_a_context_dependent_optimum():
    """Model-level statement of what the context factor is for: after fitting,
    the input predicted to be best moves with the context."""
    gen = torch.Generator().manual_seed(2)
    n = 30
    u = torch.rand(n, 1, generator=gen)
    c = torch.rand(n, 1, generator=gen)
    t = torch.arange(1.0, n + 1).unsqueeze(-1)
    y = (u - c) ** 2 + 0.01 * torch.randn(n, 1, generator=gen)
    model = fit_model(
        build_model(torch.cat([u, c, t], dim=-1), y, bounds=WITH_CONTEXT_BOUNDS, context_dim=1),
        lengthscale_starts=DBOModelConfig().lengthscale_starts,
    )

    grid = torch.linspace(0.0, 1.0, 101).unsqueeze(-1)
    now = torch.full_like(grid, float(n))
    best = {}
    for value in (0.2, 0.8):
        probe = torch.cat([grid, torch.full_like(grid, value), now], dim=-1)
        mean, _ = posterior_mean_std(model, probe)
        best[value] = grid[int(torch.argmin(mean)), 0].item()

    assert best[0.2] == pytest.approx(0.2, abs=0.1)
    assert best[0.8] == pytest.approx(0.8, abs=0.1)


def test_build_model_checks_the_context_layout():
    X, Y = two_context_data()

    with pytest.raises(ValueError, match="context_dim must not be negative"):
        build_model(X, Y, context_dim=-1)
    with pytest.raises(ValueError, match="at least 4 columns"):
        build_model(X[:, :3], Y, context_dim=2)
    with pytest.raises(ValueError, match=r"bounds must have shape \(2, 3\)"):
        build_model(X, Y, bounds=PLAIN_BOUNDS, context_dim=2)


# -- construction and validation ----------------------------------------


def test_rejects_inverted_context_bounds():
    with pytest.raises(ValueError, match="context bound must have hi > lo"):
        DynamicBO(bounds=BOUNDS, context_bounds=[(1.0, 0.0)])


def test_context_is_required_once_declared():
    opt = make_optimizer()
    for ask in (opt.suggest, opt.suggest_validation):
        with pytest.raises(ValueError, match="Expected 1 context values, got 0"):
            ask()
    with pytest.raises(ValueError, match="Expected 1 context values, got 2"):
        opt.suggest(context=[0.1, 0.2])
    with pytest.raises(ValueError, match="finite"):
        opt.suggest(context=[float("nan")])
    with pytest.raises(ValueError, match="Expected 1 context values, got 0"):
        opt.observe([0.5], 1.0)
    # run() has no context to pass, so it fails on its first suggestion.
    with pytest.raises(ValueError, match="Expected 1 context values, got 0"):
        opt.run(lambda x: 0.0, 2)
    assert opt.num_observations == 0


def test_context_accepts_any_sequence_of_numbers():
    opt = make_optimizer()
    x = opt.suggest(context=torch.tensor([0.2]))
    observation = opt.observe(x, 0.1, context=(0.2,))

    assert observation.context == pytest.approx([0.2])
    assert isinstance(observation.context, list)
    json.dumps(opt.history())


def test_a_rejected_call_does_not_advance_the_random_stream():
    """A call with a bad context fails before the optimiser draws from its
    generator, so the corrected call returns what a clean first call returns."""
    clean, corrected = make_optimizer(), make_optimizer()
    with pytest.raises(ValueError):
        corrected.suggest()
    assert corrected.suggest(context=LOW) == clean.suggest(context=LOW)


# -- behaviour ----------------------------------------------------------


def test_best_input_follows_the_context(context_run):
    """The cost is (x - c)^2. One optimiser has to name a low input for the low
    context and a high input for the high context. An optimiser without
    context variables names the same input for both."""
    low = context_run.suggest_validation(context=LOW)[0]
    high = context_run.suggest_validation(context=HIGH)[0]

    assert high - low > 0.3
    assert low == pytest.approx(LOW[0], abs=0.25)
    assert high == pytest.approx(HIGH[0], abs=0.25)


def test_acquisition_follows_the_context(context_run):
    """Late in the run the inputs tried under the high context sit above those
    tried under the low context."""
    late = context_run.observations[-8:]
    low = [o.x[0] for o in late if o.context == LOW]
    high = [o.x[0] for o in late if o.context == HIGH]
    assert sum(high) / len(high) - sum(low) / len(low) > 0.15


def test_observations_record_their_context(context_run):
    for observation in context_run.observations[:4]:
        assert observation.context == context_at(observation.iteration)
    assert context_run.history()[0]["context"] == context_at(1)
    json.dumps(context_run.history())


def test_visited_inputs_are_rescored_in_the_given_context(context_run):
    probe = context_run._visited_at(21.0, context=[0.65])

    assert probe.shape == (N, 3)
    assert probe[:, 0].tolist() == [o.x[0] for o in context_run.observations]
    assert set(probe[:, 1].tolist()) == {0.65}
    assert set(probe[:, 2].tolist()) == {21.0}


def test_repr_reports_the_context_dimension(context_run):
    assert "context_dim=1" in repr(context_run)
    assert "context_dim" not in repr(DynamicBO(bounds=BOUNDS))


def test_context_is_pinned_during_the_acquisition_search(monkeypatch):
    import dbo_torch._base as base_module

    real = base_module.optimize_acqf
    searches = []

    def spy(*args, **kwargs):
        searches.append((dict(kwargs["fixed_features"]), kwargs["bounds"].clone()))
        return real(*args, **kwargs)

    monkeypatch.setattr(base_module, "optimize_acqf", spy)

    opt = run(make_optimizer(), 4)
    searches.clear()
    x = opt.suggest(context=[0.35])

    assert 0.0 <= x[0] <= 1.0
    assert searches
    for fixed, bounds in searches:
        # Column 0 is searched; the context (1) and time (2) are held.
        assert fixed == {1: 0.35, 2: opt._acquisition_time()}
        assert bounds[:, 0].tolist() == [0.0, 1.0]
        assert bounds[:, 1].tolist() == [0.35, 0.35]


def test_context_outside_its_bounds_is_accepted():
    """The bounds scale the context for fitting. A measured value outside them
    must never stop a running study."""
    opt = run(make_optimizer(), 4)

    x = opt.suggest(context=[1.4])
    assert 0.0 <= x[0] <= 1.0
    opt.observe(x, 0.3, context=[1.4])

    x = opt.suggest(context=[-0.2])
    assert 0.0 <= x[0] <= 1.0


def test_prediction_is_attached_only_when_the_context_matches():
    """A prediction is made for an input in a context. Observing that input
    under another context must not inherit it."""
    opt = run(make_optimizer(), 5)

    x = opt.suggest(context=LOW)
    mismatched = opt.observe(x, 0.1, context=HIGH)
    assert mismatched.predicted_y is None

    x = opt.suggest(context=LOW)
    matched = opt.observe(x, 0.1, context=LOW)
    assert matched.predicted_y is not None


def test_float32_roundtrip_of_the_context_still_matches_pending():
    opt = run(make_optimizer(), 5)

    context = [0.1 + 0.2]
    narrowed = [struct.unpack("<f", struct.pack("<f", v))[0] for v in context]
    assert narrowed != context

    x = opt.suggest(context=context)
    assert opt.observe(x, 0.1, context=narrowed).predicted_y is not None


def test_prediction_refers_to_the_suggested_context():
    opt = run(make_optimizer(), 6)

    x = opt.suggest(context=HIGH)
    point = torch.tensor([[*x, *HIGH, float(opt.next_iteration)]])
    mean, sd = posterior_mean_std(opt._model, point)

    assert opt._pending["context"] == HIGH
    assert opt._pending["predicted_y"] == pytest.approx(mean.item())
    assert opt._pending["predicted_sd"] == pytest.approx(sd.item())


def test_validation_iterations_are_scheduled_with_context():
    opt = run(make_optimizer(validation_every=4), 8)

    validations = [o for o in opt.observations if o.is_validation]
    assert [o.iteration for o in validations] == [4, 8]
    assert all(o.predicted_y is not None for o in validations)


def test_continuous_validation_search_holds_the_context():
    opt = run(make_optimizer(validation_visited_only=False), 6)
    x = opt.suggest_validation(context=LOW)
    assert len(x) == 1
    assert 0.0 <= x[0] <= 1.0


def test_stationary_baseline_keeps_the_context():
    opt = DynamicBO(
        bounds=BOUNDS, config=as_stationary(fast_config()), context_bounds=CONTEXT_BOUNDS
    )
    run(opt, 5)
    opt.suggest(context=LOW)

    assert opt.alpha == 1.0
    assert len(opt._model.covar_module.kernels) == 2  # signal variance times context


def test_two_context_variables_on_their_own_ranges():
    opt = DynamicBO(bounds=BOUNDS, config=fast_config(), context_bounds=[(0.0, 10.0), (0.0, 2.0)])
    for i in range(6):
        context = [2.5 * (i % 4), 0.5 + 0.5 * (i % 3)]
        x = opt.suggest(context=context)
        opt.observe(x, (x[0] - context[0] / 10.0) ** 2 + 0.1 * context[1], context=context)
    opt.suggest(context=[5.0, 1.0])

    model = opt._model
    assert model.covar_module.kernels[1].lengthscale.shape[-1] == 2
    probe = torch.tensor([[0.5, 5.0, 0.5, 7.0]])
    torch.testing.assert_close(model.input_transform(probe), torch.tensor([[0.5, 0.5, 0.25, 7.0]]))


# -- save and resume ----------------------------------------------------


def test_save_records_the_context(tmp_path):
    opt = run(make_optimizer(), 4)
    opt.suggest(context=LOW)

    payload = json.loads(opt.save(tmp_path / "run.json").read_text(encoding="utf-8"))
    assert payload["format"] == 2
    assert payload["bounds"] == [[0.0, 1.0]]
    assert payload["context_bounds"] == [[0.0, 1.0]]
    assert [o["context"] for o in payload["observations"]] == [context_at(i) for i in (1, 2, 3, 4)]
    assert payload["pending"]["context"] == LOW


def test_resumed_context_run_continues_exactly(tmp_path):
    """A resumed run has to restore the context variables, the context of every
    observation and the context of an outstanding suggestion."""
    a = run(make_optimizer(validation_every=4), 6, noise=0.0)
    context = context_at(a.next_iteration)
    outstanding = a.suggest(context=context)

    b = DynamicBO.load(a.save(tmp_path / "run.json"))
    assert b.context_dim == 1
    assert torch.equal(b.context_bounds, a.context_bounds)
    assert b.history() == a.history()
    assert b.config == a.config

    for opt in (a, b):
        opt.observe(outstanding, cost(outstanding, context), context=context)
    assert b.observations[-1] == a.observations[-1]
    assert b.observations[-1].predicted_y is not None

    for _ in range(3):
        context = context_at(a.next_iteration)
        xa, xb = a.suggest(context=context), b.suggest(context=context)
        assert xb == pytest.approx(xa, abs=1e-9)
        a.observe(xa, cost(xa, context), context=context)
        b.observe(xb, cost(xb, context), context=context)
    assert b.alpha == pytest.approx(a.alpha)


# -- multi-objective ----------------------------------------------------

REF_POINT = [2.0, 2.0]


def make_mo_optimizer(**overrides) -> DynamicMOBO:
    defaults = dict(num_seed_points=3, seed=0, num_restarts=2, raw_samples=32, mc_samples=16)
    defaults.update(overrides)
    return DynamicMOBO(
        bounds=BOUNDS,
        ref_point=REF_POINT,
        config=MODBOConfig(**defaults),
        context_bounds=CONTEXT_BOUNDS,
    )


def mo_cost(x: list[float], context: list[float]) -> list[float]:
    """Two costs whose trade-off region lies between c and 1 - c."""
    return [(x[0] - context[0]) ** 2, (x[0] - (1.0 - context[0])) ** 2]


def run_mo(opt: DynamicMOBO, n: int) -> DynamicMOBO:
    for _ in range(n):
        context = context_at(opt.next_iteration)
        x = opt.suggest(context=context)
        opt.observe(x, mo_cost(x, context), context=context)
    return opt


@pytest.fixture(scope="module")
def mo_context_run() -> DynamicMOBO:
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        opt = run_mo(make_mo_optimizer(), 6)
    finally:
        torch.set_default_dtype(previous)
    return opt


def test_multi_objective_context_is_required_once_declared():
    opt = make_mo_optimizer()
    for ask in (opt.suggest, opt.suggest_validation):
        with pytest.raises(ValueError, match="Expected 1 context values, got 0"):
            ask()
    with pytest.raises(ValueError, match="Expected 1 context values, got 0"):
        opt.observe([0.5], [1.0, 1.0])

    plain = DynamicMOBO(bounds=BOUNDS, ref_point=REF_POINT)
    with pytest.raises(ValueError, match="no context variables"):
        plain.suggest(context=LOW)


def test_multi_objective_models_carry_the_context_factor(mo_context_run):
    assert all(o.context == context_at(o.iteration) for o in mo_context_run.observations)
    assert all(len(model.covar_module.kernels) == 3 for model in mo_context_run._models)
    assert "context_dim=1" in repr(mo_context_run)


def test_multi_objective_baseline_is_rescored_in_the_given_context(monkeypatch):
    import dbo_torch.mo_optimizer as mo_module

    real = mo_module.qLogNoisyExpectedHypervolumeImprovement
    baselines = []

    def spy(*args, **kwargs):
        baselines.append(kwargs["X_baseline"].clone())
        return real(*args, **kwargs)

    monkeypatch.setattr(mo_module, "qLogNoisyExpectedHypervolumeImprovement", spy)

    opt = run_mo(make_mo_optimizer(), 4)
    x = opt.suggest(context=[0.35])

    assert set(baselines[-1][:, 1].tolist()) == {0.35}
    observation = opt.observe(x, mo_cost(x, [0.35]), context=[0.35])
    assert observation.context == [0.35]
    assert len(observation.predicted_y) == 2


def test_current_time_front_needs_the_context(mo_context_run):
    assert mo_context_run.pareto_front()  # the raw front takes no context
    with pytest.raises(ValueError, match="Expected 1 context values, got 0"):
        mo_context_run.pareto_front(at_current_time=True)

    front = mo_context_run.pareto_front(at_current_time=True, context=LOW)
    assert front
    assert all(len(entry["y"]) == 2 for entry in front)


def test_resumed_multi_objective_context_run_continues_exactly(tmp_path):
    a = run_mo(make_mo_optimizer(validation_every=4), 5)

    b = DynamicMOBO.load(a.save(tmp_path / "run.json"))
    assert torch.equal(b.context_bounds, a.context_bounds)
    assert b.history() == a.history()

    for _ in range(2):
        context = context_at(a.next_iteration)
        xa, xb = a.suggest(context=context), b.suggest(context=context)
        assert xb == pytest.approx(xa, abs=1e-9)
        a.observe(xa, mo_cost(xa, context), context=context)
        b.observe(xb, mo_cost(xb, context), context=context)
