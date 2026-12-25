"""Machinery shared by the single- and multi-objective optimisers.

Everything here is independent of how many objectives there are: the domain,
the context variables, the seeding schedule, validation scheduling, the record
of what was suggested (so a prediction is only ever attached to the input it
was made for), random-number isolation, the refit/carry-over model lifecycle,
and saving and resuming a run. It lives in one place deliberately: fixes made
to one optimiser previously failed to reach the other.
"""

from __future__ import annotations

import base64
import json
import math
import os
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from importlib import metadata
from pathlib import Path

import torch
from botorch.exceptions.warnings import BadInitialCandidatesWarning
from botorch.optim import optimize_acqf
from torch import Tensor

from .model import DBOModelConfig, build_model, fit_model

# Tolerance for matching an observed input to the one that was suggested.
# Absorbs a float32 round trip through Unity.
_MATCH_RTOL = 1e-5
_MATCH_ATOL = 1e-8

_SAVE_FORMAT = 2


class DynamicOptimizerBase:
    """Ask/tell machinery shared by :class:`~dbo_torch.DynamicBO` and
    :class:`~dbo_torch.DynamicMOBO`. Not meant to be used directly."""

    #: Observation record type and config type, set by each subclass.
    _observation_type: type
    _config_type: type

    def __init__(
        self,
        bounds: Sequence[tuple[float, float]],
        config,
        context_bounds: Sequence[tuple[float, float]] | None = None,
    ) -> None:
        self.config = config
        self._tkwargs = {"dtype": config.dtype, "device": config.device}

        self.bounds = self._bounds_tensor(bounds, "bound")
        self.dim = self.bounds.size(-1)

        #: Expected range of each context variable, ``(2, m)``. ``m = 0``
        #: without context variables. The range scales the context to the unit
        #: cube for fitting. Values outside it are accepted.
        self.context_bounds = self._bounds_tensor(context_bounds or [], "context bound")
        self.context_dim = self.context_bounds.size(-1)

        if config.seed_points is not None:
            for p in config.seed_points:
                if len(p) != self.dim:
                    raise ValueError(f"Each seed point needs {self.dim} values, got {len(p)}: {p}")
                if not all(map(math.isfinite, p)):
                    raise ValueError(f"Seed point values must be finite, got {p}")

        # A private generator: the optimiser never reseeds or consumes torch's
        # global one. See _isolated_rng.
        self._generator = torch.Generator()
        if config.seed is not None:
            self._generator.manual_seed(config.seed)
        else:
            self._generator.seed()

        self.observations: list = []
        self._pending: dict | None = None
        self._model_stale = True
        # Earliest value of the current time, set by advance_time.
        self._clock = 0.0

    def _bounds_tensor(self, bounds: Sequence[tuple[float, float]], what: str) -> Tensor:
        """Lower and upper limits as a ``(2, k)`` tensor, finite and with ``hi > lo``."""
        bounds_t = torch.tensor(
            [[lo for lo, _ in bounds], [hi for _, hi in bounds]], **self._tkwargs
        )
        if not torch.all(bounds_t[1] > bounds_t[0]):
            raise ValueError(f"Each {what} must have hi > lo; got {list(bounds)}")
        if not torch.all(torch.isfinite(bounds_t)):
            raise ValueError(f"Each {what} must be finite; got {list(bounds)}")
        return bounds_t

    # -- state ----------------------------------------------------------

    @property
    def num_observations(self) -> int:
        return len(self.observations)

    @property
    def next_iteration(self) -> int:
        """1-based index of the iteration that :meth:`suggest` will produce."""
        return self.num_observations + 1

    @property
    def _seed_budget(self) -> int:
        seeds = self.config.seed_points
        return len(seeds) if seeds is not None else self.config.num_seed_points

    def _seeds_used(self) -> int:
        """Seed points consumed so far.

        Counted from non-validation observations rather than a cursor, so
        repeated :meth:`suggest` calls without an intervening observe stay
        idempotent, and a validation iteration can never displace a seed.
        """
        return sum(1 for o in self.observations if not o.is_validation)

    def is_validation_iteration(self, iteration: int | None = None) -> bool:
        every = self.config.validation_every
        if every is None:
            return False
        # No validation while the seed budget is unspent: with no model there
        # is no best estimate worth testing, and scheduling one would silently
        # skip a seed point.
        if self._seeds_used() < self._seed_budget:
            return False
        it = self.next_iteration if iteration is None else iteration
        return it % every == 0

    def _current_time(self) -> float:
        """The latest time stamp, or a later time set by :meth:`advance_time`.

        An observation entered late does not move it back.
        """
        return max([self._clock, *(float(o.time) for o in self.observations)])

    def advance_time(self, amount: float) -> None:
        """Let ``amount`` units of time pass without an observation.

        For a change that is known before it is measured: a break between
        sessions, or a participant who announces a new goal. From the next
        suggestion on, earlier observations are discounted by an extra
        ``alpha ** amount``. They are kept, and alpha is still fitted, so this
        is weaker than starting a new optimiser. It has no effect on a
        stationary model.

        A pending suggestion is dropped, because it was made for the earlier
        time.
        """
        amount = float(amount)
        if not math.isfinite(amount) or amount < 0:
            raise ValueError(f"amount must be finite and not negative, got {amount}")
        self._clock = self._current_time() + amount
        self._pending = None

    def _acquisition_time(self) -> float:
        """Time at which candidates are scored; see ``acquisition_time_offset``."""
        return self._current_time() + self.config.acquisition_time_offset

    def _evaluation_time(self) -> float:
        """Time at which the next suggestion is expected to be measured.

        Predictions recorded for a suggestion are made here, whatever
        ``acquisition_time_offset`` says about where candidates are scored:
        a prediction is only comparable with the measurement if both refer to
        the same moment. On the default iteration clock this is
        ``next_iteration``. If the observation then carries another time
        stamp, :meth:`_record` makes the prediction again for that time.
        """
        return self._current_time() + 1.0

    def _train_X(self) -> Tensor:
        """Observed inputs, their context and their time, ``(n, d + m + 1)``."""
        rows = [[*o.x, *(o.context or ()), o.time] for o in self.observations]
        return torch.tensor(rows, **self._tkwargs)

    def _fixed_columns(self, t: float, context: Sequence[float] | None) -> list[float]:
        """Values of the columns that are never searched over: context, then time."""
        context = [] if context is None else list(context)
        if len(context) != self.context_dim:
            raise ValueError(f"Expected {self.context_dim} context values, got {len(context)}")
        return [*context, t]

    def _point(self, x: Sequence[float], t: float, context: Sequence[float] | None) -> Tensor:
        """One model input row: ``x``, then ``context``, then time ``t``."""
        return torch.tensor([[*x, *self._fixed_columns(t, context)]], **self._tkwargs)

    def _visited_at(
        self, t: float, unique: bool = False, context: Sequence[float] | None = None
    ) -> Tensor:
        """Observed inputs as they would score at time ``t`` in ``context``.

        The time column is overwritten to ``t`` and the context columns to
        ``context``, so every visited input is judged under the conditions of
        the coming trial, whatever conditions it was measured under.
        """
        X = self._train_X()[:, : self.dim]
        if unique:
            X = torch.unique(X, dim=0)
        fixed = torch.tensor(self._fixed_columns(t, context), **self._tkwargs)
        return torch.cat([X, fixed.expand(X.size(0), -1)], dim=-1)

    def _random_point(self) -> list[float]:
        lo, hi = self.bounds[0], self.bounds[1]
        return (lo + (hi - lo) * torch.rand(self.dim, **self._tkwargs)).tolist()

    def _next_seed_point(self) -> list[float] | None:
        """The next seed point, or None once the seed budget is spent."""
        n_used = self._seeds_used()
        if n_used >= self._seed_budget:
            return None
        seeds = self.config.seed_points
        return list(seeds[n_used]) if seeds is not None else self._random_point()

    # -- randomness -----------------------------------------------------

    @contextmanager
    def _isolated_rng(self, advance: bool = True) -> Iterator[None]:
        """Run a block on torch's global RNG, seeded from this optimiser alone.

        BoTorch draws raw samples and restart points from the global generator.
        Forking it here makes every suggestion a function of this optimiser's
        seed and history only, and leaves the global state exactly as it was —
        so two optimisers in one process (a DBO arm and a BO arm, say) cannot
        perturb each other, whatever order they run in.

        ``advance=False`` is for reports. It leaves this optimiser's own
        generator where it was, so a report does not change the suggestions
        that follow it.
        """
        state = self._generator.get_state()
        seed = int(torch.randint(0, 2**62, (1,), generator=self._generator))
        if not advance:
            self._generator.set_state(state)
        device = torch.device(self.config.device)
        cuda_index = None
        if device.type == "cuda":
            cuda_index = device.index if device.index is not None else torch.cuda.current_device()
        with torch.random.fork_rng(devices=[] if cuda_index is None else [cuda_index]):
            torch.default_generator.manual_seed(seed)
            if cuda_index is not None:
                torch.cuda.default_generators[cuda_index].manual_seed(seed)
            yield

    # -- suggestions and their predictions ------------------------------

    def _set_pending(
        self,
        x: Sequence[float],
        is_validation: bool,
        prediction: tuple | None = None,
        context: Sequence[float] | None = None,
    ) -> None:
        """Remember what was suggested, and what the model expects to measure."""
        pending = {"x": list(x), "is_validation": is_validation}
        if context is not None:
            pending["context"] = list(context)
        if prediction is not None:
            pending["predicted_y"], pending["predicted_sd"] = prediction
        self._pending = pending

    def _claim_pending(self, x: Sequence[float], context: Sequence[float] | None = None) -> dict:
        """Pending state if ``x`` in ``context`` is what was last suggested, else ``{}``.

        Pending state (the prediction, the validation flag) belongs to the
        point that was suggested, in the context it was suggested for. If the
        caller evaluated something else, or under another context, attaching
        it would label the record with a prediction for a different input.
        Claiming clears it either way.
        """
        pending, self._pending = self._pending or {}, None
        if "x" not in pending:
            return {}
        if _matches(pending["x"], x) and _matches(pending.get("context"), context):
            return pending
        return {}

    def _check_x(self, x: Sequence[float]) -> list[float]:
        x = list(map(float, x))
        if len(x) != self.dim:
            raise ValueError(f"Expected {self.dim} input values, got {len(x)}: {x}")
        if not all(map(math.isfinite, x)):
            raise ValueError(f"Input values must be finite, got {x}")
        return x

    def _check_context(self, context: Sequence[float] | None) -> list[float] | None:
        """Validated context values, or None for an optimiser without context."""
        values = [] if context is None else list(map(float, context))
        if self.context_dim == 0:
            if values:
                raise ValueError(
                    "This optimiser has no context variables, so context must be omitted; "
                    f"got {values}. Pass context_bounds to the constructor to use context."
                )
            return None
        if len(values) != self.context_dim:
            raise ValueError(
                f"Expected {self.context_dim} context values, got {len(values)}: {values}. "
                "An optimiser built with context_bounds needs context=[...] on every "
                "suggest and observe call."
            )
        if not all(map(math.isfinite, values)):
            raise ValueError(f"Context values must be finite, got {values}")
        return values

    def _record(
        self,
        x: list[float],
        y,
        is_validation: bool | None,
        time: float | None,
        context: list[float] | None = None,
    ):
        iteration = self.next_iteration
        time = self._evaluation_time() if time is None else float(time)
        if not math.isfinite(time):
            raise ValueError(f"Time must be finite, got {time}")

        pending = self._claim_pending(x, context)
        if is_validation is None:
            is_validation = pending.get("is_validation", False)
        if "predicted_y" in pending and time != self._evaluation_time():
            # The model does not hold this observation yet, so this is still a
            # prediction made without knowledge of the measurement.
            with self._isolated_rng(advance=False):
                pending["predicted_y"], pending["predicted_sd"] = self._predict_at(
                    self._ensure_model(), pending["x"], time, pending.get("context")
                )

        obs = self._observation_type(
            iteration=iteration,
            x=x,
            y=y,
            time=time,
            is_validation=bool(is_validation),
            predicted_y=pending.get("predicted_y"),
            predicted_sd=pending.get("predicted_sd"),
            context=context,
        )
        self.observations.append(obs)
        self._model_stale = True
        return obs

    # -- model lifecycle ------------------------------------------------

    def _refresh_model(self, X: Tensor, Y: Tensor, previous):
        """A GP for ``(X, Y)``: refitted, or carrying ``previous``'s hyperparameters.

        Rebuilding for new data constructs kernels at their starting values.
        A refit is due when the number of observations is a multiple of
        ``refit_every``, or has passed one since the previous model, because
        several observations can arrive between two suggestions.
        On iterations that skip the refit (``refit_every > 1``) the last fitted
        hyperparameters are carried over instead of silently discarded; with
        ``warm_start`` they are also the starting point of each refit.
        Normalisation uses the fixed domain, so carried lengthscales keep
        their meaning; Standardize statistics are recomputed for the new data,
        so carried signal and noise scales are approximate in the new units.
        """
        n, every = self.num_observations, max(1, self.config.refit_every)
        refit = (
            previous is None
            or n % every == 0
            or n // every > previous.train_targets.size(-1) // every
        )
        model = build_model(
            X,
            Y,
            self.config.model,
            bounds=torch.cat([self.bounds, self.context_bounds], dim=-1),
            context_dim=self.context_dim,
        )
        if previous is not None and (not refit or self.config.warm_start):
            model.load_state_dict(_hyperparameter_state(previous), strict=False)
        if refit:
            model = fit_model(model, lengthscale_starts=self.config.model.lengthscale_starts)
        return model

    # -- acquisition ----------------------------------------------------

    def _maximize(
        self,
        acq_function,
        t: float,
        context: Sequence[float] | None = None,
        raw_batch_limit: int | None = None,
    ) -> tuple[list[float], float]:
        """Maximise an acquisition function over the domain at fixed time ``t``.

        The candidate space is the control parameters only; the time
        coordinate is pinned, since we are choosing what to try, not when.
        Context variables are pinned to ``context`` as well, because they are
        measured before the trial.

        The raw samples are scored in one batch, which is faster than several
        small ones and gives the same scores. ``raw_batch_limit`` caps the
        batch for an acquisition function that needs much memory per sample.

        BoTorch redraws its raw samples when the acquisition function is flat
        over them, but it detects that only by recording its own
        ``BadInitialCandidatesWarning``. Under an ``"ignore"`` filter
        (``python -W ignore``) nothing is recorded, the first draw is kept,
        and the suggestion depends on how Python was launched. The filter for
        that warning is therefore held at Python's default during the search.
        The search then runs as in an unconfigured Python, and the warning is
        shown even when the caller ignores warnings.
        """
        fixed = self._fixed_columns(t, context)
        full_bounds = torch.cat(
            [self.bounds, torch.tensor([fixed, fixed], **self._tkwargs)], dim=-1
        )
        with warnings.catch_warnings():
            warnings.simplefilter("default", BadInitialCandidatesWarning)
            candidate, value = optimize_acqf(
                acq_function=acq_function,
                bounds=full_bounds,
                q=1,
                num_restarts=self.config.num_restarts,
                raw_samples=self.config.raw_samples,
                fixed_features={self.dim + i: v for i, v in enumerate(fixed)},
                # All restarts in one batch. For q = 1 and study-sized data this
                # is about twice as fast as smaller batches, with the same optimum.
                # Without a limit of their own BoTorch would score the raw samples
                # in batches of the same size.
                options={
                    "batch_limit": self.config.num_restarts,
                    "init_batch_limit": raw_batch_limit or self.config.raw_samples,
                    "maxiter": 200,
                },
            )
        return candidate.squeeze(0)[: self.dim].tolist(), float(value)

    # -- closed loop ----------------------------------------------------

    def run(self, objective: Callable, num_iterations: int, callback: Callable | None = None):
        """Run a full closed loop against a callable objective.

        Convenience for simulation and testing. In a real study the ask/tell
        methods are driven by the experiment instead. An optimiser with
        context variables needs a context per iteration and has to be driven
        through :meth:`suggest` and :meth:`observe`.
        """
        for _ in range(num_iterations):
            x = self.suggest()
            obs = self.observe(x, objective(x))
            if callback is not None:
                callback(obs)
        return self.observations

    # -- persistence ----------------------------------------------------

    def history(self) -> list[dict]:
        return [o.as_dict() for o in self.observations]

    def _summary(self) -> dict:
        """Subclass-specific fields written by :meth:`save`."""
        return {}

    def save(self, path: str | Path) -> Path:
        """Write the run to JSON, sufficient to resume it with :meth:`load`.

        Records the full configuration, the library versions, the pending
        suggestion and the random-number state alongside the observations.
        The file is written to a temporary name and then moved into place, so
        a crash mid-write never leaves a truncated record.

        Context keys (``context_bounds``, and ``context`` on each observation
        and on the pending suggestion) are written only by an optimiser with
        context variables. A run without them has the same layout as before
        context variables existed.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rng_state = self._generator.get_state().numpy().tobytes()
        context_keys = {}
        if self.context_dim:
            context_keys["context_bounds"] = self.context_bounds.T.tolist()
        clock_key = {"clock": self._clock} if self._clock else {}  # only after advance_time
        payload = {
            "format": _SAVE_FORMAT,
            "kind": type(self).__name__,
            "versions": _versions(),
            "bounds": self.bounds.T.tolist(),
            **context_keys,
            **self._summary(),
            "config": _config_to_dict(self.config),
            "observations": self.history(),
            "pending": self._pending,
            **clock_key,
            "rng_state": base64.b64encode(rng_state).decode("ascii"),
        }
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return path

    @classmethod
    def _from_payload(cls, payload: dict, config):
        return cls(
            bounds=payload["bounds"], config=config, context_bounds=payload.get("context_bounds")
        )

    @classmethod
    def load(cls, path: str | Path):
        """Resume a run written by :meth:`save`.

        The model is refitted on the next suggestion. With the default
        ``refit_every=1`` and ``warm_start=False`` a resumed run continues
        exactly as the uninterrupted one would have; otherwise the first
        suggestion after resuming refits from scratch where the uninterrupted
        run would have carried hyperparameters over.
        """
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        kind = payload.get("kind")
        if kind is not None and kind != cls.__name__:
            raise ValueError(f"{path} holds a {kind} run, not a {cls.__name__} run")

        config = _config_from_dict(cls._config_type, payload.get("config", {}))
        opt = cls._from_payload(payload, config)
        opt.observations = [opt._observation_type(**o) for o in payload["observations"]]
        opt._pending = payload.get("pending")
        opt._clock = payload.get("clock", 0.0)
        state = payload.get("rng_state")
        if state is not None:
            raw = bytearray(base64.b64decode(state))
            opt._generator.set_state(torch.frombuffer(raw, dtype=torch.uint8).clone())
        opt._model_stale = True
        return opt


def _matches(suggested: Sequence[float] | None, given: Sequence[float] | None) -> bool:
    """Whether two value lists agree to within a float32 round trip.

    Two absent lists agree: an optimiser without context variables stores no
    context with a suggestion and receives none with an observation.
    """
    if suggested is None or given is None:
        return suggested is None and given is None
    return len(suggested) == len(given) and all(
        math.isclose(a, b, rel_tol=_MATCH_RTOL, abs_tol=_MATCH_ATOL)
        for a, b in zip(suggested, given, strict=True)
    )


def _hyperparameter_state(model) -> dict[str, Tensor]:
    """Fitted hyperparameters, without constraint bounds or transform statistics.

    Constraint bounds are excluded so a noise floor raised by a failed fit is
    not carried into later models, and so a data-dependent floor is set from
    the current data.
    """
    return {
        k: v
        for k, v in model.state_dict().items()
        if k.split(".")[0] in ("covar_module", "likelihood", "mean_module")
        and "_constraint." not in k
    }


def _versions() -> dict:
    from . import __version__

    out = {"dbo_torch": __version__}
    for package in ("torch", "botorch", "gpytorch"):
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            out[package] = None
    return out


def _config_to_dict(config) -> dict:
    out = {}
    for f in fields(config):
        value = getattr(config, f.name)
        if is_dataclass(value):
            value = _config_to_dict(value)
        elif isinstance(value, torch.dtype):
            value = str(value).removeprefix("torch.")
        out[f.name] = value
    return out


def _config_from_dict(config_type: type, data: dict):
    known = {f.name: f for f in fields(config_type)}
    kwargs = {}
    for name, value in data.items():
        if name not in known:
            continue  # tolerate files written by other versions
        if name == "model" and isinstance(value, dict):
            value = _config_from_dict(DBOModelConfig, value)
        elif name == "dtype" and isinstance(value, str):
            value = getattr(torch, value)
        elif isinstance(known[name].default, tuple) and isinstance(value, list):
            value = tuple(value)  # JSON has no tuples
        kwargs[name] = value
    # Files written before format 2 kept only the stationary flag, at the top
    # level of the optimiser config.
    if "model" in known and "model" not in data and "stationary" in data:
        kwargs["model"] = DBOModelConfig(stationary=bool(data["stationary"]))
    return config_type(**kwargs)


def _z_score(p: float) -> float:
    """Inverse standard normal CDF."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must lie in (0, 1), got {p}")
    return float(torch.special.ndtri(torch.tensor(p, dtype=torch.float64)))
