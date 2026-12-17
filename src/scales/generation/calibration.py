"""
calibrate(): finds parameter values for which generated supply chains have the properties asked for.

Each target has its own parameters, which are multiplied by a common factor until the average over several networks matches.
The targets are adjusted in turn and repeatedly, because the parameters of one target can also change another.
"""

import json
import math
import statistics
import warnings
from typing import Union

import numpy as np

from .params import GenerationParams, _check_names
from .pipeline import build, resolve_params

# The possible targets (described in METRICS) and the parameters that are adjusted for them, unless `vary` says otherwise.
# max_output is not a target: it differs by orders of magnitude between networks, so its average says little about a single one.
DEFAULT_VARY = {
    "links_per_firm": ("suppliers_per_firm",),
    "suppliers_per_firm": ("suppliers_per_firm",),
    "average_path_length": ("gamma",),
    "hub_share": ("tau",),
    "production_time": ("pdelay_l", "pdelay_c"),
    "transport_time": ("t_layer_penalty",),
    "total_lead_time": ("pdelay_l", "pdelay_c", "t_layer_penalty"),
    "transport_share": ("t_layer_penalty",),
    "production_cost": ("pcost_base",),
    "transport_cost": ("t_cost_base",),
}
_NOT_ADJUSTABLE = {"seed", "conversion_seed", "firms", "tiers", "shape", "size", "weights", "connectivity", "vratio",
                   "max_attempts", "duration", "supply", "demand"}
_MAX_ROUNDS = 6
_MAX_FACTOR = 100


def calibrate(params: Union[GenerationParams, str, None], targets: Union[dict, list], vary: dict = None, networks: int = 20,
              tolerance: float = 0.05, **settings) -> "Calibration":
    """
    Adjusts parameters until the average of several generated networks matches the targets. See DEFAULT_VARY for possible targets.

        result = calibrate("automotive", {"total_lead_time": 44, "transport_share": 0.3}, firms=100)
        print(result)
        generate(result.params, seed=1)

    - `params`: the starting point: a GenerationParams object, the name of a profile, or None for the defaults.
    - `targets` (dict): the wanted values. With a profile, also a list of names from its `reference_data`.
    - `vary` (dict): the parameters to adjust for a target, for example {"total_lead_time": "pdelay_l"}. Several parameters
      are multiplied by the same factor. Default is DEFAULT_VARY.
    - `networks` (int): networks per trial. More give a more precise result and take longer.
    - `tolerance` (float): accepted relative deviation of the average from the target.
    - `settings`: changes to `params`, as in `generate`. Use the number of firms you will generate later: results depend on it.

    Single networks vary around the average. `result.reached` tells whether all targets were met; if not, a warning is issued.
    """
    targets = _check_targets(params, targets)
    params = resolve_params(params, settings)
    if not (isinstance(networks, int) and networks >= 2):
        raise ValueError(f"networks must be a whole number of at least 2, not {networks!r}.")
    if not 0 < tolerance < 1:
        raise ValueError(f"tolerance must be between 0 and 1, not {tolerance!r}.")
    knobs = _check_vary(params, targets, vary or {})

    seeds = [int(s) for s in np.random.SeedSequence([params.seed or 0, 2]).generate_state(2 * networks)]
    sample = _Sample(seeds[:networks], targets)
    start = sample.averages(params)
    if "suppliers_per_firm" in {name for names in knobs.values() for name in names} and params.suppliers_per_firm is None:
        params = params.with_(suppliers_per_firm=_Sample(seeds[:networks], ["suppliers_per_firm"]).averages(params)["suppliers_per_firm"])

    def deviation(candidate, name):
        return sample.averages(candidate)[name] / targets[name] - 1

    def deviations(candidate):
        return [abs(deviation(candidate, name)) for name in targets]

    best = params
    for _ in range(_MAX_ROUNDS):
        before = params
        for name in targets:
            params = _adjust(params, knobs[name], lambda candidate: deviation(candidate, name), tolerance / 4)
        # the sum, so that a target out of reach does not hide an improvement of the others
        if sum(deviations(params)) < sum(deviations(best)):
            best = params
        if max(deviations(best)) <= tolerance / 2 or params == before:
            break

    check = _Sample(seeds[networks:], targets)
    result = Calibration(best, targets, knobs, tolerance, start, sample.averages(best), check.values(best))
    if not result.reached:
        missed = ", ".join(name for name in targets if not result.within_tolerance(name))
        warnings.warn(f"calibrate() did not reach {missed}. print() the result for details.", stacklevel=2)
    return result


class Calibration:
    """
    The result of `calibrate`. `print(result)` compares targets and results.
    - params (GenerationParams): the calibrated parameters, for `generate` or `to_json`.
    - reached (bool): whether all averages are within the tolerance.
    - start, result (dict): averages before and after the calibration.
    - check (dict): values of networks that were not used for the calibration, as one list per target.
    """

    def __init__(self, params, targets, vary, tolerance, start, result, check):
        self.params, self.targets, self.vary, self.tolerance = params, targets, vary, tolerance
        self.start, self.result, self.check = start, result, check

    def within_tolerance(self, name: str) -> bool:
        return abs(self.result[name] / self.targets[name] - 1) <= self.tolerance

    @property
    def reached(self) -> bool:
        return all(self.within_tolerance(name) for name in self.targets)

    def __str__(self) -> str:
        n = len(next(iter(self.check.values())))
        lines = [f"Averages of {n} networks. The check uses {n} other networks: average ± standard deviation of single networks.",
                 f"  {'':<21}{'target':>9}{'before':>9}{'after':>9}   {'check':<16}"]
        for name, target in self.targets.items():
            values = self.check[name]
            check = f"{statistics.mean(values):.3g} ± {statistics.stdev(values):.2g}"
            status = "" if self.within_tolerance(name) else "NOT REACHED"
            lines.append(f"  {name:<21}{target:>9.3g}{self.start[name]:>9.3g}{self.result[name]:>9.3g}   {check:<16}{status}".rstrip())
        lines.append("Adjusted parameters:")
        for name in dict.fromkeys(name for names in self.vary.values() for name in names):
            lines.append(f"  {name} = {_rounded(getattr(self.params, name))}")
        late = [t for t in self.check.get("total_lead_time", []) if t >= self.params.duration]
        if late:
            lines.append(f"Note: duration={self.params.duration} is too short for {len(late)} of {n} networks, which need up to "
                         f"{max(late) + 1} time steps until the final products are finished.")
        return "\n".join(lines)


class _Sample:
    """Measures the same set of networks for different parameters. Keeps results, and the backbones while they do not change."""

    def __init__(self, seeds, names):
        self._seeds, self._names = seeds, list(names)
        self._values = {}
        self._backbone_key, self._backbones = None, {}

    def values(self, params) -> dict:
        # every network needs its own random costs and delays, even if the user fixed these seeds
        params = params.with_(conversion_seed=None, seed=None)
        key = json.dumps(params.to_dict())
        if key not in self._values:
            backbone_key = json.dumps(params.to_dict()["backbone"])
            if backbone_key != self._backbone_key:
                self._backbone_key, self._backbones = backbone_key, {}
            values = {name: [] for name in self._names}
            for seed in self._seeds:
                generated = build(params.with_(seed=seed), backbone=self._backbones.get(seed))
                self._backbones[seed] = generated.backbone
                for name in self._names:
                    values[name].append(getattr(generated.metrics, name))
            self._values[key] = values
        return self._values[key]

    def averages(self, params) -> dict:
        return {name: statistics.mean(values) for name, values in self.values(params).items()}


def _adjust(params, names, deviation, precision):
    """Returns `params` with the parameters `names` scaled so that `deviation` is as close to 0 as possible."""
    tried = {0.0: deviation(params)}            # log(factor) -> deviation; None if the parameters are not possible

    def evaluate(x):
        if x not in tried:
            try:
                tried[x] = deviation(_scaled(params, names, math.exp(x)))
            except (ValueError, RuntimeError):
                tried[x] = None
        return tried[x]

    def done():
        return min(abs(d) for d in tried.values() if d is not None) <= precision

    def best():
        return _scaled(params, names, math.exp(min((x for x in tried if tried[x] is not None), key=lambda x: (abs(tried[x]), abs(x)))))

    if done():
        return params

    # Walk in the direction that reduces the deviation until its sign changes.
    first = tried[0.0]
    for step in (0.4, 1.6):                     # the larger step is for effects that a small one does not show
        crossing = [x for x in (step, -step) if evaluate(x) is not None and tried[x] * first <= 0]
        closer = [x for x in (step, -step) if tried[x] is not None and abs(tried[x]) < abs(first)]
        if crossing or closer:
            break
    else:
        return best()
    direction = math.copysign(1, min(crossing or closer, key=lambda x: abs(tried[x])))
    inner, outer = 0.0, direction * step
    while tried[outer] * first > 0 and not done():
        step *= 1.6
        if step > math.log(_MAX_FACTOR):
            return best()
        inner, outer = outer, direction * step
        for _ in range(6):                      # move back if this is beyond what is possible
            if evaluate(outer) is not None:
                break
            outer = (inner + outer) / 2
        else:
            return best()
        step = abs(outer)
        if abs(outer - inner) < 1e-3:
            return best()

    # Narrow down the interval. Interpolation is fast, halving is safe, so they take turns.
    for i in range(14):
        if done() or abs(outer - inner) < 1e-4:
            break
        a, b = tried[inner], tried[outer]
        middle = (inner + outer) / 2 if i % 2 else inner + (outer - inner) * a / (a - b)
        if evaluate(middle) is None:
            break
        if tried[middle] * a > 0:
            inner = middle
        else:
            outer = middle
    return best()


def _scaled(params, names, factor):
    def scale(name, value):
        if isinstance(value, list):
            return [scale(name, v) for v in value]
        if isinstance(value, dict):
            return {key: scale(name, v) for key, v in value.items()}
        return 1 + (value - 1) * factor if name in ("tau", "a") else value * factor      # these two must stay above 1
    return params if factor == 1 else params.with_(**{name: scale(name, getattr(params, name)) for name in names})


def _check_targets(params, targets) -> dict:
    if not targets or not isinstance(targets, (dict, list, tuple)):
        raise ValueError('targets must name at least one property, for example {"total_lead_time": 44}.')
    if not isinstance(targets, dict):
        if not isinstance(params, str):
            raise ValueError("A list of targets needs the name of a profile with reference data. Otherwise use a dictionary with values.")
        from .profile import Profile
        profile = Profile.load(params)
        missing = [name for name in targets if name not in profile.reference_data]
        if missing:
            raise ValueError(f"Profile '{params}' has no reference data for {missing}. It has {sorted(profile.reference_data)}.")
        targets = {name: profile.reference_data[name]["value"] for name in targets}
    for name, value in targets.items():
        if name not in DEFAULT_VARY:
            raise ValueError(f"'{name}' cannot be a target. Possible targets: {', '.join(DEFAULT_VARY)}.")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and value > 0):
            raise ValueError(f"The target for {name} must be a number greater than 0, not {value!r}.")
    return dict(targets)


def _check_vary(params, targets, vary) -> dict:
    unknown = set(vary) - set(targets)
    if unknown:
        raise ValueError(f"vary contains {sorted(unknown)}, which is not one of the targets.")
    knobs = {}
    for target in targets:
        names = vary.get(target, DEFAULT_VARY[target])
        names = (names,) if isinstance(names, str) else tuple(names)
        _check_names(names)
        for name in names:
            value = getattr(params, name)
            if name in _NOT_ADJUSTABLE:
                raise ValueError(f"{name} cannot be adjusted automatically.")
            if value is None and name != "suppliers_per_firm":
                raise ValueError(f"{name} has no value to start from. Set it first, for example calibrate(..., {name}=1).")
            if name == "suppliers_per_firm" and value is None and params.connectivity != "repair":
                raise ValueError("Adjusting suppliers_per_firm needs connectivity='repair'. Set a beta and use vary to adjust it instead.")
        knobs[target] = names
    if len(set(knobs.values())) < len(knobs):
        raise ValueError(f"Two targets adjust the same parameters, so they cannot both be reached: {knobs}. Use vary to change that.")
    return knobs


def _rounded(value):
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    if isinstance(value, dict):
        return {key: _rounded(v) for key, v in value.items()}
    return float(f"{value:.4g}")
