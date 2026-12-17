"""
GenerationParams: every setting of the supply chain generation in one validated object.

The parameter names are those of SupplyChainBackbone, ScbConverter and SupplyChain. The plain-language settings `firms`,
`tiers` and `suppliers_per_firm` can be used instead of `size` and `beta`. Profiles of industries are in profile.py.
"""

import difflib
import functools
import json
import math
from dataclasses import dataclass, field, fields
from numbers import Integral, Real
from typing import Optional, Union

import numpy as np

SECTIONS = ("general", "backbone", "conversion", "simulation")

# Producers per tier of the car industry, raw materials first (the numbers behind SupplyChainBackbone(size=<int>)).
_REFERENCE_SHAPE = (44597, 127419, 84945, 23433, 5241, 141)
_MAX_LAYERS = 26        # layers are labelled A-Z

_REPLACED = {
    "prune": "Use connectivity='prune' instead.",
    "integrity": "Use connectivity='regenerate' with vratio instead.",
}


def _param(section, default, doc, check=None):
    """A dataclass field with its section, its description and an optional (test, requirement) pair for numbers."""
    return field(default=default, metadata={"section": section, "doc": doc, "check": check})


_POSITIVE = (lambda x: x > 0, "greater than 0")
_NON_NEGATIVE = (lambda x: x >= 0, "0 or greater")
_ABOVE_ONE = (lambda x: x > 1, "greater than 1")
_FRACTION = (lambda x: 0 <= x <= 1, "between 0 and 1")


@dataclass(frozen=True)
class GenerationParams:
    """
    All parameters of the supply chain generation. Unknown names and invalid values raise an error.

        GenerationParams(firms=200, tiers=5, suppliers_per_firm=3)      plain-language settings
        GenerationParams(size=[10, 20, 10, 1], beta={(2, 3): 10})       expert parameters
        GenerationParams.from_profile("automotive", firms=500)          values of an industry, with changes
        params.with_(seed=7, t_cost_base=80)                            modified copy
        params.describe()                                               all parameters with values and descriptions
        params.to_json(path), GenerationParams.from_json(path)          save and load

    Layers are numbered from 0 (raw materials). Values "per layer" are one number or a list with one number per layer;
    values "per layer pair" are one number or a dictionary {(i, j): number} with i <= j.
    """

    seed: Optional[int] = _param("general", None, "Makes the result reproducible. A random seed is drawn and reported if not set.")
    conversion_seed: Optional[int] = _param("general", None, "Separate seed for costs, capacities and delays. Derived from `seed` if not set.")

    firms: Optional[int] = _param("backbone", None, "Number of producers over all layers, without warehouses (100 if no size is given).")
    tiers: Optional[int] = _param("backbone", None, "Number of layers, including raw materials and final producers (4 if neither size nor shape is given).")
    shape: Optional[list] = _param("backbone", None, "Relative layer sizes, raw materials first, scaled to `firms`. Default is the car industry shape built into the model.")
    size: Optional[list] = _param("backbone", None, "Producers in each layer, raw materials first. Instead of firms and tiers.")
    weights: Optional[list] = _param("backbone", None, "Explicit weight of every producer, one list per layer. Instead of size.")
    suppliers_per_firm: Optional[float] = _param("backbone", None, "Mean number of suppliers of producers above layer 0, without warehouses. Instead of beta.", _POSITIVE)
    connectivity: str = _param("backbone", "repair", "Producers without supplier or customer: 'repair' links them, 'prune' deletes them, 'regenerate' retries.")
    tau: Union[float, list] = _param("backbone", 2.5, "Power-law exponent of the weights, per layer. Lower values give larger hubs.", _ABOVE_ONE)
    kc: Union[float, list, None] = _param("backbone", None, "Cut-off of the power law, per layer. Default is 1.2 * sqrt(layer size).", _POSITIVE)
    alpha: Union[float, dict] = _param("backbone", 1.0, "Maximum link probability, per layer pair. One number scales gamma and delta, a dictionary entry replaces them.", _FRACTION)
    beta: Union[float, dict, None] = _param("backbone", None, "Link density, per layer pair (2 if not set).", _NON_NEGATIVE)
    gamma: float = _param("backbone", 1.0, "How quickly links that skip layers become unlikely.", _NON_NEGATIVE)
    delta: Union[float, list] = _param("backbone", 0.05, "How likely links within a layer are, per layer. They never form a cycle.", _FRACTION)
    w: float = _param("backbone", 0.1, "Warehouses to add, as a fraction of the producers.", _NON_NEGATIVE)
    betawin: Optional[float] = _param("backbone", None, "Density of links into warehouses. Default is beta.", _NON_NEGATIVE)
    betawout: Optional[float] = _param("backbone", None, "Density of links out of warehouses. Default is beta.", _NON_NEGATIVE)
    vratio: Union[float, list] = _param("backbone", 0.8, "Fraction of producers to keep, per layer. Only for connectivity='regenerate'.", _FRACTION)
    max_attempts: int = _param("backbone", 1000, "Attempts before giving up. Only for connectivity='regenerate'.")

    a: float = _param("conversion", 2.0, "Zipf exponent of the bills of materials (§3.5.1).", _ABOVE_ONE)
    sigma: float = _param("conversion", 0.2, "Spread of production capacities (§3.5.2).", _NON_NEGATIVE)
    c_base: float = _param("conversion", 100.0, "Production capacity per customer (§3.5.2).", _POSITIVE)
    pdelay_c: float = _param("conversion", 0.5, "Production delay per input (§3.5.3).", _NON_NEGATIVE)
    pdelay_l: float = _param("conversion", 1.0, "Production delay per layer (§3.5.3).", _NON_NEGATIVE)
    pdelay_e: float = _param("conversion", 10.0, "Weight above which producers become faster (§3.5.3).", _ABOVE_ONE)
    pcost_base: float = _param("conversion", 100.0, "Production cost per time step (§3.5.4).", _NON_NEGATIVE)
    pcost_sigma: float = _param("conversion", 0.10, "Relative spread of production costs (§3.5.4).", _NON_NEGATIVE)
    storage_buffer: float = _param("conversion", 4.0, "Local storage, in time steps of production (§3.5.5).", _POSITIVE)
    storage_sigma: float = _param("conversion", 0.20, "Spread of local storage capacities (§3.5.5).", _NON_NEGATIVE)
    w_vol_mult: float = _param("conversion", 500.0, "Warehouse capacity per unit of weight (§3.5.5).", _POSITIVE)
    w_sigma: float = _param("conversion", 0.30, "Spread of warehouse capacities (§3.5.5).", _NON_NEGATIVE)
    t_layer_penalty: float = _param("conversion", 3.0, "Transport delay per layer crossed (§3.5.6).", _NON_NEGATIVE)
    t_hub_base: float = _param("conversion", 10.0, "Product of weights above which transport becomes faster (§3.5.6).", _ABOVE_ONE)
    t_over_prov: float = _param("conversion", 1.25, "Transport capacity relative to what the producer can ship (§3.5.7).", _POSITIVE)
    t_cap_sigma: float = _param("conversion", 0.30, "Spread of transport capacities (§3.5.7).", _NON_NEGATIVE)
    t_cost_base: float = _param("conversion", 50.0, "Transport cost base rate (§3.5.8).", _NON_NEGATIVE)
    t_cost_sigma: float = _param("conversion", 0.10, "Relative spread of transport costs (§3.5.8).", _NON_NEGATIVE)

    duration: int = _param("simulation", 60, "Number of time steps of the dynamic model.")
    supply: Union[float, list] = _param("simulation", 1e9, "Supply of raw materials: a number, a list over time, or one list per producer.", _NON_NEGATIVE)
    demand: Union[float, list] = _param("simulation", 10, "Demand at the top layer: a number, a list over time, or one list per producer.", _NON_NEGATIVE)

    # ---- validation -------------------------------------------------------------------------------------------------

    def __post_init__(self):
        for f in fields(self):
            object.__setattr__(self, f.name, _plain(getattr(self, f.name)))

        for name, minimum in (("seed", 0), ("conversion_seed", 0), ("firms", 2), ("tiers", 2), ("max_attempts", 1), ("duration", 1)):
            optional = name not in ("max_attempts", "duration")
            value = getattr(self, name)
            if not (optional and value is None) and not (_is_int(value) and value >= minimum):
                raise ValueError(f"{name} must be a whole number of at least {minimum}, not {value!r}.")
        if self.connectivity not in ("repair", "prune", "regenerate"):
            raise ValueError(f"connectivity must be 'repair', 'prune' or 'regenerate', not {self.connectivity!r}.")

        self._check_layers()
        n_layers = len(self.layer_sizes)
        for name in ("tau", "kc", "delta", "vratio"):
            self._check_per_layer(name, n_layers)
        for name in ("alpha", "beta"):
            self._check_per_pair(name, n_layers)
        for name in ("supply", "demand"):
            self._check_series(name)
        for f in fields(self):
            if f.metadata["check"] and f.name not in ("tau", "kc", "delta", "vratio", "alpha", "beta", "supply", "demand"):
                value = getattr(self, f.name)
                if value is not None or f.default is not None:
                    self._check_number(f.name, value)

        self._check_combinations()

    def _check_layers(self):
        if self.weights is not None:
            if any(v is not None for v in (self.size, self.firms, self.tiers, self.shape)):
                raise ValueError("weights already sets the size of every layer; do not combine it with size, shape, firms or tiers.")
            if not (isinstance(self.weights, list) and all(isinstance(layer, list) and layer for layer in self.weights)):
                raise ValueError("weights must be a list with one non-empty list of numbers per layer.")
            for i, layer in enumerate(self.weights):
                for value in layer:
                    self._check_number(f"weights[{i}]", value, _POSITIVE)
        elif self.size is not None:
            if any(v is not None for v in (self.firms, self.tiers, self.shape)):
                raise ValueError("Set either size or firms, tiers and shape, not both.")
            if not (isinstance(self.size, list) and all(_is_int(s) and s >= 1 for s in self.size)):
                raise ValueError(f"size must be a list of whole numbers of at least 1, one per layer, not {self.size!r}. "
                                 "Use firms=... to set the total.")
        else:
            if self.shape is not None:
                if not (isinstance(self.shape, list) and self.shape):
                    raise ValueError(f"shape must be a list of numbers, one per layer, not {self.shape!r}.")
                for value in self.shape:
                    self._check_number("shape", value, _POSITIVE)
            tiers = self._n_tiers
            if tiers <= _MAX_LAYERS and (self.firms or 100) < tiers:
                raise ValueError(f"firms={self.firms} is not enough for {tiers} tiers with at least one firm each.")
        n_layers = len(next((v for v in (self.weights, self.size) if v is not None), range(self._n_tiers)))
        if not 2 <= n_layers <= _MAX_LAYERS:
            raise ValueError(f"A supply chain needs 2 to {_MAX_LAYERS} layers, not {n_layers}.")

    def _check_number(self, name, value, check=None):
        test, requirement = check or self._checks()[name]
        if not (_is_number(value) and test(value)):
            raise ValueError(f"{name} must be a number {requirement}, not {value!r}.")

    def _check_per_layer(self, name, n_layers):
        value = getattr(self, name)
        if value is None and name == "kc":
            return
        if isinstance(value, list) and len(value) != n_layers:
            raise ValueError(f"{name} has {len(value)} entries but there are {n_layers} layers; they must match.")
        for v in value if isinstance(value, list) else [value]:
            self._check_number(name, v)

    def _check_per_pair(self, name, n_layers):
        value = getattr(self, name)
        if value is None and name == "beta":
            return
        if not isinstance(value, dict):
            return self._check_number(name, value)
        for pair, v in value.items():
            if not (isinstance(pair, tuple) and len(pair) == 2 and all(_is_int(i) for i in pair) and 0 <= pair[0] <= pair[1] < n_layers):
                raise ValueError(f"{name} has the key {pair!r}; keys must be layer pairs (i, j) with 0 <= i <= j <= {n_layers - 1}.")
            self._check_number(name, v)

    def _check_series(self, name):
        value = getattr(self, name)
        rows = value if isinstance(value, list) else [value]
        if not rows:
            raise ValueError(f"{name} must not be an empty list.")
        if all(isinstance(row, list) for row in rows):
            if not rows[0] or len({len(row) for row in rows}) != 1:
                raise ValueError(f"{name} must have the same number of time steps for every producer.")
            rows = [v for row in rows for v in row]
        for v in rows:
            self._check_number(name, v)

    def _check_combinations(self):
        """Rejects settings that would have no effect."""
        if self.suppliers_per_firm is not None:
            if self.connectivity != "repair":
                raise ValueError("suppliers_per_firm needs connectivity='repair', because pruning changes the density. Set beta instead.")
            if self.beta is not None and not isinstance(self.beta, dict):
                raise ValueError("Set either suppliers_per_firm or one number for beta, not both. "
                                 "A beta dictionary is possible; it fixes the density of single layer pairs.")
        if self.weights is not None and (self.tau != 2.5 or self.kc is not None):
            raise ValueError("tau and kc have no effect when weights are given.")
        if self.connectivity != "regenerate" and (self.vratio != 0.8 or self.max_attempts != 1000):
            raise ValueError("vratio and max_attempts only have an effect with connectivity='regenerate'.")

    @classmethod
    def _checks(cls):
        return {f.name: f.metadata["check"] for f in fields(cls)}

    # ---- use --------------------------------------------------------------------------------------------------------

    @property
    def _n_tiers(self) -> int:
        return self.tiers or (len(self.shape) if self.shape else 4)

    @property
    def layer_sizes(self) -> list:
        """The requested number of producers in each layer, raw materials first."""
        if self.weights is not None:
            return [len(layer) for layer in self.weights]
        if self.size is not None:
            return list(self.size)
        tiers, shape = self._n_tiers, self.shape or _REFERENCE_SHAPE
        if tiers != len(shape):         # stretch or compress the shape to the number of tiers
            positions = np.linspace(0, len(shape) - 1, tiers)
            shape = np.exp(np.interp(positions, range(len(shape)), np.log(shape)))
        return _scale_to_total(shape, self.firms or max(100, tiers))

    def with_(self, **changes) -> "GenerationParams":
        """
        Returns a copy with other values. Settings that the new ones replace are dropped: `size` replaces firms, tiers and
        shape, `suppliers_per_firm` replaces a single beta, and the other way round. `firms` alone keeps the shape of the layers.
        """
        changes = _flatten(changes)
        _check_names(changes)
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        given = {name for name, value in changes.items() if value is not None}

        if given & {"size", "weights"}:
            values.update(firms=None, tiers=None, shape=None, size=None, weights=None)
        elif given & {"tiers", "shape"}:
            if self.size is not None or self.weights is not None:
                values.update(firms=sum(self.layer_sizes))
            values.update(size=None, weights=None)
            if "shape" in given:
                values.update(tiers=None)
        elif "firms" in given and (self.size is not None or self.weights is not None):
            firms = _plain(changes.pop("firms"))
            if not _is_int(firms) or firms < len(self.layer_sizes):
                raise ValueError(f"firms must be a whole number of at least {len(self.layer_sizes)} (one per layer), not {firms!r}.")
            values.update(size=_scale_to_total(self.layer_sizes, firms), weights=None)
        if "suppliers_per_firm" in given and "beta" not in given and not isinstance(self.beta, dict):
            values["beta"] = None
        if "beta" in given and "suppliers_per_firm" not in given and not isinstance(changes["beta"], dict):
            values["suppliers_per_firm"] = None
        return GenerationParams(**{**values, **changes})

    def describe(self) -> str:
        """Returns a table of all parameters with their current values and descriptions."""
        lines = []
        for section in SECTIONS:
            lines.append(f"{section}:")
            for f in fields(self):
                if f.metadata["section"] == section:
                    value = getattr(self, f.name)
                    changed = "*" if value != f.default else " "
                    lines.append(f"  {changed} {f.name:<19}{str(value):<12} {f.metadata['doc']}")
        return "\n".join(lines + ["(* = differs from the default)"])

    def to_dict(self) -> dict:
        """Returns all parameters, grouped by section, in a form that can be written as JSON."""
        result = {section: {} for section in SECTIONS}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, dict):
                value = {f"{i}-{j}": v for (i, j), v in value.items()}
            result[f.metadata["section"]][f.name] = value
        return result

    @classmethod
    def from_profile(cls, name, **changes) -> "GenerationParams":
        """
        Returns the parameters of a profile, with optional changes.
        - `name` (str): a built-in profile (see `Profile.available()`) or the path of a profile file (.json).
        """
        from .profile import Profile
        return Profile.load(name).params.with_(**changes)

    @classmethod
    def from_dict(cls, data: dict) -> "GenerationParams":
        """Creates parameters from a dictionary like that of `to_dict`. Missing parameters keep their default values."""
        return cls(**_flatten(data))

    def to_json(self, path) -> str:
        """Writes the parameters to a JSON file and returns its path."""
        with open(path, "w") as file:
            json.dump(self.to_dict(), file, indent=2)
        return str(path)

    @classmethod
    def from_json(cls, path) -> "GenerationParams":
        """Reads parameters from a file written by `to_json`, or from a supply chain written by `generate(...).to_json()`."""
        with open(path) as file:
            data = json.load(file)
        if "nodes" in data:
            if "generation" not in data:
                raise ValueError(f"{path} is a supply chain without generation parameters; it was not created with generate().")
            data = data["generation"]["params"]
        return cls.from_dict(data)


def _check_names(names) -> None:
    """Raises a helpful error for unknown parameter names."""
    known = [f.name for f in fields(GenerationParams)]
    for name in names:
        if name not in known:
            close = difflib.get_close_matches(str(name), known, n=1)
            hint = _REPLACED.get(name) or (f"Did you mean '{close[0]}'?" if close else "See GenerationParams().describe() for all parameters.")
            raise TypeError(f"Unknown parameter '{name}'. {hint}")


def _flatten(settings: dict) -> dict:
    """Merges sections such as backbone={'tau': 2.2} into one level, and restores layer pairs written as 'i-j'."""
    flat = {}
    for name, value in settings.items():
        entries = value if name in SECTIONS and isinstance(value, dict) else {name: value}
        for key, entry in entries.items():
            if key in flat:
                raise TypeError(f"Parameter '{key}' is given twice.")
            flat[key] = entry
    for name in ("alpha", "beta"):
        if isinstance(flat.get(name), dict):
            flat[name] = {_layer_pair(key): value for key, value in flat[name].items()}
    return flat


def _layer_pair(key):
    if isinstance(key, str):
        parts = key.split("-")
        if len(parts) == 2 and all(part.strip().isdigit() for part in parts):
            return tuple(int(part) for part in parts)
    return key


def _plain(value):
    """Converts numpy values and tuples to plain Python values, and copies lists and dictionaries."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {tuple(_plain(k)) if isinstance(k, tuple) else k: _plain(v) for k, v in value.items()}
    return value


def _is_int(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _scale_to_total(shape, total: int) -> list:
    """Scales layer sizes to the given total, with at least one producer per layer."""
    shape = np.asarray(shape, dtype=float)
    exact = shape / shape.sum() * total
    sizes = np.maximum(1, np.round(exact)).astype(int)
    while sizes.sum() != total:         # correct the rounding where it changes the proportions least
        step = 1 if sizes.sum() < total else -1
        error = np.where(sizes + step >= 1, step * (exact - sizes) / exact, -np.inf)
        sizes[np.argmax(error)] += step
    return [int(s) for s in sizes]


# The generated __init__ would report unknown names without a suggestion.
_dataclass_init = GenerationParams.__init__


@functools.wraps(_dataclass_init)
def _init(self, *args, **settings):
    settings = _flatten(settings)
    _check_names(settings)
    _dataclass_init(self, *args, **settings)


GenerationParams.__init__ = _init
