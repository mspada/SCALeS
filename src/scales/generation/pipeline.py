"""
generate(): from parameters to a static supply chain (stages 1 and 2) in one call.
"""

import secrets
from typing import Union

import numpy as np

from ..backbone import SupplyChainBackbone
from ..conversion import ScbConverter
from ..model import SupplyChain
from .metrics import Metrics
from .params import GenerationParams, SECTIONS


def generate(params: Union[GenerationParams, str] = None, **settings) -> "GeneratedSupplyChain":
    """
    Generates a supply chain. All settings are optional; see `GenerationParams` for the full list.

        generate(firms=200, tiers=5, suppliers_per_firm=3, seed=1)
        generate(size=[10, 20, 10, 1], beta={(2, 3): 10}, t_cost_base=80)
        generate("automotive", firms=500)                                    values of an industry, see `Profile`
        generate(params, seed=2)                                            same parameters, other seed

    Compared with calling SupplyChainBackbone directly, layers keep their requested size by default (connectivity='repair'),
    links within a layer never form a cycle, and producers with the same index in different layers can be linked.
    """
    return build(resolve_params(params, settings))


def resolve_params(params: Union[GenerationParams, str, None], settings: dict) -> GenerationParams:
    """Combines a parameter object or profile name with additional settings."""
    if isinstance(params, str):
        params = GenerationParams.from_profile(params)
    if params is None:
        params = GenerationParams(**settings)
    elif not isinstance(params, GenerationParams):
        raise TypeError(f"params must be a GenerationParams object or the name of a profile, not {type(params).__name__}.")
    elif settings:
        params = params.with_(**settings)
    return params


def build(params: GenerationParams, backbone: SupplyChainBackbone = None) -> "GeneratedSupplyChain":
    """Runs stages 1 and 2. An existing `backbone` with the same backbone parameters and seed is used instead of a new one."""
    # Always store the seeds, so that every result can be reproduced.
    seed = params.seed if params.seed is not None else secrets.randbits(32)
    conversion_seed = params.conversion_seed
    if conversion_seed is None:
        # not `seed` itself: both stages would then use the same random numbers
        conversion_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0])
    params = params.with_(seed=seed, conversion_seed=conversion_seed)

    if backbone is None:
        backbone = SupplyChainBackbone(**_backbone_arguments(params))
    emptied = [X for X, size in enumerate(_producers_per_layer(backbone)) if size == 0]
    if emptied:
        raise RuntimeError(f"Pruning removed every producer of layer(s) {emptied}. Increase beta or use connectivity='repair'.")
    converter = ScbConverter(backbone, seed=conversion_seed, **_section(params, "conversion"))

    return GeneratedSupplyChain(params, backbone, converter)


class GeneratedSupplyChain:
    """
    The result of `generate`.
    - params (GenerationParams): the parameters used, including the seeds.
    - backbone (SupplyChainBackbone), converter (ScbConverter): the results of stages 1 and 2, for example for drawing.
    - report (dict): requested and actual properties. `print(result)` shows them as text.
    - metrics (Metrics): more properties such as total_lead_time, see METRICS. `print(result.metrics)` shows all of them.
    """

    def __init__(self, params: GenerationParams, backbone: SupplyChainBackbone, converter: ScbConverter):
        self.params, self.backbone, self.converter = params, backbone, converter
        self.report = _report(params, backbone)
        self.metrics = Metrics(backbone, converter._supplychain)

    def to_json(self, filename: str = None) -> str:
        """
        Writes the static supply chain and its generation parameters to a JSON file and returns the path.
        Default is supply_chains/supply_chain.json. `GenerationParams.from_json` reads the parameters back.
        """
        from .. import __version__
        generation = {"scales_version": __version__, "params": self.params.to_dict(), "report": self.report}
        return self.converter.to_json(filename, metadata={"generation": generation})

    def to_supply_chain(self, **overrides) -> SupplyChain:
        """Builds the dynamic model (stage 3) with duration, supply and demand from the parameters. Does not solve it."""
        return SupplyChain.from_converter(self.converter, **{**_section(self.params, "simulation"), **overrides})

    def view(self, filename: str = None, open_browser: bool = True) -> str:
        """Opens an interactive view in the browser and returns the path of its HTML file. See `scales.view`."""
        from ..viz import view
        return view(self, filename, open_browser)

    def __str__(self) -> str:
        r = self.report
        suppliers = r["suppliers_per_firm"]
        wanted = f" (requested {suppliers['requested']:g})" if suppliers["requested"] is not None else ""
        lines = [
            f"Supply chain with {sum(r['layer_sizes']['actual'])} producers in {len(r['layer_sizes']['actual'])} layers, seed {self.params.seed}",
            f"  producers per layer   {r['layer_sizes']['actual']} (requested {r['layer_sizes']['requested']})",
            f"  suppliers per firm    {suppliers['actual']:.2f}{wanted}",
            f"  warehouses            {r['warehouses']['actual']} (requested {r['warehouses']['requested']})",
            "  beta                  " + (f"{r['beta']:.3g}" if r["beta"] is not None else "set per layer pair")
            + (" (chosen for suppliers_per_firm)" if suppliers["requested"] is not None else ""),
            f"  links                 {r['links']}, of which {r['repaired_links']} added by repair",
        ]
        lead_time, duration = self.metrics.total_lead_time, self.params.duration
        late = f" (duration={duration} is too short: final products are not finished in time)" if lead_time >= duration else ""
        lines.append(f"  total lead time       {lead_time} time steps{late}")
        output, demand = self.metrics.max_output, float(np.mean(self.params.demand))
        short = f" (the capacities cannot meet the demand of {demand:g})" if output < demand else ""
        lines.append(f"  maximum output        {output:.3g} per final product and time step{short}")
        return "\n".join(lines)


def _section(params: GenerationParams, section: str) -> dict:
    assert section in SECTIONS
    return params.to_dict()[section]


def _backbone_arguments(params: GenerationParams) -> dict:
    """Translates the parameters into the arguments of SupplyChainBackbone, with explicit values for every layer (pair)."""
    n_layers = len(params.layer_sizes)

    def per_layer(value):
        return list(value) if isinstance(value, list) else [value] * n_layers

    # SupplyChainBackbone ignores gamma and delta when alpha is one number, so the full dictionary is computed here.
    delta = per_layer(params.delta)
    scale = 1.0 if isinstance(params.alpha, dict) else params.alpha
    alpha = {(i, j): scale * (delta[i] if i == j else float(np.exp(params.gamma * (1 + i - j))))
             for i in range(n_layers) for j in range(i, n_layers)}
    if isinstance(params.alpha, dict):
        alpha.update(params.alpha)

    arguments = dict(seed=params.seed, alpha=alpha, connectivity=params.connectivity, w=params.w, link_same_index=True, one_way_layers=True)
    if params.weights is not None:
        arguments["weights"] = params.weights
    else:
        arguments.update(size=params.layer_sizes, tau=[float(t) for t in per_layer(params.tau)])
        if params.kc is not None:
            arguments["kc"] = per_layer(params.kc)
    if params.beta is not None:
        arguments["beta"] = params.beta
    if params.suppliers_per_firm is not None:
        arguments["suppliers_per_firm"] = params.suppliers_per_firm
    if params.connectivity == "regenerate":
        arguments.update(vratio=per_layer(params.vratio), max_attempts=params.max_attempts)
    for name in ("betawin", "betawout"):
        if getattr(params, name) is not None:
            arguments[name] = getattr(params, name)
    return arguments


def _producers_per_layer(backbone: SupplyChainBackbone) -> list:
    sizes = [0] * len(backbone.original_size())
    for (X, _), kind in backbone.network.nodes(data="type"):
        sizes[X] += kind == 'P'
    return sizes


def _report(params: GenerationParams, backbone: SupplyChainBackbone) -> dict:
    kind = dict(backbone.network.nodes(data="type"))
    sizes = _producers_per_layer(backbone)
    links = sum(kind[u] == kind[v] == 'P' for u, v in backbone.network.edges)
    supplied = sum(kind[u] == kind[v] == 'P' and v[0] > 0 for u, v in backbone.network.edges)
    pinned = params.beta if isinstance(params.beta, dict) else {}
    free_beta = [b for pair, b in backbone._beta.items() if pair not in pinned]
    return {
        "layer_sizes": {"requested": params.layer_sizes, "actual": sizes},
        "suppliers_per_firm": {"requested": params.suppliers_per_firm, "actual": supplied / sum(sizes[1:])},
        "warehouses": {"requested": int(params.w * sum(sizes)), "actual": sum(k == 'W' for k in kind.values())},
        "beta": float(free_beta[0]) if free_beta else None,
        "links": links,
        "repaired_links": backbone.repaired_links,
    }
