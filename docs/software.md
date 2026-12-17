# SCALeS software reference

This document is the software supplement of the paper (§5 "Software supplement"). It describes how the reference
implementation is organised and which data structures it uses. The theory behind each step is described in the
paper; the section numbers below refer to it.

## Pipeline and package layout

The code follows the two steps of the paper (backbone, then quantitative supply chain), followed by optimisation
and analysis. Every stage can be used on its own and writes its default output to its own folder:

| Stage | Class | Paper | Package | Default output |
| --- | --- | --- | --- | --- |
| 1. Backbone | `SupplyChainBackbone` | §2, Algorithms 1-3 | `scales/backbone/` | `networks/backbones/` |
| 2. Conversion | `ScbConverter` | §3.1-3.5 | `scales/conversion/` | `supply_chains/` (JSON), `networks/supply_chains/` |
| 3. Dynamic flow model | `SupplyChain` | §3 | `scales/model/` | `networks/dynamic/`, `results/lp/`, `results/diagnostics/` |
| 4. Analysis | `SupplyChainPerturber`, `SupplyChainAnalyser` | §4 | `scales/analysis/` | `results/perturbation/` |

```text
src/scales/
├── config.py               binary discovery (glpsol, neato) and output folders
├── backbone/
│   ├── generator.py        SupplyChainBackbone: layered Chung-Lu with truncated power law (Alg. 1), pruning (Alg. 2)
│   ├── warehouse.py        warehouse injection with split β (Alg. 3, §2.3)
│   └── connectivity.py     repair as an alternative to pruning, choice of β for a given density
├── conversion/
│   ├── converter.py        ScbConverter: backbone → static network (Fig. 5, 8) → JSON
│   └── parameters.py       one function per distribution of §3.5
├── generation/
│   ├── params.py           GenerationParams: all parameters, validated, as one object
│   ├── profile.py          Profile: parameter values of an industry with their sources
│   ├── profiles/           built-in profiles (JSON)
│   ├── pipeline.py         generate(): stages 1 and 2 in one call
│   ├── metrics.py          measurable properties of a generated supply chain
│   └── calibration.py      calibrate(): parameters for given properties
├── model/
│   ├── supplychain.py      SupplyChain: time expansion (Fig. 6, 7), parameter getters/setters, cost/production
│   ├── ampl.py             export of the dynamic network as AMPL data
│   ├── solver.py           running glpsol and reading the solution
│   └── lp/supplychain-lp-model.mod   the LP model
├── analysis/
│   ├── perturber.py        binomial arc deletion, normal noise on costs and capacities
│   ├── analyser.py         repeated perturbation experiments and plots
│   ├── bottlenecks.py      stoichiometric bottleneck ranking
│   └── diagnostics.py      LP constraint reports, flow and slack-variable tables
└── viz/
    ├── viewer.py           view(): interactive HTML page of a static network
    ├── viewer.html         the page itself (layout, drawing, interaction), without external libraries
    ├── visualiser.py       NetworkVisualizer (png, svg, dot, window)
    └── drawing.py          drawings of the static and dynamic SupplyChain networks
```

`SupplyChain` combines `model/ampl.py`, `analysis/diagnostics.py` and `viz/drawing.py` as mixins. All their
methods are therefore available directly on a `SupplyChain` instance.

## Configuration

`glpsol` (GLPK) is needed to solve the LP and `neato` (Graphviz) only for `SupplyChain.draw_dynamic()`. They are
looked up on the `PATH`. To use other locations, set the environment variables `SCALES_GLPSOL` / `SCALES_NEATO` or
call `scales.config.set_glpsol(path)` / `set_neato(path)`.

Default outputs go below the current working directory. To change this, set `SCALES_OUTPUT_DIR` or call
`scales.config.set_output_root(path)`. Any explicit `filename` argument is used exactly as given.

## Generation parameters (`generate`, `GenerationParams`)

`generate()` takes a `GenerationParams` object, keyword arguments, or both. It returns a `GeneratedSupplyChain` with the
`params` used, the `backbone`, the `converter` and a `report`. `print(GenerationParams().describe())` lists all parameters.

**Plain-language settings** are translated into the parameters of the paper:

| Setting | Meaning | Sets |
| --- | --- | --- |
| `firms`, `tiers`, `shape` | Number of producers and layers. `shape` gives the relative layer sizes, by default those of the car industry built into the model. `params.with_(firms=...)` scales an existing `size` and keeps its shape | `size` |
| `suppliers_per_firm` | Mean number of suppliers of producers above layer 0. This is an expected value, so single instances vary around it. Warehouses are not counted. Entries of a `beta` dictionary stay fixed | `beta` |

**`connectivity`** decides what happens to producers without a supplier or customer:

| Value | Behaviour |
| --- | --- |
| `"repair"` (default) | They get the missing link, drawn with the model's own edge probabilities. Layers and warehouses keep their requested number. The degree distribution differs from the paper: no producer has degree 0, and at low densities many links come from the repair (see `repaired_links` in the report) |
| `"prune"` | They are deleted (§2.2, Algorithm 2), so layers become smaller than requested |
| `"regenerate"` | As `"prune"`, repeated until each layer keeps the fraction `vratio`, with at most `max_attempts` attempts |

**Links within a layer** (`delta`) follow a random order of the layer's producers and warehouses, so a supplier never
depends on its own customer. Published automotive networks have (almost) no cycles either (see the `automotive` profile).
Every supplier delivers a required input, so producers in such a cycle could never start. Two
producers are linked with the same probability as in the paper; only the direction is restricted.

**Profiles** (`Profile`, `generate("automotive")`) are JSON files in `generation/profiles/`, or anywhere else when loaded by
path. Every value can have a `source` and a `note`; values without a source are marked as such when the profile is printed:

```json
{
  "description": "My industry",
  "parameters": {
    "shape": {"value": [50, 30, 10, 2], "source": ["survey"], "note": "Firms per tier in 2025"},
    "t_cost_base": {"value": 80}
  },
  "reference_data": {"total_lead_time": {"value": 40, "unit": "days", "source": ["survey"]}},
  "sources": {"survey": {"citation": "...", "url": "..."}},
  "limitations": ["..."]
}
```

Parameters that are not listed keep the defaults of the model. `reference_data` holds published figures that no parameter sets
directly. The generator does not use them; they are there to compare results with. To add a built-in profile, put its file into
`generation/profiles/`.

**Metrics** (`generate(...).metrics`) are measurable properties of one network. `METRICS` describes all of them, and
`print(result.metrics)` shows their values. `total_lead_time` is the time until the final product that takes longest is finished
when every input has to be made first. It grows with the number of firms: the production delay depends on the number of
suppliers, so an OEM with 200 suppliers alone needs about 100 time steps with the default parameters.

**Calibration** (`calibrate(params, targets, ...)`) multiplies parameters by a factor until the average over several networks
(`networks=20`) is within `tolerance` (5 %) of the targets:

| Target | Adjusted by default |
| --- | --- |
| `links_per_firm`, `suppliers_per_firm` | `suppliers_per_firm` |
| `average_path_length` | `gamma` |
| `hub_share` | `tau` |
| `production_time` | `pdelay_l`, `pdelay_c` |
| `transport_time`, `transport_share` | `t_layer_penalty` |
| `total_lead_time` | `pdelay_l`, `pdelay_c`, `t_layer_penalty` |
| `production_cost` | `pcost_base` |
| `transport_cost` | `t_cost_base` |

- `vary={"total_lead_time": "pdelay_l"}` selects other parameters. Parameters of two targets may overlap but not be identical.
- With a profile, `targets` can be a list of names from its `reference_data`: `calibrate("automotive", ["total_lead_time"])`.
- The result holds the calibrated `params`, the averages before and after, and a check with networks that were not used for the
  calibration. Single networks vary around the average.
- Not every target can be reached. Every delay is at least one time step, for example, which sets a lower limit for the lead
  time. `calibrate()` then issues a warning and returns the closest result it found.
- Results depend on the size of the network, so calibrate with the number of firms that you generate later.
- The model has no unit of time. To use data in days, let one time step stand for one day, and set `duration` accordingly.

**Differences from calling the classes directly.** `SupplyChainBackbone` and `ScbConverter` behave as before, so earlier
seeds give the same results. `generate()` gives other instances for the same seed, because:
- it repairs instead of pruning by default;
- producers with the same index in different layers can be linked (`A0 → B0`), which `SupplyChainBackbone` excludes;
- links within a layer cannot form cycles, which happens in `SupplyChainBackbone`, above all in large networks;
- one number for `alpha` scales the effects of `gamma` and `delta` instead of replacing them;
- stage 2 uses its own seed (`conversion_seed`), derived from `seed`. Set it to vary costs and delays on a fixed structure.

## Interactive viewer (`view`)

`view(x)` accepts the result of `generate()`, an `ScbConverter`, a `SupplyChain` or the path of a JSON file. It writes one HTML
file (default `networks/viewer/`) and opens it, unless `open_browser=False`. The file contains the data of the network.

- The page shows firms, not the internal storages. Their capacities appear in the details of a firm.
- **Show** selects the firms: all, the best connected ones of every layer, the longest lead time path, or the chain of the selected
  firm up to a number of steps. The selection is part of the address (`#firm=B14&show=chain`), so a view can be bookmarked.
- **Colour** shows a property of the firms. Drag over the bars of the legend to filter by its value.
- "Output limit" is the number of units of every final product per time step that a capacity allows (see `max_output`).
- Delays, costs and capacities come from the static network. Results of the optimisation are not shown yet.
- For networks with circular supply relationships, which only `SupplyChainBackbone` used directly can create, lead times and
  output limits are left out.

## Data structures

### Backbone (`SupplyChainBackbone.network`, a `networkx.DiGraph`)

- **Vertex**: a tuple `(X, n)`, where `X` is the layer index (0 = raw materials, L-1 = final producers/OEM) and `n` is
  the index within the layer. Vertices are labelled `A0`, `B12`, … in drawings (layer letter + index). Use
  `get_node_from_label("B12")` to get the tuple.
- **Vertex attributes**: `layer`, `weight`, `top_layer`, `bot_layer`, `type` (`'P'` production or `'W'` warehouse)
  and, for warehouses, `w_id`.
- **Edges** `((X, n), (Y, m))` always point from the lower to the higher layer (or stay within a layer) and carry no
  attributes.

To add attributes to a vertex or an edge:
```python
backbone.network.nodes[(X, n)]['new_attribute'] = value
backbone.network.edges[(X, n), (Y, m)]['time_delay'] = 5
```

### Static supply chain (`ScbConverter`, JSON file)

Every production vertex `P` becomes the nodes `P(I0)…P(Ik)` (one input storage per incoming edge), `P(PI)`
(production input, which carries the production rule), `P(PO)` (production output) and `P(O0)…P(Om)` (one output
storage per consumer). A warehouse vertex `W` becomes a single node `W(W)`.

The JSON file has these main keys:
- `nodes`: `{name: {"type", "rule", "layer", "storage_cap"?, "backbone_id"}}`, where `type` is one of
  `MATERIAL` (input storage in layer 0, receives supply), `OEM` (output storage in the top layer, receives demand),
  `LOCAL_STORAGE`, `PRODUCTION_INPUT`, `PRODUCTION_OUTPUT` or `WAREHOUSE`. `rule` maps every input storage of a
  `PRODUCTION_INPUT` node to the number of units needed per output unit (§3.1).
- `edges`: a list of `{"from", "to", "cost", "cap", "time", "backbone_id"}`. Arcs between storages of different
  vertices are transport arcs (§3.5.6-3.5.8). The `PI → PO` arc is the production arc (§3.5.2-3.5.4).
- `generation` (only for `generate()`): the `params`, the `report` and the `scales_version`. Stage 3 ignores it.

#### Known issue: links between OEMs

`ScbConverter` gives every output storage in the top layer the type `OEM`, and every `OEM` node receives the full demand. If
the top-layer producer `D0` supplies `D1` (a link within the top layer, see `delta`), the storage `D0(O0)` that ships to `D1`
is therefore also treated as a final product. An OEM that supplies two others receives the demand twice. An OEM that supplies
others also has no separate output storage for its own final product.

This affects networks with at least two OEMs, from `SupplyChainBackbone` and from `generate()`. It is not fixed yet, because a
fix changes existing instances. To avoid it, allow no links within the top layer, for example with
`delta=[0.05, 0.05, 0.05, 0]` for four layers.

#### Known issue: capacities and demand

With the default parameters, the capacities cannot meet the default demand of 10 units per time step. Of 40 networks each from
the `automotive` (30, 100 and 500 firms) and `serial` profiles and the default settings (100 firms), none could. The median
`max_output` of `automotive` is 0.19 units per time step with 30 firms and 0.0175 with 100. The dynamic model is still solved,
but most of the demand remains as `backorder`.

The reason is that production capacity depends on the number of customers (§3.5.2), while the volume needed depends on the bills
of materials, which multiply from layer to layer (§3.5.1). With the Zipf exponent `a=2`, very large quantities are common.
`max_output` in the report of `generate()` shows the limit of a network. It can be raised with a larger `c_base` (proportionally)
or a larger `a` (smaller quantities), or `demand` can be set below it.

### Dynamic network (`SupplyChain._network`)

Every static node `name` is replicated for each time step: `(name, t)` for `t = 0 … duration-1`. An arc with delay
`d` connects `(u, t)` to `(v, t+d)`. Storage nodes additionally connect `(u, t)` to `(u, t+1)`, with the node's
`storage_cap` as capacity. After `find_optimum()`, arcs carry `flow`, and nodes carry `generation`, `absorption`
and `backorder`.

## Extending the model

- **New backbone features**: add keyword arguments in `SupplyChainBackbone._parse_kwargs` and the corresponding
  step in `_generate` or in a new module next to `warehouse.py`.
- **New generation parameters**: add a field to `GenerationParams`. Fields of the `conversion` and `simulation` sections are
  passed on by name; backbone parameters are translated in `_backbone_arguments` in `generation/pipeline.py`.
- **Different parameter distributions**: change or add functions in `conversion/parameters.py`; the converter
  passes its own random generator, so seeded runs stay reproducible.
- **Other solvers**: `SupplyChain.to_ampl_data()` returns the complete AMPL data for `model/lp/supplychain-lp-model.mod`,
  which any AMPL-compatible solver can read. To plug in a different solver, replace `model/solver.py`.
