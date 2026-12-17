# Changelog

## Unreleased

- New: `generate()` runs stages 1 and 2 in one call and reports requested and actual properties.
- New: `GenerationParams` holds all generation parameters in one validated object that can be saved and loaded. Plain-language
  settings `firms`, `tiers` and `suppliers_per_firm` are available next to the parameters of the paper.
- New: profiles with sources for every value: `automotive` (structure from published data) and the generic shapes `serial`,
  `convergent`, `divergent` and `double_pyramid`. Own profiles can be loaded from JSON files.
- New: `calibrate()` adjusts parameters until generated networks have given properties, such as a total lead time.
- New: `view()` writes a supply chain as an interactive HTML page: firms by layer, details on click, chains, the longest lead
  time path, bottlenecks, search and filters. It works for `generate()`, `ScbConverter`, `SupplyChain` and saved JSON files.
- New: `generate(...).metrics` with structure, time, capacity and cost figures. The printed report warns when `duration` is
  shorter than the total lead time and when the capacities cannot meet the demand.
- Much faster JSON export of large networks (the results are unchanged).
- Fixed: GLPK failed on networks in which a raw material producer has a supplier in its own layer (an input storage without
  capacity was written as `inf`).
- New: `connectivity="repair"` links producers without supplier or customer instead of deleting them, so layers keep their
  requested size. It is the default of `generate()`.
- Networks from `generate()` have no circular supply relationships: links within a layer go in one direction only.
- `SupplyChainBackbone` accepts `connectivity`, `suppliers_per_firm`, `max_attempts`, `link_same_index` and
  `one_way_layers`. Without them, its results are unchanged.
- `ScbConverter.to_json()` accepts `metadata`.

## 0.2.0

New version: massively updated, better documented and refactored.

### Model
- Warehouses with direction-specific multipliers `betawin` / `betawout` (paper §2.3).
- Truncated power-law weights with configurable cut-offs `kc` (paper §2.1).
- One input storage per incoming backbone edge; production rules, capacities, costs and delays drawn from the
  distributions of paper §3.5 (`scales/conversion/parameters.py`).
- LP model with `BACKORDER`, `GENERATION` and `ABSORPTION` slack variables, restricted per node type
  (`scales/model/lp/supplychain-lp-model.mod`).
- Time-varying and per-node supply and demand (scalar, 1D or 2D).
- Diagnostics: LP constraint reports (PDF), flow and slack-variable tables (CSV), bottleneck detection.

### Code structure
- Installable package `scales` (`pip install -e .`) with one sub-package per pipeline stage:
  `backbone`, `conversion`, `model`, `analysis`, plus `viz`.
- Each stage writes its default output into its own folder (`networks/`, `supply_chains/`, `results/`, `temp/`),
  configurable with `scales.config.set_output_root()` or `SCALES_OUTPUT_DIR`.
- `local.py` replaced by `scales.config`: `glpsol` and `neato` are found on the PATH, or via
  `SCALES_GLPSOL` / `SCALES_NEATO`.
- `SupplyChain(...)` no longer solves on construction; call `find_optimum()` (or pass `solve=True`).
  `cost()` and `production()` still solve on demand.
- New: `SupplyChain.from_converter()`, `SupplyChain.copy()`, `SupplyChain.to_ampl_data()`.
- `find_optimum()` raises a clear error when GLPK finds no optimal solution.
- Presets (`SupplyChain.tiny_pyramid()` and others) take `supply` / `demand` and default to `demand=10`.
  The previous `demand=1e9` made the LP numerically infeasible.
- Generated AMPL data is identical between runs.
- `scikit-learn` dependency removed. `reportlab` added (LP constraint reports).
- Removed the superseded `scb.py` and `chunglu_converter.py`.
- Tests in `tests/`, runnable examples per stage in `examples/`.
