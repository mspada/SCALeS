import networkx as nx
import pytest

from scales import GenerationParams, ScbConverter, SupplyChain, SupplyChainBackbone, calibrate, config, find_bottlenecks, generate
from scales.generation import METRICS
from scales.generation.calibration import DEFAULT_VARY


# ---- metrics --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("profile", ["automotive", "serial", "double_pyramid"])
@pytest.mark.parametrize("seed", range(4))
def test_lead_time_agrees_with_the_dynamic_model(profile, seed):
    result = generate(profile, firms=60, seed=seed)
    assert result.metrics.total_lead_time + 1 == result.to_supply_chain(duration=2).calculate_critical_propagation_delay()


@pytest.mark.parametrize("seed", range(4))
def test_max_output_agrees_with_the_bottleneck_analysis(seed):
    # with warehouses the two differ: find_bottlenecks orders the full amount from every supplier of a warehouse
    result = generate("automotive", firms=40, w=0, seed=seed)
    bottleneck = find_bottlenecks(result.to_supply_chain(duration=2), top_n=1, supply_limit=1e12)[0]
    assert result.metrics.max_output == pytest.approx(bottleneck["implied_max_oem"])


def test_structure_metrics():
    result = generate(firms=60, seed=1)
    firms = result.backbone.network.subgraph([n for n, kind in result.backbone.network.nodes(data="type") if kind == "P"])
    distances = [d for u, lengths in nx.all_pairs_shortest_path_length(firms) for v, d in lengths.items() if u != v]
    assert result.metrics.links_per_firm == result.report["links"] / 60
    assert result.metrics.suppliers_per_firm == result.report["suppliers_per_firm"]["actual"]
    assert result.metrics.average_path_length == pytest.approx(sum(distances) / len(distances))
    assert set(result.metrics.to_dict()) == set(METRICS) >= set(DEFAULT_VARY)


def test_report_warns_about_duration_and_capacity():
    result = generate(firms=60, seed=1, duration=5)
    assert "final products are not finished in time" in str(result)
    assert "cannot meet the demand of 10" in str(result)
    result = generate(firms=60, seed=1, duration=500, demand=1e-9)
    assert "in time)" not in str(result) and "cannot meet" not in str(result)


# ---- calibration ----------------------------------------------------------------------------------------------------

def test_calibration_reaches_two_targets_at_once():
    targets = {"total_lead_time": 44.2, "transport_share": 0.3}
    start = GenerationParams.from_profile("automotive", firms=60)
    result = calibrate(start, targets, networks=10)
    assert result.reached
    assert result.params.layer_sizes == start.layer_sizes and result.params.tau == start.tau

    # averages of networks generated with the result, independently of calibrate()
    metrics = [generate(result.params, seed=1000 + s).metrics for s in range(40)]
    for name, target in targets.items():
        assert sum(getattr(m, name) for m in metrics) / 40 == pytest.approx(target, rel=0.15)


@pytest.mark.parametrize("target, value", [
    ("links_per_firm", 3), ("suppliers_per_firm", 5), ("hub_share", 0.3), ("production_time", 6), ("transport_time", 5),
    ("production_cost", 500), ("transport_cost", 20), ("average_path_length", 1.65),
])
def test_every_target_can_be_calibrated(target, value):
    result = calibrate(None, {target: value}, firms=50, networks=5)
    assert result.reached and result.start[target] != pytest.approx(value, rel=0.01)


def test_calibration_is_reproducible_and_keeps_seeds():
    first, second = (calibrate(None, {"production_cost": 500}, firms=30, networks=5, seed=3) for _ in range(2))
    assert first.params == second.params and first.params.seed == 3


def test_unreachable_target_warns_and_does_not_spoil_the_others():
    with pytest.warns(UserWarning, match="did not reach total_lead_time"):
        result = calibrate(None, {"total_lead_time": 2, "production_cost": 400}, firms=30, networks=5)
    assert not result.reached and result.within_tolerance("production_cost")
    assert "NOT REACHED" in str(result)


def test_targets_from_the_reference_data_of_a_profile():
    result = calibrate("automotive", ["total_lead_time"], firms=40, networks=5)
    assert result.targets == {"total_lead_time": 44.2}
    with pytest.raises(ValueError, match="no reference data for"):
        calibrate("automotive", ["production_cost"])


def test_vary_selects_the_parameters():
    result = calibrate(None, {"production_time": 6}, vary={"production_time": "pdelay_c"}, firms=30, networks=5)
    assert result.params.pdelay_l == 1.0 and result.params.pdelay_c > 0.5


@pytest.mark.parametrize("arguments, message", [
    ({"targets": {}}, "at least one"),
    ({"targets": ["total_lead_time"]}, "name of a profile"),
    ({"targets": {"max_output": 10}}, "cannot be a target"),
    ({"targets": {"hub_share": 0}}, "greater than 0"),
    ({"targets": {"links_per_firm": 3, "suppliers_per_firm": 3}}, "same parameters"),
    ({"targets": {"hub_share": 0.2}, "vary": {"hub_share": "size"}}, "cannot be adjusted"),
    ({"targets": {"hub_share": 0.2}, "vary": {"hub_share": "kc"}}, "no value to start from"),
    ({"targets": {"hub_share": 0.2}, "vary": {"transport_cost": "a"}}, "not one of the targets"),
    ({"targets": {"hub_share": 0.2}, "networks": 1}, "at least 2"),
])
def test_invalid_arguments(arguments, message):
    with pytest.raises(ValueError, match=message):
        calibrate(None, **arguments)


# ---- storages without capacity --------------------------------------------------------------------------------------

@pytest.mark.skipif(not config.has_glpsol(), reason="glpsol not installed")
def test_raw_material_producer_with_supplier_in_its_layer_can_be_solved():
    backbone = SupplyChainBackbone(size=[3, 1], weights=[[1, 1, 1], [1]], alpha=1, beta=1000, w=0, seed=1)
    sc = SupplyChain.from_converter(ScbConverter(backbone, seed=1), duration=15)
    assert any("storage_cap" not in node for node in sc._baseNetwork.nodes.values() if node["type"] in ("MATERIAL", "LOCAL_STORAGE"))
    assert "inf" not in sc.to_ampl_data()
    sc.find_optimum()
