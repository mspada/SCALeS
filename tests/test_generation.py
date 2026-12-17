import inspect
import json

import networkx as nx
import numpy as np
import pytest

from scales import GenerationParams, Profile, ScbConverter, SupplyChain, SupplyChainBackbone, generate


def producers(result):
    return [n for n, kind in result.backbone.network.nodes(data="type") if kind == "P"]


# ---- parameters -----------------------------------------------------------------------------------------------------

def test_conversion_defaults_match_the_converter():
    signature = inspect.signature(ScbConverter.__init__).parameters
    for name, value in GenerationParams().to_dict()["conversion"].items():
        assert signature[name].default == value, name


def test_unknown_name_suggests_the_right_one():
    with pytest.raises(TypeError, match="Did you mean 'beta'"):
        GenerationParams(betta=5)
    with pytest.raises(TypeError, match="connectivity"):
        generate(prune=True)


@pytest.mark.parametrize("settings", [
    dict(tau=1), dict(tau="a"), dict(tau=[2.5, 2.5]), dict(delta=2), dict(gamma=-1), dict(w=-0.1), dict(sigma=None),
    dict(alpha=True), dict(beta=float("nan")), dict(beta={(3, 2): 1}), dict(beta={(0, 4): 1}), dict(alpha={(0, 1): 2}),
    dict(size=[]), dict(shape=[]), dict(shape=[1]), dict(shape=[1, 0, 2]), dict(shape=[1] * 5, firms=4), dict(size=[5]), dict(size=1000), dict(size=[3, 0, 2]), dict(size=[2] * 27), dict(tiers=27), dict(tiers=1),
    dict(firms=3, tiers=4), dict(firms=2), dict(firms=2.5), dict(seed=-1), dict(seed="1"), dict(connectivity="none"),
    dict(weights=[[1, 2], []]), dict(weights=[[1, -1], [1]]), dict(duration=0), dict(demand=[]), dict(demand=[[1, 2], [1]]),
])
def test_invalid_values_raise(settings):
    with pytest.raises(ValueError):
        GenerationParams(**settings)


@pytest.mark.parametrize("settings", [
    dict(size=[3, 3], firms=10), dict(size=[3, 3], shape=[1, 1]), dict(size=[3, 3], weights=[[1], [1]]), dict(suppliers_per_firm=3, beta=2),
    dict(suppliers_per_firm=3, connectivity="prune"), dict(weights=[[1], [1]], tau=2.2), dict(vratio=0.5),
])
def test_settings_without_effect_raise(settings):
    with pytest.raises(ValueError):
        GenerationParams(**settings)


@pytest.mark.parametrize("firms, tiers", [(5, 5), (27, 3), (100, 4), (1000, 6), (5000, 26)])
def test_firms_and_tiers_are_met_exactly(firms, tiers):
    sizes = GenerationParams(firms=firms, tiers=tiers).layer_sizes
    assert len(sizes) == tiers and sum(sizes) == firms and min(sizes) >= 1


def test_with_replaces_conflicting_settings():
    params = GenerationParams(size=[10, 20, 10, 2], beta=4)
    assert params.with_(firms=84).layer_sizes == [20, 40, 20, 4]
    assert params.with_(tiers=3).layer_sizes == GenerationParams(firms=42, tiers=3).layer_sizes
    assert params.with_(suppliers_per_firm=3).beta is None
    assert params.with_(suppliers_per_firm=3).with_(beta=5).suppliers_per_firm is None
    assert GenerationParams(firms=50).with_(size=[3, 3]).layer_sizes == [3, 3]
    assert params.layer_sizes == [10, 20, 10, 2] and params.beta == 4      # the original is unchanged


def test_sections_and_numpy_values_are_accepted():
    params = GenerationParams(backbone={"tau": 2.2}, conversion={"a": 3}, demand=np.array([1, 2]))
    assert params == GenerationParams(tau=2.2, a=3, demand=[1, 2])


def test_json_round_trip(tmp_path):
    params = GenerationParams(size=[4, 6, 2], alpha={(0, 1): 0.5}, beta={(1, 2): 10, (1, 1): 1}, tau=[2.1, 2.5, 3.0], seed=3)
    assert GenerationParams.from_json(params.to_json(tmp_path / "params.json")) == params


def test_describe_lists_every_parameter():
    text = GenerationParams().describe()
    assert all(f" {name} " in text for section in GenerationParams().to_dict().values() for name in section)


# ---- generation -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_repair_keeps_all_sizes_and_connects_every_producer(seed):
    result = generate(size=[20, 40, 20, 4], beta=0.5, seed=seed)
    g = result.backbone.network
    assert result.report["layer_sizes"]["actual"] == [20, 40, 20, 4]
    assert result.report["warehouses"]["actual"] == result.report["warehouses"]["requested"] == 8
    assert result.report["repaired_links"] > 0
    for node in g:
        assert node[0] == 0 or any(u[0] < node[0] for u in g.predecessors(node))
        assert node[0] == 3 or any(v[0] > node[0] for v in g.successors(node))


@pytest.mark.parametrize("size, target", [([30, 60, 9, 1], 2.2), ([30, 60, 9, 1], 4), ([20, 40, 20, 4], 8)])
def test_suppliers_per_firm_is_met_on_average(size, target):
    actual = [generate(size=size, suppliers_per_firm=target, delta=0.2, seed=s, w=0).report["suppliers_per_firm"]["actual"]
              for s in range(60)]
    assert np.mean(actual) == pytest.approx(target, rel=0.03)


def test_suppliers_per_firm_keeps_given_beta_entries():
    result = generate(size=[10, 20, 10, 2], suppliers_per_firm=3, beta={(2, 3): 7}, seed=1)
    betas = result.backbone._beta
    assert betas[(2, 3)] == 7 and betas[(0, 1)] == betas[(1, 2)] == result.report["beta"]


def test_impossible_density_names_the_possible_range():
    with pytest.raises(ValueError, match="allows about"):
        generate(size=[3, 3, 3], suppliers_per_firm=8, seed=1)


def test_serial_chain_is_possible():
    result = generate(size=[1, 1, 1, 1], w=0, seed=1)
    assert {((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (3, 0))} <= set(result.backbone.network.edges)


def test_one_number_for_alpha_keeps_gamma_and_delta():
    assert generate(size=[5, 5, 5], alpha=0.5, delta=0.2, gamma=2, seed=1).backbone._alpha == pytest.approx(
        {(0, 0): 0.1, (1, 1): 0.1, (2, 2): 0.1, (0, 1): 0.5, (1, 2): 0.5, (0, 2): 0.5 * np.exp(-2)})


def test_prune_and_regenerate():
    pruned = generate(size=[20, 40, 20, 4], connectivity="prune", seed=1)
    assert sum(pruned.report["layer_sizes"]["actual"]) < 84
    kept = generate(size=[10, 20, 10, 2], connectivity="regenerate", beta=8, vratio=0.6, seed=1).report["layer_sizes"]
    assert all(a >= 0.6 * r for a, r in zip(kept["actual"], kept["requested"]))
    with pytest.raises(RuntimeError, match="after 5 attempts"):
        generate(size=[20, 40, 20, 4], connectivity="regenerate", beta=0.1, max_attempts=5, seed=1)


@pytest.mark.parametrize("connectivity", ["repair", "prune"])
def test_links_within_a_layer_never_form_a_cycle(connectivity):
    within = 0
    for seed in range(20):
        result = generate(size=[5, 20, 20, 3], delta=1, beta=10, w=0.3, connectivity=connectivity, seed=seed)
        g = result.backbone.network
        assert nx.is_directed_acyclic_graph(g)
        assert all(g.in_degree(node) > 0 for node in g if node[0] > 0)      # so everything is supplied from layer 0
        within += sum(u[0] == v[0] for u, v in g.edges)
    assert within > 0


def test_one_direction_keeps_the_number_of_linked_pairs():
    def linked_pairs(one_way_layers):
        return np.mean([len({frozenset(edge) for edge in SupplyChainBackbone(
            size=[30, 30], alpha={(0, 1): 0}, delta=0.3, beta=3, w=0, one_way_layers=one_way_layers, seed=s).network.edges})
            for s in range(150)])
    assert linked_pairs(True) == pytest.approx(linked_pairs(False), rel=0.05)


def test_a_result_without_seed_can_be_reproduced(output_root):
    result = generate(size=[5, 10, 5, 1])
    again = generate(GenerationParams.from_json(result.to_json()))
    assert result.params.seed is not None
    assert again.params == result.params
    assert again.converter.to_json_str() == result.converter.to_json_str()


def test_conversion_seed_changes_numbers_but_not_structure():
    a, b = (generate(size=[5, 10, 5], seed=1, conversion_seed=s) for s in (1, 2))
    assert set(a.backbone.network.edges) == set(b.backbone.network.edges)
    assert a.converter.to_json_str() != b.converter.to_json_str()


def test_json_file_works_with_the_dynamic_model(output_root):
    result = generate(size=[4, 6, 2], seed=1, duration=40, demand=5)
    path = result.to_json()
    assert set(json.loads(open(path).read())) >= {"nodes", "edges", "generation"}
    assert SupplyChain(JSONfilename=path, duration=40).size() == result.to_supply_chain().size()
    assert result.to_supply_chain().demand == 5 and result.to_supply_chain(duration=30).duration == 30


# ---- profiles -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(Profile.available()))
def test_every_built_in_profile_works(name):
    profile = Profile.load(name)
    result = generate(name, seed=1)
    assert result.params == profile.params.with_(seed=1, conversion_seed=result.params.conversion_seed)
    assert nx.is_directed_acyclic_graph(result.backbone.network)
    assert all(key in str(profile) for key in profile.parameters)


def test_automotive_values_all_have_sources():
    profile = Profile.load("automotive")
    entries = [*profile.parameters.values(), *profile.reference_data.values()]
    assert all(entry["source"] for entry in entries)
    assert {key for entry in entries for key in entry["source"]} | {"kito2014"} == set(profile.sources)


def test_automotive_matches_the_published_density():
    links = [generate("automotive", firms=200, seed=s).report["links"] / 200 for s in range(20)]
    assert np.mean(links) == pytest.approx(Profile.load("automotive").reference_data["links_per_firm"]["value"], rel=0.1)


def test_profile_can_be_changed():
    params = GenerationParams.from_profile("automotive", firms=500)
    assert params.layer_sizes == [197, 274, 28, 1]
    assert len(params.with_(tiers=5).layer_sizes) == 5 and sum(params.with_(tiers=5).layer_sizes) == 500
    assert params.with_(size=[3, 3]).layer_sizes == [3, 3]
    assert GenerationParams(size=[10, 10]).with_(shape=[1, 2, 1]).layer_sizes == [5, 10, 5]


def test_serial_profile_is_a_chain():
    assert sorted(generate("serial", seed=1).backbone.network.edges) == [((i, 0), (i + 1, 0)) for i in range(3)]


def test_own_profile_file(tmp_path):
    path = tmp_path / "mine.json"
    path.write_text(json.dumps({"description": "Mine", "parameters": {"size": {"value": [3, 5, 2]}, "beta": {"value": {"0-1": 5}}}}))
    assert generate(str(path), seed=1).params.beta == {(0, 1): 5}
    assert "(no source)" in str(Profile.load(path))


@pytest.mark.parametrize("data, message", [
    ({"parameters": {}}, "description"),
    ({"description": "", "parameters": {"tau": 2.2}}, "must be written as"),
    ({"description": "", "parameters": {"tau": {"value": 2.2, "source": ["x"]}}}, "not in"),
    ({"description": "", "parameters": {"tau": {"value": 2.2, "sourec": []}}}, "unknown entries"),
    ({"description": "", "parameters": {}, "limitation": []}, "unknown entries"),
])
def test_faulty_profiles_raise(data, message):
    with pytest.raises(ValueError, match=message):
        Profile("test", data)


def test_unknown_profile_lists_the_available_ones():
    with pytest.raises(ValueError, match="automotive"):
        generate("automotiv")


# ---- existing behaviour ---------------------------------------------------------------------------------------------

def test_direct_use_still_excludes_links_between_equal_indices():
    backbone = SupplyChainBackbone(size=[5, 5, 5], alpha=1, beta=1000, w=0, seed=1)
    assert len(backbone.network.edges) == 3 * 20 + 3 * 20
    assert all(u[1] != v[1] for u, v in backbone.network.edges)
