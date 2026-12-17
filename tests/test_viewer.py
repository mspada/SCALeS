import json
import re

import pytest

from scales import ScbConverter, SupplyChain, SupplyChainBackbone, config, generate, view
from scales.viz.viewer import _firm_data


def embedded(path):
    page = open(path, encoding="utf-8").read()
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S)[1])


@pytest.fixture
def network():
    return generate("automotive", firms=60, seed=1)


def test_all_sources_give_the_same_network(network, tmp_path):
    sources = [network, network.converter, network.to_supply_chain(duration=2), network.to_json(str(tmp_path / "saved.json"))]
    results = [embedded(view(source, str(tmp_path / f"{i}.html"), open_browser=False)) for i, source in enumerate(sources)]
    for result in results:
        assert (result["firms"], result["links"], result["path"]) == (results[0]["firms"], results[0]["links"], results[0]["path"])
    assert results[3]["name"] == "saved" and results[3]["settings"]["firms"] == 60


def test_values_agree_with_the_network_and_its_metrics(network):
    data = _firm_data(json.loads(network.converter.to_json_str()), "test")
    firms, links = data["firms"], data["links"]
    backbone = network.backbone.network
    assert len(firms["id"]) == len(backbone) and len(links["from"]) == backbone.number_of_edges()
    assert sum(firms["warehouse"]) == network.report["warehouses"]["actual"]

    # the delays along the path add up to the total lead time
    path = data["path"]
    transport = {(u, v): t for u, v, t in zip(links["from"], links["to"], links["time"])}
    total = sum(firms["time"][i] or 0 for i in path) + sum(transport[pair] for pair in zip(path, path[1:]))
    assert total == firms["ready"][path[-1]] == network.metrics.total_lead_time
    limits = [x for x in firms["limit"] + links["limit"] if x is not None]
    assert min(limits) == pytest.approx(network.metrics.max_output, rel=1e-3)


def test_network_with_cycle_is_shown_without_lead_times():
    for seed in range(50):          # networks of the original constructor can contain cycles
        converter = ScbConverter(SupplyChainBackbone(size=[5, 10, 5], alpha=1, beta=50, w=0, seed=seed), seed=seed)
        data = _firm_data(json.loads(converter.to_json_str()), "test")
        if data["notes"]:
            assert data["path"] == [] and set(data["firms"]["ready"]) == {None} and len(data["links"]["from"]) > 0
            return
    pytest.fail("no network with a cycle found")


def test_page_is_self_contained_and_safe(network, tmp_path):
    source = tmp_path / "<script>alert(1)<" / "x.json"
    source.parent.mkdir(parents=True)
    path = view(network.to_json(str(source)), str(tmp_path / "page"), open_browser=False)
    page = open(path, encoding="utf-8").read()
    assert path.endswith("page.html") and "__NETWORK_DATA__" not in page
    assert not re.search(r'(src|href)="', page)     # nothing is loaded from elsewhere
    data = json.loads(network.converter.to_json_str())
    (tmp_path / "evil.json").write_text(json.dumps({**data, "generation": {"params": {"general": {"seed": "</script><b>"}}}}))
    page = open(view(str(tmp_path / "evil.json"), str(tmp_path / "evil.html"), open_browser=False), encoding="utf-8").read()
    assert "</script><b>" not in page


def test_default_location_and_invalid_input(network, tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    monkeypatch.setattr(config, "output_root", lambda: tmp_path)
    assert network.view() == str(tmp_path / "networks" / "viewer" / "supply_chain.html")
    assert len(opened) == 1 and opened[0].startswith("file://")
    with pytest.raises(TypeError, match="view\\(\\) needs"):
        view(42)
    (tmp_path / "other.json").write_text('{"nodes": {"factory": {}}, "edges": []}')
    with pytest.raises(ValueError, match="'factory' is not a node name"):
        view(str(tmp_path / "other.json"), open_browser=False)
