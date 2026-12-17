"""
Interactive viewer: writes a supply chain as one HTML file that opens in any browser, without server or internet access.

The page shows one mark per producer or warehouse, not the internal storages. Its code is in viewer.html.
"""

import json
import re
import webbrowser
from pathlib import Path
from string import ascii_uppercase

import networkx as nx

from .. import config

_TEMPLATE = Path(__file__).with_name("viewer.html")
_NODE_NAME = re.compile(r"([A-Z])(\d+)(\(.+\))")
_UNLIMITED = 1e9        # stands for "no limit" in the JSON files


def view(supply_chain, filename: str = None, open_browser: bool = True) -> str:
    """
    Writes an interactive view of a supply chain and opens it in the browser. Returns the path of the HTML file.
    - `supply_chain`: the result of `generate`, an ScbConverter, a SupplyChain, or the path of a supply chain JSON file.
    - `filename` (str): default is networks/viewer/<name of the JSON file, or supply_chain>.html.
    - `open_browser` (bool): set to False to only write the file.
    """
    data, name = _load(supply_chain)
    page = _TEMPLATE.read_text(encoding="utf-8")
    content = json.dumps(_firm_data(data, name), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    path = Path(filename) if filename else config.networks_dir("viewer") / f"{name}.html"
    if path.suffix != ".html":
        path = path.with_name(path.name + ".html")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page.replace("__NETWORK_DATA__", content), encoding="utf-8")
    if open_browser:
        webbrowser.open(path.resolve().as_uri())
    return str(path)


def _load(supply_chain) -> tuple:
    """Returns the content of the JSON format and a name for the page."""
    if isinstance(supply_chain, (str, Path)):
        with open(supply_chain, encoding="utf-8") as file:
            return json.load(file), Path(supply_chain).stem
    if hasattr(supply_chain, "converter"):                      # GeneratedSupplyChain
        data = json.loads(supply_chain.converter.to_json_str())
        return {**data, "generation": {"params": supply_chain.params.to_dict()}}, "supply_chain"
    if hasattr(supply_chain, "to_json_str"):                    # ScbConverter
        return json.loads(supply_chain.to_json_str()), "supply_chain"
    if hasattr(supply_chain, "nodes") and hasattr(supply_chain, "edges"):       # SupplyChain
        return {"nodes": supply_chain.nodes, "edges": supply_chain.edges}, "supply_chain"
    raise TypeError("view() needs the result of generate(), an ScbConverter, a SupplyChain or the path of a JSON file, "
                    f"not {type(supply_chain).__name__}.")


def _static_network(data: dict) -> nx.DiGraph:
    """Restores the network of ScbConverter from the JSON format."""
    def node_of(name):
        match = _NODE_NAME.fullmatch(name)
        if not match:
            raise ValueError(f"'{name}' is not a node name of a SCALeS supply chain (expected for example 'B14(I0)').")
        return ascii_uppercase.index(match[1]), int(match[2]), match[3]

    static = nx.DiGraph()
    for name, attributes in data["nodes"].items():
        X, n, part = node_of(name)
        rules = {int(node_of(key)[2][2:-1]): amount for key, amount in attributes.get("rule", {}).items()}
        static.add_node((X, n, part), storage=attributes.get("storage_cap"), prod_rules={(X, n): rules})
    for edge in data["edges"]:
        cap = edge["cap"] if edge["cap"] < _UNLIMITED else float("inf")
        static.add_edge(node_of(edge["from"]), node_of(edge["to"]), time=edge["time"], cost=edge["cost"], cap=cap)
    return static


def _firm_data(data: dict, name: str) -> dict:
    """Summarises the network per firm. Lists of `firms` and `links` have one entry per firm or link."""
    from ..generation.metrics import final_storages, needed_volumes, ready_times

    static = _static_network(data)
    notes = []
    try:
        ready, decisive = ready_times(static)
        needed = needed_volumes(static)
    except nx.NetworkXUnfeasible:
        ready, decisive, needed = {}, {}, {}
        notes.append("Some firms supply each other in a circle, so lead times and output limits cannot be calculated.")

    order = sorted({node[:2] for node in static})
    index = {firm: i for i, firm in enumerate(order)}
    firms = {key: [] for key in ("id", "layer", "warehouse", "time", "cost", "cap", "ready", "need", "limit", "storage", "raw")}
    for X, n in order:
        production = static.get_edge_data((X, n, "(PI)"), (X, n, "(PO)"))
        hub = (X, n, "(PO)") if production else (X, n, "(W)")
        volume = needed.get(((X, n, "(PI)"), hub)) if production else None
        final = static.nodes.get((X, n, "(O0)"), {}) if hub in static and not _customers(static, X, n) else {}
        raw = static.nodes.get((X, n, "(PI)"), {}).get("prod_rules", {}).get((X, n), {}).get(0) if X == 0 else None
        values = {
            "id": f"{ascii_uppercase[X]}{n}", "layer": X, "warehouse": int(not production),
            "time": production and production["time"], "cost": production and production["cost"], "cap": production and production["cap"],
            "ready": ready[hub][0] if hub in ready else None, "need": volume,
            "limit": production["cap"] / volume if volume else None,
            "storage": static.nodes[hub].get("storage") if not production and hub in static else final.get("storage"),
            "raw": raw,
        }
        for key, value in values.items():
            firms[key].append(_short(value))

    links = {key: [] for key in ("from", "to", "amount", "time", "cost", "cap", "limit", "out_storage", "in_storage")}
    for u, v, d in static.edges(data=True):
        if u[:2] == v[:2]:
            continue
        volume = needed.get((u, v))
        consumer = static.nodes.get((*v[:2], "(PI)"), {}).get("prod_rules", {}).get(v[:2], {})
        values = {
            "from": index[u[:2]], "to": index[v[:2]],
            "amount": consumer.get(int(v[2][2:-1])) if v[2].startswith("(I") else None,
            "time": d["time"], "cost": d["cost"], "cap": d["cap"], "limit": d["cap"] / volume if volume else None,
            "out_storage": static.nodes[u].get("storage"), "in_storage": static.nodes[v].get("storage"),
        }
        for key, value in values.items():
            links[key].append(_short(value))

    path = []                                                   # firms on the path that sets the total lead time
    if ready:
        node = max(final_storages(static), key=lambda end: ready[end])
        while node is not None:
            if not path or path[-1] != index[node[:2]]:
                path.append(index[node[:2]])
            node = decisive.get(node)
    params = data.get("generation", {}).get("params", {})
    settings = {key: value for section in ("general", "backbone", "conversion", "simulation") for key, value in params.get(section, {}).items()
                if value is not None and key != "weights"}
    return {"name": name, "layers": max(X for X, _ in order) + 1, "firms": firms, "links": links, "path": path[::-1],
            "settings": settings, "notes": notes}


def _customers(static, X, n) -> bool:
    return any(v[:2] != (X, n) for v in static.successors((X, n, "(O0)"))) if (X, n, "(O0)") in static else False


def _short(value):
    """Four significant digits are enough for display and keep the file small. Unlimited capacities become None."""
    if isinstance(value, float):
        return None if value in (float("inf"), float("-inf")) else float(f"{value:.4g}")
    return value
