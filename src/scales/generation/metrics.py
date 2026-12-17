"""
Metrics: measurable properties of a generated supply chain, to compare it with published data or to calibrate parameters.
"""

from functools import cached_property

import networkx as nx

# Name -> description. Each metric is a property of `Metrics`. Times are in time steps, costs per unit.
METRICS = {
    "links_per_firm": "Links between producers, divided by the number of producers.",
    "suppliers_per_firm": "Mean number of suppliers of producers above layer 0.",
    "average_path_length": "Mean number of links on the shortest path from a producer to every producer it supplies directly or indirectly.",
    "hub_share": "Share of all other producers that the best connected producer is directly linked to.",
    "production_time": "Mean production delay of a producer.",
    "transport_time": "Mean transport delay of a link.",
    "total_lead_time": "Time from raw material to the final product that takes longest, when every input has to be made first.",
    "transport_share": "Share of transport in total_lead_time (0 to 1).",
    "max_output": "Units of every final product per time step that the capacities allow in the long run.",
    "production_cost": "Mean production cost per unit of a producer.",
    "transport_cost": "Mean transport cost per unit of a link.",
}


class Metrics:
    """Computes the metrics of one generated supply chain when they are asked for. Warehouses do not count as firms."""

    def __init__(self, backbone, static_network: nx.DiGraph):
        self._static = static_network
        producers = [node for node, kind in backbone.network.nodes(data="type") if kind == "P"]
        self._firms = backbone.network.subgraph(producers)

    def to_dict(self) -> dict:
        return {name: getattr(self, name) for name in METRICS}

    def __str__(self) -> str:
        return "\n".join(f"{name:<21}{value:>9.3g}   {METRICS[name]}" for name, value in self.to_dict().items())

    # ---- structure ----

    @cached_property
    def links_per_firm(self) -> float:
        return self._firms.number_of_edges() / len(self._firms)

    @cached_property
    def suppliers_per_firm(self) -> float:
        suppliers = [count for (X, _), count in self._firms.in_degree if X > 0]
        return sum(suppliers) / len(suppliers)

    @cached_property
    def average_path_length(self) -> float:
        total = pairs = 0
        for _, lengths in nx.all_pairs_shortest_path_length(self._firms):
            total += sum(lengths.values())
            pairs += len(lengths) - 1           # without the producer itself
        return total / pairs if pairs else 0.0

    @cached_property
    def hub_share(self) -> float:
        return max(count for _, count in self._firms.degree) / (len(self._firms) - 1)

    # ---- time ----

    @cached_property
    def production_time(self) -> float:
        return _mean(d["time"] for d in self._production)

    @cached_property
    def transport_time(self) -> float:
        return _mean(d["time"] for d in self._transport)

    @property
    def total_lead_time(self) -> int:
        return self._critical_path[0]

    @property
    def transport_share(self) -> float:
        total, transport = self._critical_path
        return transport / total

    @cached_property
    def _critical_path(self) -> tuple:
        """(total, transport) time of the final product that takes longest. Same rules as SupplyChain.calculate_critical_propagation_delay."""
        ready = {}
        for node in nx.topological_sort(self._static):
            X, n, part = node
            arrivals = []
            for u in self._static.predecessors(node):
                total, transport = ready[u]
                time = self._static.edges[u, node]["time"]
                arrivals.append((total + time, transport + (time if u[:2] != (X, n) else 0)))
            if not arrivals or (X == 0 and part.startswith("(I")):
                ready[node] = (0, 0)            # raw materials are available from the start
            else:                               # production needs all inputs, a warehouse only one delivery
                ready[node] = max(arrivals) if part == "(PI)" else min(arrivals)
        top = max(node[0] for node in ready)
        return max(value for (X, _, part), value in ready.items() if X == top and part.startswith("(O"))

    # ---- capacity ----

    @cached_property
    def max_output(self) -> float:
        """
        Every final product is made at the same rate, and warehouses order equally from all their suppliers. The optimum of
        the dynamic model can be higher, because it can choose suppliers of a warehouse and favour single products.
        """
        needed = {}                             # units that pass through a node per unit of every final product
        limit = float("inf")
        top = max(node[0] for node in self._static)
        for node in reversed(list(nx.topological_sort(self._static))):
            X, n, part = node
            out = sum(needed[node, v] for v in self._static.successors(node))
            if X == top and part.startswith("(O") and not self._static.out_degree(node):
                out = 1.0
            suppliers = list(self._static.predecessors(node))
            for u in suppliers:
                if part == "(PI)":
                    needed[u, node] = out * float(self._static.nodes[node]["prod_rules"][X, n][int(u[2][2:-1])])
                else:
                    needed[u, node] = out / len(suppliers)
                if needed[u, node] > 0:
                    limit = min(limit, self._static.edges[u, node]["cap"] / needed[u, node])
        return limit

    # ---- cost ----

    @cached_property
    def production_cost(self) -> float:
        return _mean(d["cost"] for d in self._production)

    @cached_property
    def transport_cost(self) -> float:
        return _mean(d["cost"] for d in self._transport)

    @property
    def _production(self):
        return (d for u, v, d in self._static.edges(data=True) if u[2] == "(PI)")

    @property
    def _transport(self):
        return (d for u, v, d in self._static.edges(data=True) if u[:2] != v[:2])


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)
