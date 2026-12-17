"""
Keeping the backbone connected without deleting vertices, and choosing beta for a wanted density.

Pruning (paper §2.2, Algorithm 2) deletes vertices without a supplier or a customer, so the final layer sizes depend on
the density. `repair_links` is the alternative: it gives each of these vertices one extra link, so the layer sizes stay
exactly as requested. This makes the mean number of suppliers a free parameter, which `fit_beta` solves for.
"""

import numpy as np


def one_way(probability: np.ndarray, rank_a, rank_b) -> np.ndarray:
    """
    Restricts the link probabilities within a layer to one direction: only vertices of lower rank supply those of higher
    rank, so no cycle can form. Two vertices are still linked with the same probability as with both directions.
    """
    allowed = np.less.outer(np.asarray(rank_a), np.asarray(rank_b))
    return np.where(allowed, 1 - (1 - probability) ** 2, 0)


def repair_links(scb) -> int:
    """
    Gives every vertex above the bottom layer a supplier in a lower layer, and every vertex below the top layer a
    customer in a higher layer. The partner is drawn with the edge probabilities of the model itself, so hubs and nearby
    layers are preferred as usual. Every vertex can then be traced down to raw materials and up to the top layer.
    Links within a layer do not count, because they do not guarantee either.

    Returns the number of links added.
    """
    g, n_layers = scb.network, len(scb.weights)
    has_supplier, has_customer = set(), set()
    for u, v in g.edges:
        if u[0] < v[0]:
            has_customer.add(u)
            has_supplier.add(v)

    added = 0
    for Y in range(1, n_layers):
        for n in range(len(scb.weights[Y])):
            if (Y, n) not in has_supplier:
                supplier = _draw_partner(scb, (Y, n), range(Y))
                g.add_edge(supplier, (Y, n))
                has_customer.add(supplier)
                added += 1
    for X in range(n_layers - 1):
        for n in range(len(scb.weights[X])):
            if (X, n) not in has_customer:
                g.add_edge((X, n), _draw_partner(scb, (X, n), range(X + 1, n_layers)))
                added += 1
    return added


def repair_warehouse_links(scb) -> None:
    """
    Gives every warehouse a producer in a lower layer as supplier and one in a higher layer as customer, if it has none.
    Without this, most warehouses of a sparse backbone have to be removed again.
    """
    g, n_layers = scb.network, len(scb.weights)
    for node in [n for n, kind in g.nodes(data='type') if kind == 'W']:
        if not any(u[0] < node[0] and g.nodes[u]['type'] == 'P' for u in g.predecessors(node)):
            g.add_edge(_draw_partner(scb, node, range(node[0]), beta=scb._betawin), node)
        if not any(v[0] > node[0] and g.nodes[v]['type'] == 'P' for v in g.successors(node)):
            g.add_edge(node, _draw_partner(scb, node, range(node[0] + 1, n_layers), beta=scb._betawout))


def fit_beta(weights, alpha: dict, suppliers_per_firm: float, pinned: dict = None, one_way_layers: bool = False) -> float:
    """
    Finds the beta for which producers above the bottom layer have `suppliers_per_firm` suppliers on average (expected
    value for the given vertex weights), including the links that `repair_links` adds. Warehouses are not counted.
    - `pinned` (dict): beta values that stay fixed, as {(i, j): beta}. The returned beta is for all other layer pairs.
    - `one_way_layers` (bool): whether links within a layer are restricted by `one_way`.
    """
    pinned = pinned or {}
    # Vertices with equal weights behave identically, so it is enough to work with the distinct weights.
    classes = [np.unique(np.asarray(w, dtype=float), return_counts=True) for w in weights]
    n_firms = sum(len(w) for w in weights[1:])

    def suppliers(beta):
        return _expected_links(classes, alpha, lambda pair: pinned.get(pair, beta), one_way_layers) / n_firms

    low, high = -9.0, 9.0       # log10(beta)
    least, most = suppliers(10 ** low), suppliers(10 ** high)
    if not least <= suppliers_per_firm <= most:
        raise ValueError(
            f"suppliers_per_firm={suppliers_per_firm:g} cannot be reached with these layer sizes: every firm needs at "
            f"least one supplier and one customer, which allows about {least:.2f} to {most:.2f} suppliers per firm.")
    for _ in range(60):
        mid = (low + high) / 2
        if suppliers(10 ** mid) < suppliers_per_firm:
            low = mid
        else:
            high = mid
    return float(10 ** high)


def _edge_probability(weights_a, weights_b, size_a, size_b, alpha, beta):
    return alpha * np.minimum(beta * np.outer(weights_a, weights_b) / (size_a + size_b), 1)


def _draw_partner(scb, node, layers, beta=None):
    """Draws a producer from `layers` as partner for `node`, proportionally to the probability of a link between the two."""
    X, _ = node
    candidates, probabilities = [], []
    for Y in layers:
        pair = (min(X, Y), max(X, Y))
        p = _edge_probability([scb.network.nodes[node]['weight']], scb.weights[Y], len(scb.weights[X]), len(scb.weights[Y]),
                              scb._alpha[pair], scb._beta[pair] if beta is None else beta)[0]
        candidates.extend((Y, m) for m in range(len(p)))
        probabilities.append(p)
    p = np.concatenate(probabilities)
    if p.sum() <= 0:
        raise ValueError(f"Cannot connect vertex {node}: alpha or beta is 0 for every layer pair it could link to.")
    return candidates[scb._np_rng.choice(len(p), p=p / p.sum())]


def _expected_links(classes, alpha, beta_of, one_way_layers) -> float:
    """Expected number of suppliers of all producers above the bottom layer `repair_links`, for vertices grouped by weight."""
    n_layers = len(classes)
    sizes = [counts.sum() for _, counts in classes]

    def probability(X, Y):
        return _edge_probability(classes[X][0], classes[Y][0], sizes[X], sizes[Y], alpha[(X, Y)], beta_of((X, Y)))

    links = 0.0
    for X, (_, counts) in enumerate(classes[1:], start=1):      # only suppliers of producers above the bottom layer
        p = probability(X, X)
        if one_way_layers:
            p = (1 - (1 - p) ** 2) / 2                          # half of the ordered pairs are allowed
        links += counts @ p @ counts - counts @ np.diag(p)      # no vertex supplies itself

    # log_unsold[X]: log-probability that a vertex of layer X has no customer in a higher layer
    log_unsold = [np.zeros(len(counts)) for _, counts in classes]
    with np.errstate(divide='ignore'):                          # log(0) = -inf is the correct value for p = 1
        for Y in range(1, n_layers):
            counts_y = classes[Y][1]
            p = {X: probability(X, Y) for X in range(Y)}
            reach = sum(classes[X][1] @ p[X] for X in p)
            unsupplied = np.exp(sum(classes[X][1] @ np.log1p(-p[X]) for X in p))
            links += counts_y @ reach + counts_y @ unsupplied
            for X in p:
                # a vertex gains a customer through a regular link, or by being chosen to supply an unsupplied vertex
                chosen = np.where(reach > 0, unsupplied * p[X] / np.where(reach > 0, reach, 1), 0)
                log_unsold[X] += (np.log1p(-p[X]) + np.log1p(-np.minimum(chosen, 1))) @ counts_y
    for X in range(n_layers - 1):
        links += classes[X][1] @ np.exp(log_unsold[X])
    return float(links)
