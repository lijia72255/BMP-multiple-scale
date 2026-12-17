import numpy as np


def _distances(fronts, costs, loads):
    distance = np.zeros(len(costs))
    for front in fronts:
        if len(front) <= 2:
            distance[front] = np.inf
            continue
        for values in (costs, loads):
            order = np.array(sorted(front, key=values.__getitem__))
            span = values[order[-1]] - values[order[0]]
            if span > 0:
                distance[order[[0, -1]]] = np.inf
                distance[order[1:-1]] += (values[order[2:]] - values[order[:-2]]) / span
    return distance


def evolve(solver, pop, evaluate, *threshold, repair=None):
    """Retain each sampled objective pair together with its realized BMP plan."""
    size = len(pop)
    if size < 2:
        raise ValueError("At least two individuals required")

    def assess(group):
        result = evaluate(group)
        if not np.isfinite(result[:2]).all():
            raise ValueError("Non-finite load or cost")
        return result

    def sort(group, scores):
        fronts, rank = solver.non_dominated_sort(group, scores[1], scores[0], *threshold)
        return fronts, rank, _distances(fronts, scores[1], scores[0])

    scores = assess(pop)
    fronts, rank, distance = sort(pop, scores)

    def tournament():
        a, b = np.random.choice(size, 2, replace=False)
        winner = min((a, b), key=lambda i: (rank[i], -distance[i]))
        return pop[winner].copy()

    for gen in range(solver.n_gen):
        children = []
        while len(children) < size:
            for child in solver.crossover(tournament(), tournament()):
                children.append(solver.mutate(child))
                if len(children) == size:
                    break
        children = np.array(children)
        if repair is not None:
            repair(children)
        child_scores = assess(children)
        pool = np.concatenate((pop, children))
        merged = [np.concatenate((a, b)) if isinstance(a, np.ndarray) else a + b
                  for a, b in zip(scores, child_scores)]
        layers, _, crowd = sort(pool, merged)
        keep = []
        for layer in layers:
            room = size - len(keep)
            if len(layer) > room:
                layer = sorted(np.random.permutation(layer), key=crowd.__getitem__, reverse=True)
            keep.extend(layer[:room])
            if len(keep) == size:
                break
        pop = pool[keep]
        scores = [v[keep] if isinstance(v, np.ndarray) else [v[i] for i in keep] for v in merged]
        fronts, rank, distance = sort(pop, scores)
        yield gen, pop, fronts, scores
