"""Reciprocal rank fusion of published SearchTome rankings. No model is needed.

See docs/searchtome-v1-phase3-addendum.md. Components are the per-question rows
published under docs/benchmarks/searchtome-v1, each holding its ten best leaves.
"""

from fractions import Fraction

from arborvault.searchtome import aggregate, query_metrics

OUTPUT = 10


def reciprocal_rank_fusion(rankings, k):
    """Fuse ranked lists of leaf indexes; earlier lists break exact ties.

    A leaf scores the sum of 1 / (k + rank) over the lists that contain it, with rank
    starting at 1. Exact fractions keep ties independent of rounding and of the order
    of the sum. In a tie, a list places a leaf it does not contain below every leaf it
    contains; a list that contains neither tied leaf leaves the tie to the next list.
    """
    scores = {}
    for ranked in rankings:
        for rank, leaf in enumerate(ranked, 1):
            scores[leaf] = scores.get(leaf, 0) + Fraction(1, k + rank)

    def order(leaf):
        places = tuple(r.index(leaf) if leaf in r else len(r) for r in rankings)
        return (-scores[leaf], places, leaf)

    return sorted(scores, key=order)


def fuse_rows(components, k):
    """One fused row per question, in the order of the first component.

    Components are paired by question id, so a different row order in another
    component changes no fused ranking. They must hold the same questions with the
    same gold leaf.
    """
    indexes = [{row["id"]: row for row in rows} for rows in components]
    ids = set(indexes[0])
    for index, rows in zip(indexes, components, strict=True):
        if len(index) != len(rows) or set(index) != ids:
            raise ValueError("Components do not hold the same questions, each once")
    rows = []
    for first in components[0]:
        group = [index[first["id"]] for index in indexes]
        if any((row["gold"], row["domain"]) != (first["gold"], first["domain"]) for row in group):
            raise ValueError("Components disagree on the gold leaf of " + first["id"])
        ranked = reciprocal_rank_fusion([row["ranking"] for row in group], k)[:OUTPUT]
        rows.append(
            {
                "id": first["id"],
                "domain": first["domain"],
                "gold": first["gold"],
                "ranking": ranked,
                "metrics": query_metrics(ranked, first["gold"]),
            }
        )
    return rows


def macro(rows, metric="recall@1"):
    return aggregate(rows)["macro"][metric]


def select_k(scores):
    """The k with the highest score; ties go to the larger k."""
    return max(scores, key=lambda k: (scores[k], k))


def select_system(scores, sizes):
    """The system with the highest score; ties go to fewer components, then the name."""
    return min(scores, key=lambda name: (-scores[name], sizes[name], name))


def fuse_grid(rows, combinations, grid):
    """Fused rows of every combination at every k: {combination: {k: rows}}."""
    return {
        name: {k: fuse_rows([rows[part] for part in parts], k) for k in grid}
        for name, parts in combinations.items()
    }


def choose(config, rows, fused):
    """Apply the declared development rules.

    Returns the selected k per combination, the rows of every single and selected
    fused system by name, and the names of the reference and of the candidate.
    """
    names = config["components"]
    combinations = config["combinations"]
    selected = {
        name: select_k({k: macro(fused_rows) for k, fused_rows in by_k.items()})
        for name, by_k in fused.items()
    }
    systems = {names[part]: rows[part] for part in names}
    systems |= {name: fused[name][k] for name, k in selected.items()}
    sizes = {names[part]: 1 for part in names}
    sizes |= {name: len(parts) for name, parts in combinations.items()}
    with_stair = {name for name, parts in combinations.items() if "stair" in parts}
    scores = {name: macro(system_rows) for name, system_rows in systems.items()}
    without_stair = set(systems) - with_stair - {names["stair"]}
    reference = select_system({name: scores[name] for name in without_stair}, sizes)
    candidate = select_system({name: scores[name] for name in with_stair}, sizes)
    return selected, systems, reference, candidate
