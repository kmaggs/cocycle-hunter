"""Construct point clouds without reading simulated phases."""

from ..fitters import expression, principal_components
from .local import move


def prepare(counts, method):
    if method.endswith("_first3"):
        from .variants import matched_scale

        full, distances = prepare(counts, method.removesuffix("_first3"))
        if full.shape[1] != 24 or distances is not None:
            raise ValueError("Expected a 24-mode Euclidean cloud")
        return matched_scale(full[:, :3], full), None
    x = expression(counts, counts.sum(1))
    base = principal_components(x)
    if method == "base":
        return base, None
    if method.startswith(("normal_", "mean_", "plane_")):
        name, neighbors, passes, *other = method.split("_")
        settings = {
            "neighbors": int(neighbors),
            "passes": int(passes),
            "dimensions": {"normal": 1, "mean": 0, "plane": 2}[name],
        }
        if other:
            settings["tangent_neighbors"] = int(other[0])
        return move(base, **settings), None
    from .variants import other_geometry

    return other_geometry(counts, method, x, base)
