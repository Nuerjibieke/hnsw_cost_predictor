"""Shared construction and search settings."""


def build_pairs(grid):
    """Return (efConstruction, M), preserving explicitly selected pairs."""
    if "build_configs" in grid:
        return [(int(row["ef_construction"]), int(row["M"])) for row in grid["build_configs"]]
    return [(int(efc), int(m)) for efc in grid["ef_construction_values"] for m in grid["M_values"]]


def valid_searches(grid):
    return [(int(k), int(ef)) for k in grid.get("k_values", [grid["top_k"]])
            for ef in grid["ef_search_values"] if int(ef) >= int(k)]
