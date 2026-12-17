"""Matched draws from the existing simulation and the documented recurrent switch."""

import argparse

import numpy as np
from scipy.integrate import odeint
from scipy.signal import find_peaks
from scipy.stats import nbinom

from .storage import INPUTS, save_task, write_json


def simulate_pair(seed):
    import pyro
    import torch

    from examples.Synthetic.lederer_utils import simulate_data

    torch.set_num_threads(1)
    pyro.clear_param_store()
    pyro.set_rng_seed(seed)
    circle = simulate_data(Nc=3000, Ng=300)
    second = simulate_data(Nc=6000, Ng=300)
    rng = np.random.default_rng(seed + 100000)
    phase = circle.obs.simulated_phis.to_numpy()
    angles = second.obs.simulated_phis.to_numpy()
    half = rng.permutation(np.argsort(angles)[:3000])
    arc = angles[half] / angles[half].max()
    order = rng.permutation(3000)
    a, b = rng.permutation(300), rng.permutation(300)
    folds = rng.permutation(3000) % 5
    for n, g, suffix in [(3000, 300, ""), (600, 150, "_small")]:
        ids = order[:n]
        # Each reduced panel is a subset of the same underlying large draw.
        cy, ar = {}, {}
        for k, layer in [("S", "spliced"), ("U", "unspliced")]:
            cy[k] = circle.layers[layer][ids][:, a[:g]].toarray()
            ar[k] = second.layers[layer][half[ids]][:, b[:g]].toarray()
        cgenes = np.array([f"C{k}" for k in a[:g]])
        agenes = np.array([f"A{k}" for k in b[:g]])
        perm = rng.permutation(g * 2)
        mixed = {k: np.column_stack((cy[k], ar[k]))[:, perm] for k in cy}
        info = {"phase": phase[ids], "arc": arc[ids], "folds": folds[ids], "arc_source": half[ids]}
        save_task(f"circle{suffix}_{seed}", **cy, ids=ids, genes=cgenes, cell_info=info)
        save_task(f"mixed{suffix}_{seed}", **mixed, ids=ids, genes=np.r_[cgenes, agenes][perm], cell_info=info)
        if suffix:
            save_task(f"arc_{seed}", **ar, ids=ids, genes=agenes, cell_info=info)
            shuffles = rng.permuted(np.broadcast_to(np.arange(n)[:, None], (n, g)), axis=0)
            null = {k: np.take_along_axis(z, shuffles, axis=0) for k, z in cy.items()}
            save_task(f"shuffle_{seed}", **null, ids=ids, genes=cgenes, cell_info=info)


def switch_trajectory(seed):
    """Table 1, regime R. Time slices are observations, not replicate trajectories."""
    g = 40
    rng = np.random.default_rng(seed)
    theta = 2 * np.pi * np.arange(g) / g
    interaction = np.sin(theta[None, :] - theta[:, None])
    alpha = rng.uniform(1, 4, g)
    decay = rng.uniform(1, 1.6, g)
    initial = np.zeros(2 * g)
    initial[:10] = 5

    def rhs(y, _):
        r, p = y[:g], y[g:]
        on = np.einsum("ij,j->i", interaction, p) >= 3
        return np.concatenate([alpha * on - decay * r, 2 * r - p])

    t = np.arange(1000) * 0.02
    solution, diagnostics = odeint(rhs, initial, t, full_output=True, mxstep=5000)
    if diagnostics["message"] != "Integration successful." or not np.isfinite(solution).all():
        raise RuntimeError(diagnostics["message"])
    rna = solution[:, :g]
    peaks = find_peaks(rna[:, 0], prominence=0.1, distance=20)[0]
    peaks = peaks[t[peaks] >= 4.0]  # Predefined burn-in of 200 time samples.
    return rna, peaks


def simulate_switch(seed):
    rna, peaks = switch_trajectory(seed)
    if len(peaks) < 2:
        write_json(INPUTS / f"switch_{seed}.skip.json", {"peaks": peaks.tolist(), "reason": "no complete period"})
        return
    rng = np.random.default_rng(seed + 100000)
    mu = np.exp(rna)
    counts = nbinom.rvs(100, 100 / (100 + mu), random_state=rng)
    ids = rng.permutation(np.arange(peaks[0], peaks[-1]))
    phases = 2 * np.pi * (np.interp(ids, peaks, np.arange(len(peaks))) % 1)
    perm = rng.permutation(rna.shape[1])
    save_task(
        f"switch_{seed}",
        counts[ids][:, perm],
        ids=ids,
        genes=perm,
        cell_info={"phase": phases, "noiseless": rna[ids][:, perm], "folds": rng.permutation(len(ids)) % 5},
    )
    write_json(INPUTS / f"switch_{seed}.peaks.json", {"peaks": peaks.tolist()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--draws", type=int, default=20)
    args = parser.parse_args()
    for i in range(args.offset, args.offset + args.draws):
        simulate_pair(19001 + i)
        simulate_switch(29001 + i)
