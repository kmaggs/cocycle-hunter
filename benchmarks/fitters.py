"""Model adapters. No task names, cell annotations, hidden gene labels or evaluation targets."""

from types import SimpleNamespace

import numpy as np

from .phase_metrics import TAU, order_to_phase


def expression(counts, depth):
    return np.log1p(counts.astype(float) * (1e4 / depth)[:, None])


def single_input_parameters(vc, cycle, phase, S):
    """Populate only the fields used by the package's one-harmonic NB phase model.

    The public paired helper reads both layers. No unspliced observation is
    constructed here. The regression tests check against its spliced likelihood.
    """
    import torch

    total = torch.tensor(S.sum(1)).float()
    return SimpleNamespace(
        Ng=len(cycle),
        Nc=len(phase),
        Nb=1,
        cycle_prior=cycle,
        phase_prior=phase,
        μνg=cycle.means_tensor.T[:, None, :],
        σνg=cycle.stds_tensor.T[:, None, :],
        φxy_prior=phase.phi_xy_tensor.T,
        model_fn=vc.phase_inference_model.phase_latent_variable_model,
        guide_fn=vc.phase_inference_guide.phase_latent_variable_guide,
        num_harmonics_S=1,
        noisemodel="NegativeBinomial",
        gamma_alpha=torch.tensor(1.0),
        gamma_beta=torch.tensor(2.0),
        device=torch.device("cpu"),
        with_delta_nu=False,
        S=torch.tensor(S).T.float(),
        count_factor=torch.log(total / total.mean())[None, None, :],
    )


def velocycle(S, depth, prior, seed, steps=5000, U=None, rotate_prior=False):
    """VeloCycle 0.1.0.5 phase stage. No posterior-predictive draws or velocity inference."""
    import anndata as ad
    import pyro
    import torch
    import velocycle as vc

    torch.set_num_threads(2)
    pyro.clear_param_store()
    pyro.set_rng_seed(seed)
    obs = ad.AnnData(S.copy())
    obs.obs["batch"] = "all"
    cycle = vc.cycle.Cycle.trivial_prior(gene_names=obs.var_names, harmonics=1)
    m = np.log(S.mean(0))
    sd = np.std(np.log1p(S.astype(float)), axis=0) / 2
    cycle.set_means(np.vstack((m, np.zeros_like(m), np.zeros_like(m))))
    cycle.set_stds(np.vstack((sd, sd * 0.5, sd * 0.5)))
    # As in the official tutorial, from_pca_heuristic also takes a log internally.
    obs.layers["S_sz_log"] = np.log1p(S * (depth.mean() / depth)[:, None])
    phase = vc.phases.Phases.from_pca_heuristic(
        obs,
        layer="S_sz_log",
        genes_to_use=obs.var_names[prior],
        small_count=1.0,
        concentration=5.0,
        plot=False,
        random_state=0,
    )
    if rotate_prior:
        shift, _, _ = phase.max_corr(depth)
        phase.rotate(angle=-shift)
    if U is None:
        mp = single_input_parameters(vc, cycle, phase, S)
    else:
        obs.layers["spliced"] = S
        obs.layers["unspliced"] = U
        mp = vc.preprocessing.preprocess_for_phase_estimation(
            obs,
            cycle,
            phase,
            vc.preprocessing.make_design_matrix(obs, ids="batch"),
            n_harmonics=1,
            with_delta_nu=False,
            device=torch.device("cpu"),
        )
    fit = vc.phase_inference_model.PhaseFitModel(metaparams=mp, early_exit=False)
    # Version 0.1.0.5 hard-codes True in __init__. This skips only post-fit predictive sampling.
    fit.get_posterior = False
    opt = pyro.optim.ClippedAdam({"lr": 0.03, "lrd": (0.005 / 0.03) ** (1 / steps), "betas": (0.8, 0.99)})
    fit.fit(optimizer=opt, num_steps=steps, verbose=False)
    result = {
        "phase": fit.phase_pyro.phis.cpu().numpy().astype(float),
        "initial": phase.phis.cpu().numpy().astype(float),
        "losses": np.asarray(fit.losses),
        "harmonics": fit.fourier_coef,
        "harmonics_sd": fit.fourier_coef_sd,
    }
    if len(result["losses"]) != steps:
        raise RuntimeError("Incomplete VeloCycle training")
    pyro.clear_param_store()
    return result


def scprisma(S, depth, seed, *, steps=100, optimize_alpha=False):
    import torch
    from scPrisma.algorithms_torch import reconstruction_cyclic_torch

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    soft, perm = reconstruction_cyclic_torch(
        expression(S, depth),
        iterNum=steps,
        optimize_alpha=optimize_alpha,
        verbose=False,
    )
    if not np.isfinite(soft).all() or soft.shape != (len(S), len(S)) or perm.shape != soft.shape:
        raise ValueError("Invalid scPrisma matrix")
    if not ((perm == 0) | (perm == 1)).all() or not (perm.sum(0) == 1).all() or not (perm.sum(1) == 1).all():
        raise ValueError("Rounded scPrisma matrix is not a permutation")
    order = np.argmax(perm, axis=1)
    return {
        "phase": order_to_phase(order),
        "order": order,
        "row_error": np.max(np.abs(soft.sum(1) - 1)),
        "column_error": np.max(np.abs(soft.sum(0) - 1)),
        "soft_sd": soft.std(),
        "assigned_mass": soft[np.arange(len(S)), order].mean(),
    }


def scprisma_filter(S, depth, order):
    from scPrisma.algorithms_torch import filtering_cyclic_torch

    x = expression(S, depth)
    weights = filtering_cyclic_torch(x[order], regu=0, iterNum=300, line_search=True)
    if weights.shape != x.shape or not np.isfinite(weights).all():
        raise ValueError("Invalid scPrisma filter")
    return x * weights[np.argsort(order)]


def principal_components(x, n=3):
    from sklearn.decomposition import PCA

    return PCA(n_components=n, svd_solver="full").fit_transform(x)


def chunter(pcs):
    """Reuse the same persistence calculation for the diagnostic and the package coordinate."""
    from ripser import ripser

    import chunter as ch

    ph = ripser(pcs, coeff=3, do_cocycles=True)
    lifetimes = np.sort(np.diff(ph["dgms"][1], axis=1).ravel())[::-1]
    if not len(lifetimes):
        raise ValueError("No H1 class")
    # Same call as chunter.circular with the persistence diagram supplied once.
    angles = ch.weighted_circular_coordinate(
        ph,
        ripser_result=True,
        weight_ft=ch.weight_ft_0(k=pcs.shape[1], alpha=0.2),
        return_aux=True,
    )[1]
    return {"phase": (angles % 1) * TAU, "lifetimes": lifetimes}


def linear_dpt(S, depth, seed):
    """Pick a peripheral root using diffusion components alone. No external time labels."""
    import anndata as ad
    import scanpy as sc

    x = expression(S, depth)
    obj = ad.AnnData(x)
    obj.obsm["X_pca"] = principal_components(x, n=min(10, x.shape[1]))
    sc.pp.neighbors(obj, n_neighbors=30, use_rep="X_pca", random_state=seed)
    sc.tl.diffmap(obj, n_comps=10, random_state=seed)
    dc = obj.obsm["X_diffmap"][:, 1]
    obj.uns["iroot"] = int(np.argmax(np.abs(dc - dc.mean())))
    sc.tl.dpt(obj, n_dcs=10)
    return obj.obs["dpt_pseudotime"].to_numpy()
