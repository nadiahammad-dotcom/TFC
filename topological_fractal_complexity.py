import numpy as np
import torch
from ripser import ripser
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression


def extract_weights(model):
    return torch.cat([p.flatten() for p in model.parameters()]).detach()


def set_weights(model, flat_weights):
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(flat_weights[offset:offset + n].reshape(p.shape))
        offset += n


@torch.no_grad()
def compute_loss(model, flat_weights, data_loader, n_batches=5):
    """Evaluate the loss at a given point in weight space, then restore
    the model's original weights (never leaves the model mutated)."""
    original = extract_weights(model)
    set_weights(model, flat_weights)
    model.eval()
    losses = []
    for i, batch in enumerate(data_loader):
        if i >= n_batches:
            break
        losses.append(model(**batch).loss.item())
    set_weights(model, original)
    return float(np.mean(losses))


def estimate_tfc(model, data_loader, epsilon=0.005, n_samples=100,
                  variance_threshold=0.95, n_bootstrap=100, max_k=8,
                  max_tries_factor=25, max_widen_attempts=8):
    """
    Estimate the Topological Fractal Complexity (TFC) of a trained model.
    Implements Definition 3 (Section 3.1) on the actual sub-level set
    S_eps = {theta : L(theta) <= L(theta*) + eps}, the unit normalization
    of Section 3.7, and bootstrap error analysis per Section 3.6.

    epsilon is a FRACTION of the total weight-vector L2 norm (not a raw
    per-coordinate scale) -- see Section 6.7.2 for why this matters.
    """
    weights = extract_weights(model)
    weight_norm = float(weights.norm())
    base_loss = compute_loss(model, weights, data_loader)

    def sample_valid_perturbations(eps, budget):
        found, tries = [], 0
        while len(found) < n_samples and tries < budget:
            direction = torch.randn_like(weights)
            direction = direction / (direction.norm() + 1e-12)
            noise = direction * (eps * weight_norm)
            loss_at = compute_loss(model, weights + noise, data_loader, n_batches=2)
            tries += 1
            if loss_at <= base_loss + eps:            # sub-level-set test
                found.append(noise.cpu().numpy())
        return found, tries

    max_tries = n_samples * max_tries_factor
    perturbations, _ = sample_valid_perturbations(epsilon, max_tries)

    # Auto-calibration: widen epsilon if the minimum is sharp relative to
    # the starting value, rather than requiring per-run manual tuning.
    eff_epsilon, attempts = epsilon, 0
    while len(perturbations) < min(6, n_samples) and attempts < max_widen_attempts:
        eff_epsilon *= 2.0
        attempts += 1
        perturbations, _ = sample_valid_perturbations(eff_epsilon, max_tries)

    if len(perturbations) < 6:
        return {"tfc": float("nan"), "d_box": float("nan"),
                "note": "undefined -- see Section 8.1"}

    perturbations = np.array(perturbations)
    n_eff = len(perturbations)

    pca_full = PCA(n_components=min(n_eff - 1, weights.numel())).fit(perturbations)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    k = int(np.argmax(cumvar >= variance_threshold) + 1) if cumvar.max() >= variance_threshold else len(cumvar)
    k = max(2, min(k, max_k, n_eff - 1))              # curse-of-dimensionality guard, Sec. 8.2

    pca = PCA(n_components=k)
    projected = pca.fit_transform(perturbations)

    d_box, d_box_ci = estimate_box_counting_dim(projected)

    result = ripser(projected, maxdim=2)
    dgms = result["dgms"]

    def total_persistence(dgm):
        finite = dgm[~np.isinf(dgm).any(axis=1)] if len(dgm) else dgm
        return float(np.sum(finite[:, 1] - finite[:, 0])) if len(finite) else 0.0

    lifetimes = [total_persistence(dgm) for dgm in dgms]
    pers_max = max(max(lifetimes), 1e-8)
    persistence_sum = sum(l / pers_max for l in lifetimes)   # Sec. 3.7: dimensionless

    tfc = d_box * (1 + persistence_sum)

    tfc_bootstrap = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n_eff, size=n_eff, replace=True)
        boot_data = projected[idx]
        d_box_boot, _ = estimate_box_counting_dim(boot_data)
        rb = ripser(boot_data, maxdim=2)
        pers_boot = sum(total_persistence(dgm) for dgm in rb["dgms"])
        tfc_bootstrap.append(d_box_boot * (1 + pers_boot / pers_max))

    tfc_ci = (float(np.percentile(tfc_bootstrap, 2.5)), float(np.percentile(tfc_bootstrap, 97.5)))
    tfc_ci = (min(tfc_ci[0], tfc), max(tfc_ci[1], tfc))   # guard against a degenerate CI

    return {
        "tfc": tfc, "tfc_ci": tfc_ci, "d_box": d_box, "d_box_ci": d_box_ci,
        "persistence": persistence_sum, "k_components": k,
        "variance_explained": float(np.sum(pca.explained_variance_ratio_)),
        "n_valid_perturbations": n_eff,
    }


def estimate_box_counting_dim(data, min_box_frac=0.02, max_box_frac=0.5, n_scales=15):
    """Box-counting dimension via log-log regression, with a bootstrap CI
    (Section 3.6, stage 2)."""
    span = data.max(axis=0) - data.min(axis=0)
    span[span == 0] = 1e-8
    scale = np.median(span)
    box_sizes = np.logspace(np.log10(max(min_box_frac * scale, 1e-6)),
                             np.log10(max_box_frac * scale), n_scales)
    counts = []
    for box_size in box_sizes:
        bins = np.floor((data - data.min(axis=0)) / box_size).astype(int)
        counts.append(len(np.unique(bins, axis=0)))
    counts = np.array(counts)
    valid = counts > 1
    if valid.sum() < 3:
        return 0.0, (0.0, 0.0)

    log_inv_delta = np.log(1.0 / box_sizes[valid]).reshape(-1, 1)
    log_counts = np.log(counts[valid])
    reg = LinearRegression().fit(log_inv_delta, log_counts)
    d_box = float(reg.coef_[0])

    boot = []
    n_valid = valid.sum()
    for _ in range(200):
        idx = np.random.choice(n_valid, size=n_valid, replace=True)
        mb = LinearRegression().fit(log_inv_delta[idx], log_counts[idx])
        boot.append(mb.coef_[0])
    ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    return d_box, ci
