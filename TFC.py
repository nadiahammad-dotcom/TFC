"""
TFC Pilot Experiment — Topological Fractal Complexity vs. Generalization Gap
=============================================================================

WHAT THIS SCRIPT DOES (honestly, in plain terms)
--------------------------------------------------
1. Trains several SMALL GPT-2-style language models on a small text corpus,
   each with a different training configuration (batch size, learning rate,
   weight decay, random seed) so that each run converges to a DIFFERENT
   minimum of the loss landscape.
2. For each trained model, computes:
      (a) the generalization gap  = validation_loss − training_loss
      (b) the TFC index (box-counting dimension x (1 + weighted persistence))
          around that model's minimum, using perturbation sampling exactly
          as specified in Section 6.4 of the paper.
3. Correlates TFC against the generalization gap across all runs
   (Pearson, Spearman, Kendall + bootstrap confidence intervals),
   and saves a results table (CSV) and a scatter plot (PNG).

THIS IS A PILOT / TOY-SCALE STUDY, NOT THE FULL PROTOCOL
-----------------------------------------------------------
The paper's Section 6 protocol specifies 9 model families up to 9B
parameters. That is NOT reproducible on a single Colab GPU. This script
instead uses a small GPT-2 config (a few layers, small embedding) so the
whole pipeline — training + TFC computation — finishes in well under an
hour on a free/Pro Colab GPU. Results from this script should be reported,
honestly, as "preliminary / pilot evidence on a reduced-scale setup"
(see the paper's suggested Section 6.7), not as validation of the full
protocol. Scaling up (real GPT-2-small/large, more seeds, more datasets)
is a straightforward extension of this same code — see the "SCALING UP"
notes at the bottom of this file.

HOW TO RUN
----------
In Google Colab:
    1. Runtime -> Change runtime type -> GPU (T4 is fine).
    2. Paste this whole file into a cell (or upload it and `!python tfc_pilot.py`).
    3. Run it. Expect ~15-40 minutes total depending on GRID_CONFIGS size
       and Colab's GPU allocation.

On your own machine:
    pip install torch transformers datasets ripser scikit-learn numpy pandas matplotlib scipy
    python tfc_pilot.py

OUTPUTS
-------
    tfc_pilot_results.csv   — one row per training run, with TFC + gap + CIs
    tfc_pilot_scatter.png   — TFC vs. generalization-gap scatter plot
    Console output          — correlation statistics with bootstrap CIs
"""

import os
import json
import math
import random
import itertools
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass, asdict

# =====================================================================
# 0. REPRODUCIBILITY HELPERS
# =====================================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# =====================================================================
# 1. DATA
# =====================================================================
# We use WikiText-2 (small, ~2M tokens) via HuggingFace `datasets`.
# If you don't have internet access to HuggingFace from your machine,
# swap `load_text_corpus()` for any plain-text file you have locally —
# the rest of the script only needs a list of token-id tensors.

def load_text_corpus(max_train_chars=400_000, max_val_chars=80_000):
    """Returns (train_text, val_text) as raw strings."""
    try:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1")
        train_text = "\n".join(ds["train"]["text"])[:max_train_chars]
        val_text = "\n".join(ds["validation"]["text"])[:max_val_chars]
        if len(train_text.strip()) == 0:
            raise ValueError("Empty corpus from HF datasets.")
        return train_text, val_text
    except Exception as e:
        print(f"[warning] Could not load WikiText-2 ({e}). "
              f"Falling back to a bundled toy corpus — replace this with "
              f"your own text file for a real pilot study.")
        toy = (
            "The quick brown fox jumps over the lazy dog. " * 500 +
            "Large language models generalize in ways classical theory "
            "does not fully predict. " * 500 +
            "Topological fractal complexity measures the roughness and "
            "connectivity of a loss landscape minimum. " * 500
        )
        split = int(0.85 * len(toy))
        return toy[:split], toy[split:]


class CharTokenizer:
    """A minimal, dependency-free character-level tokenizer.

    Using a character tokenizer (instead of the full GPT-2 BPE tokenizer)
    keeps the vocabulary small, which keeps the tiny model in Section 2
    fast to train on a single Colab GPU. Swap in
    `transformers.GPT2Tokenizer` for a closer match to real GPT-2 —
    see the "SCALING UP" notes at the bottom of this file.
    """
    def __init__(self, text):
        chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for i, c in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, text):
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


def make_batches(token_ids, block_size, batch_size, device):
    """Yields (x, y) next-token-prediction batches indefinitely."""
    data = torch.tensor(token_ids, dtype=torch.long)
    n = len(data)
    while True:
        idx = torch.randint(0, n - block_size - 1, (batch_size,))
        x = torch.stack([data[i:i + block_size] for i in idx])
        y = torch.stack([data[i + 1:i + block_size + 1] for i in idx])
        yield x.to(device), y.to(device)


# =====================================================================
# 2. A TINY GPT-2-STYLE MODEL
# =====================================================================
# This is a small, from-scratch GPT-2-style Transformer decoder — not the
# pretrained 124M-parameter GPT-2. It is intentionally small (a few
# hundred thousand parameters) so several training runs fit in a short
# Colab session. See "SCALING UP" at the bottom to swap in real GPT-2.

@dataclass
class TinyGPTConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TinyGPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_head, C // self.n_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = torch.softmax(att, dim=-1)
        att = self.drop(att)
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, cfg: TinyGPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd), nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd), nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, cfg: TinyGPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Parameter(torch.zeros(1, cfg.block_size, cfg.n_embd))
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb[:, :T, :]
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
        return logits, loss


# =====================================================================
# 3. TRAINING LOOP FOR ONE CONFIGURATION
# =====================================================================

@dataclass
class RunConfig:
    name: str
    seed: int
    batch_size: int
    lr: float
    weight_decay: float
    train_steps: int = 800     # increase for a more realistic pilot; see notes below
    eval_steps: int = 100
    block_size: int = 128


def train_one_run(run_cfg: RunConfig, train_ids, val_ids, vocab_size, log_every=200):
    set_seed(run_cfg.seed)

    model_cfg = TinyGPTConfig(vocab_size=vocab_size, block_size=run_cfg.block_size)
    model = TinyGPT(model_cfg).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=run_cfg.lr, weight_decay=run_cfg.weight_decay
    )

    train_iter = make_batches(train_ids, run_cfg.block_size, run_cfg.batch_size, DEVICE)

    model.train()
    for step in range(run_cfg.train_steps):
        x, y = next(train_iter)
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % log_every == 0:
            print(f"  [{run_cfg.name}] step {step:4d}  train_loss {loss.item():.4f}")

    train_loss = evaluate(model, train_ids, run_cfg, n_batches=run_cfg.eval_steps)
    val_loss = evaluate(model, val_ids, run_cfg, n_batches=run_cfg.eval_steps)
    gen_gap = val_loss - train_loss

    print(f"  [{run_cfg.name}] FINAL  train_loss={train_loss:.4f}  "
          f"val_loss={val_loss:.4f}  gap={gen_gap:.4f}")

    return model, train_loss, val_loss, gen_gap


@torch.no_grad()
def evaluate(model, token_ids, run_cfg, n_batches=100):
    model.eval()
    it = make_batches(token_ids, run_cfg.block_size, run_cfg.batch_size, DEVICE)
    losses = []
    for _ in range(n_batches):
        x, y = next(it)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


# =====================================================================
# 4. TFC ESTIMATION (Section 6.4 of the paper, adapted for TinyGPT)
# =====================================================================

def extract_weights(model):
    return torch.cat([p.flatten() for p in model.parameters()]).detach()


def set_weights(model, flat_weights):
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(flat_weights[offset:offset + n].reshape(p.shape))
        offset += n


@torch.no_grad()
def compute_loss_at(model, flat_weights, token_ids, run_cfg, n_batches=10):
    original = extract_weights(model)
    set_weights(model, flat_weights)
    model.eval()
    it = make_batches(token_ids, run_cfg.block_size, run_cfg.batch_size, DEVICE)
    losses = []
    for _ in range(n_batches):
        x, y = next(it)
        _, loss = model(x, y)
        losses.append(loss.item())
    set_weights(model, original)  # always restore
    model.train()
    return float(np.mean(losses))


def estimate_box_counting_dim(data, min_box_frac=0.02, max_box_frac=0.5, n_scales=15):
    """Box-counting dimension via log-log regression, with a bootstrap CI.
    (Section 3.6, stage 2 of the paper.)"""
    from sklearn.linear_model import LinearRegression

    span = data.max(axis=0) - data.min(axis=0)
    span[span == 0] = 1e-8
    scale = np.median(span)

    box_sizes = np.logspace(
        np.log10(max(min_box_frac * scale, 1e-6)),
        np.log10(max_box_frac * scale),
        n_scales,
    )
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


def estimate_tfc(model, train_ids, run_cfg, epsilon=0.005, n_samples=80,
                  variance_threshold=0.95, n_bootstrap=60, seed=0,
                  max_k=8, loss_slack=None, max_tries_factor=25):
    """Section 6.4 reference algorithm, adapted for TinyGPT / small scale.

    IMPORTANT FIX vs. earlier drafts of this code: TFC is defined (Section
    3.1 of the paper) on the SUB-LEVEL SET  S_eps = {theta : L(theta) <=
    L(theta*) + eps}, not on an unfiltered cloud of random perturbations.
    We therefore evaluate the loss at each candidate perturbation and keep
    only those that actually satisfy the sub-level-set condition. If very
    few perturbations survive, that is itself informative: it means the
    minimum is sharp relative to `epsilon` (few nearby directions stay
    within the loss threshold), which is a legitimate geometric signal,
    not a bug -- but it also means TFC's precision at that `epsilon`
    is limited by a small effective sample; the function warns when this
    happens instead of silently returning a degenerate number.

    `max_k` caps the number of PCA components regardless of the variance
    threshold. This is a deliberate pilot-scale safeguard: with isotropic
    perturbation noise in a very high-dimensional weight space and only a
    few dozen samples, PCA variance does not concentrate, so an
    unconstrained variance-threshold rule can push k toward n_samples and
    produce a degenerate box-counting estimate (see Section 8.2 of the
    paper, "curse of dimensionality"). Capping k trades some fidelity to
    the un-capped definition for a usable pilot-scale estimate; report
    `variance_explained` alongside TFC so the reader can judge how much
    of the perturbation's structure the capped projection actually kept.
    """
    from ripser import ripser
    from sklearn.decomposition import PCA

    set_seed(seed)
    weights = extract_weights(model)
    if loss_slack is None:
        loss_slack = epsilon
    base_loss = compute_loss_at(model, weights, train_ids, run_cfg, n_batches=5)

    weight_norm = float(weights.norm())

    def sample_valid_perturbations(eps, slack, budget):
        # IMPORTANT FIX: perturbations are scaled as a FRACTION of the total
        # weight-vector L2 norm along a random unit direction, not as
        # independent per-coordinate Gaussian noise. Per-coordinate noise
        # with a fixed epsilon has a total magnitude that grows like
        # eps * sqrt(D) in a D-parameter model -- for models with many
        # thousands of parameters this blows the loss up almost immediately
        # regardless of how small eps looks, so essentially no perturbation
        # ever stays inside the sub-level set (discovered by actually
        # running this code against a real, if tiny, network). Scaling by
        # ||theta|| keeps eps meaningful as "a small fraction of how far
        # the weights are from the origin" regardless of model size.
        found, tries = [], 0
        while len(found) < n_samples and tries < budget:
            direction = torch.randn_like(weights)
            direction = direction / (direction.norm() + 1e-12)
            noise = direction * (eps * weight_norm)
            loss_at = compute_loss_at(model, weights + noise, train_ids, run_cfg, n_batches=2)
            tries += 1
            if loss_at <= base_loss + slack:
                found.append(noise.cpu().numpy())
        return found, tries

    max_tries = n_samples * max_tries_factor
    perturbations, n_tries = sample_valid_perturbations(epsilon, loss_slack, max_tries)

    # Adaptive calibration: if the initial epsilon is too tight for this
    # particular minimum, widen it geometrically (documented, not silent)
    # rather than forcing the user to hand-tune epsilon per run.
    eff_epsilon, eff_slack = epsilon, loss_slack
    widen_attempts = 0
    max_widen_attempts = 8   # widened from 4: a well-fit small model can have a
                              # very sharp/narrow minimum, needing more doublings
                              # before any perturbation survives (discovered by
                              # actually running this code -- see the note below)
    while len(perturbations) < min(6, n_samples) and widen_attempts < max_widen_attempts:
        eff_epsilon *= 2.0
        eff_slack *= 2.0
        widen_attempts += 1
        print(f"    [auto-calibrate] widening epsilon to {eff_epsilon:.4g} "
              f"(attempt {widen_attempts}/{max_widen_attempts}) — the minimum "
              f"appears sharp relative to the previous epsilon.")
        more, tries_used = sample_valid_perturbations(eff_epsilon, eff_slack, max_tries)
        perturbations = more
        n_tries += tries_used
    # NOTE (found by actually executing this script, not just reasoning about
    # it): a model trained to a very low loss can have such a sharp minimum
    # that even eps=0.32 (4 doublings from 0.02) finds zero valid
    # perturbations. If you still see all-NaN TFC values after 8 doublings,
    # the model has very likely converged to an unusually sharp minimum --
    # this is itself a legitimate (if extreme) data point about that run,
    # not necessarily a bug. Consider training for fewer steps (a less
    # tightly converged model) if you want more runs to yield a defined TFC.

    n_found = len(perturbations)
    if n_found < n_samples:
        print(f"    [warning] only {n_found}/{n_samples} perturbations stayed within "
              f"the sub-level set (final epsilon={eff_epsilon:.4g} as a fraction of "
              f"||theta||={weight_norm:.3g}, {n_tries} total tries). "
              f"Proceeding with the {n_found} found.")
    if n_found < 6:
        print("    [warning] fewer than 6 valid perturbations -- TFC is not "
              "meaningfully estimable here; returning NaNs (see Section 8.1: "
              "'when is TFC undefined').")
        return {"tfc": float("nan"), "tfc_ci_low": float("nan"), "tfc_ci_high": float("nan"),
                "d_box": float("nan"), "d_box_ci_low": float("nan"), "d_box_ci_high": float("nan"),
                "persistence": float("nan"), "k_components": 0, "variance_explained": float("nan"),
                "n_valid_perturbations": n_found}

    perturbations = np.array(perturbations)
    n_eff = len(perturbations)

    pca_full = PCA(n_components=min(n_eff - 1, weights.numel())).fit(perturbations)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    k = int(np.argmax(cumvar >= variance_threshold) + 1) if cumvar.max() >= variance_threshold else len(cumvar)
    k = max(2, min(k, max_k, n_eff - 1))

    pca = PCA(n_components=k)
    projected = pca.fit_transform(perturbations)

    d_box, d_box_ci = estimate_box_counting_dim(projected)

    result = ripser(projected, maxdim=1)  # H0, H1 — H2 needs more points than a pilot has
    dgms = result["dgms"]

    def total_persistence(dgm):
        finite = dgm[~np.isinf(dgm).any(axis=1)] if len(dgm) else dgm
        return float(np.sum(finite[:, 1] - finite[:, 0])) if len(finite) else 0.0

    lifetimes = [total_persistence(dgm) for dgm in dgms]
    pers_max = max(max(lifetimes), 1e-8)
    lambdas = [1.0 / pers_max] * len(dgms)
    persistence_sum = sum(l * lam for l, lam in zip(lifetimes, lambdas))

    tfc = d_box * (1 + persistence_sum)

    tfc_boot = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n_eff, size=n_eff, replace=True)
        boot_data = projected[idx]
        d_boot, _ = estimate_box_counting_dim(boot_data)
        rb = ripser(boot_data, maxdim=1)
        pers_boot = sum(total_persistence(dgm) for dgm in rb["dgms"])
        tfc_boot.append(d_boot * (1 + pers_boot / pers_max))
    tfc_ci = (float(np.percentile(tfc_boot, 2.5)), float(np.percentile(tfc_boot, 97.5)))
    # Guard against a degenerate CI (near-zero variance can push the lower
    # percentile above the point estimate); clip so downstream plotting
    # never receives a negative error-bar length.
    tfc_ci = (min(tfc_ci[0], tfc), max(tfc_ci[1], tfc))

    return {
        "tfc": tfc, "tfc_ci_low": tfc_ci[0], "tfc_ci_high": tfc_ci[1],
        "d_box": d_box, "d_box_ci_low": d_box_ci[0], "d_box_ci_high": d_box_ci[1],
        "persistence": persistence_sum, "k_components": k,
        "variance_explained": float(np.sum(pca.explained_variance_ratio_)),
        "n_valid_perturbations": n_eff,
    }


# =====================================================================
# 5. GRID OF TRAINING CONFIGURATIONS
# =====================================================================
# This is intentionally a small grid so the whole pilot finishes quickly.
# Increase it (more seeds, more lr/batch-size values) once you've confirmed
# the pipeline runs end-to-end. Each entry becomes one "point" in the
# TFC-vs-generalization-gap scatter plot.

GRID_CONFIGS = [
    RunConfig(name="bs8_lr3e-4_wd0.0",   seed=0, batch_size=8,  lr=3e-4, weight_decay=0.0),
    RunConfig(name="bs32_lr3e-4_wd0.0",  seed=0, batch_size=32, lr=3e-4, weight_decay=0.0),
    RunConfig(name="bs128_lr3e-4_wd0.0", seed=0, batch_size=128, lr=3e-4, weight_decay=0.0),
    RunConfig(name="bs32_lr1e-3_wd0.0",  seed=0, batch_size=32, lr=1e-3, weight_decay=0.0),
    RunConfig(name="bs32_lr3e-4_wd0.1",  seed=0, batch_size=32, lr=3e-4, weight_decay=0.1),
    RunConfig(name="bs32_lr3e-4_wd0.0_seed1", seed=1, batch_size=32, lr=3e-4, weight_decay=0.0),
    RunConfig(name="bs32_lr3e-4_wd0.0_seed2", seed=2, batch_size=32, lr=3e-4, weight_decay=0.0),
    RunConfig(name="bs8_lr1e-3_wd0.0",   seed=0, batch_size=8,  lr=1e-3, weight_decay=0.0),
]


# =====================================================================
# 6. CORRELATION ANALYSIS (Section 6.6 of the paper)
# =====================================================================

def correlation_analysis(tfc_values, gaps, n_bootstrap=2000):
    from scipy.stats import pearsonr, spearmanr, kendalltau

    tfc_values = np.array(tfc_values)
    gaps = np.array(gaps)
    n = len(tfc_values)

    pearson_r, pearson_p = pearsonr(tfc_values, gaps)
    spearman_r, spearman_p = spearmanr(tfc_values, gaps)
    kendall_r, kendall_p = kendalltau(tfc_values, gaps)

    boot_r = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        if len(set(idx)) < 2:
            continue
        r, _ = pearsonr(tfc_values[idx], gaps[idx])
        boot_r.append(r)
    ci_low, ci_high = np.percentile(boot_r, [2.5, 97.5])

    print("\n=== Correlation: TFC vs. generalization gap ===")
    print(f"  n runs              : {n}")
    print(f"  Pearson  r = {pearson_r:+.3f}  (p = {pearson_p:.4f})")
    print(f"  Spearman r = {spearman_r:+.3f}  (p = {spearman_p:.4f})")
    print(f"  Kendall  tau = {kendall_r:+.3f}  (p = {kendall_p:.4f})")
    print(f"  Pearson r 95% bootstrap CI: [{ci_low:+.3f}, {ci_high:+.3f}]")
    print("  NOTE: with only a handful of runs, these estimates have very")
    print("  wide uncertainty. Treat this as a pipeline check, not a claim.")

    return {
        "pearson_r": pearson_r, "pearson_p": pearson_p,
        "spearman_r": spearman_r, "spearman_p": spearman_p,
        "kendall_tau": kendall_r, "kendall_p": kendall_p,
        "pearson_ci_low": ci_low, "pearson_ci_high": ci_high,
    }


# =====================================================================
# 7. MAIN
# =====================================================================

def main():
    print("Loading corpus...")
    train_text, val_text = load_text_corpus()
    tokenizer = CharTokenizer(train_text + val_text)
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)
    print(f"Vocab size: {tokenizer.vocab_size}  "
          f"Train chars: {len(train_ids)}  Val chars: {len(val_ids)}")

    results = []
    for run_cfg in GRID_CONFIGS:
        print(f"\n--- Training run: {run_cfg.name} ---")
        model, train_loss, val_loss, gen_gap = train_one_run(
            run_cfg, train_ids, val_ids, tokenizer.vocab_size
        )

        print(f"  [{run_cfg.name}] computing TFC ...")
        tfc_out = estimate_tfc(model, train_ids, run_cfg, seed=run_cfg.seed)
        print(f"  [{run_cfg.name}] TFC = {tfc_out['tfc']:.4f}  "
              f"(95% CI [{tfc_out['tfc_ci_low']:.4f}, {tfc_out['tfc_ci_high']:.4f}])  "
              f"d_box = {tfc_out['d_box']:.4f}")

        row = {
            **asdict(run_cfg),
            "train_loss": train_loss, "val_loss": val_loss, "gen_gap": gen_gap,
            **tfc_out,
        }
        results.append(row)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- Save results table ----
    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv("tfc_pilot_results.csv", index=False)
    print(f"\nSaved results table to tfc_pilot_results.csv ({len(df)} rows)")
    print(df[["name", "tfc", "d_box", "gen_gap", "val_loss"]].to_string(index=False))

    df_valid = df.dropna(subset=["tfc"]).copy()
    n_dropped = len(df) - len(df_valid)
    if n_dropped > 0:
        print(f"\n[note] {n_dropped} run(s) had an undefined TFC (too few valid "
              f"perturbations survived the sub-level-set filter -- see the "
              f"warnings above) and are excluded from the correlation analysis "
              f"and plot below, consistent with Section 8.1 of the paper.")
    if len(df_valid) < 3:
        print("\n[warning] fewer than 3 runs have a defined TFC value -- "
              "correlation analysis is not meaningful. Increase GRID_CONFIGS, "
              "epsilon, or loss_slack and re-run.")
        return

    # ---- Correlation analysis ----
    stats = correlation_analysis(df_valid["tfc"].values, df_valid["gen_gap"].values)
    with open("tfc_pilot_correlation_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    # ---- Scatter plot ----
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5))
        xerr_low = np.clip(df_valid["tfc"] - df_valid["tfc_ci_low"], 0, None)
        xerr_high = np.clip(df_valid["tfc_ci_high"] - df_valid["tfc"], 0, None)
        ax.errorbar(
            df_valid["tfc"], df_valid["gen_gap"],
            xerr=[xerr_low, xerr_high],
            fmt="o", capsize=3, color="#1f3a5f", ecolor="#9ab0cc",
        )
        for _, row in df_valid.iterrows():
            ax.annotate(row["name"], (row["tfc"], row["gen_gap"]),
                        fontsize=6, alpha=0.7, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("TFC (estimated)")
        ax.set_ylabel("Generalization gap (val_loss − train_loss)")
        ax.set_title(f"TFC vs. generalization gap — pilot study (n={len(df_valid)})\n"
                      f"Pearson r = {stats['pearson_r']:+.2f}, "
                      f"95% CI [{stats['pearson_ci_low']:+.2f}, {stats['pearson_ci_high']:+.2f}]")
        plt.tight_layout()
        plt.savefig("tfc_pilot_scatter.png", dpi=200)
        print("Saved scatter plot to tfc_pilot_scatter.png")
    except ImportError:
        print("matplotlib not available — skipping plot.")


if __name__ == "__main__":
    main()


# =====================================================================
# SCALING UP: how to move from this pilot toward the full protocol
# =====================================================================
# 1. Real GPT-2 instead of TinyGPT:
#       from transformers import GPT2LMHeadModel, GPT2Tokenizer
#       model = GPT2LMHeadModel.from_pretrained("gpt2")
#       tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
#    You will then fine-tune `model` under each RunConfig instead of
#    training TinyGPT from scratch, and `extract_weights`/`set_weights`
#    work unchanged since they operate on any nn.Module.
#
# 2. More seeds and configurations: extend GRID_CONFIGS. With n ~ 8 runs,
#    correlation estimates are extremely noisy (see the printed CI width).
#    The paper's protocol proposes 5 seeds x 9 models x 6 datasets — plan
#    compute budget accordingly (Section 5.2 of the paper has memory-cost
#    estimates).
#
# 3. More datasets: repeat the whole pipeline (train_ids/val_ids) for each
#    dataset in Section 6.2 of the paper (GLUE, SQuAD, HellaSwag, etc. via
#    the HuggingFace `datasets` library) and track dataset as a column in
#    the results table.
#
# 4. Comparison baselines (Section 6.5 of the paper): compute Hessian
#    eigenvalues (e.g. via the `pyhessian` package), SAM sharpness, or
#    other baselines for the same trained models and add them as columns
#    to `results` so you can compare TFC against them directly.
#
# 5. Report honestly: state model size, dataset size, number of runs, and
#    training steps explicitly in any write-up — these determine how much
#    weight the correlation numbers can bear.

