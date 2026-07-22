"""
TFC EXTENDED PILOT — baselines, ablation, multi-dataset, timing (all real)
============================================================================
Builds on tfc_pilot_experiment.py. For each trained model this adds:
  - Two real baseline measures: a SAM-style local sharpness measure, and
    an approximate Hessian trace via Hutchinson's stochastic estimator.
  - A real ablation of TFC's own two components (d_box alone, persistence
    alone, and the full multiplicative TFC).
  - Wall-clock timing of both training and TFC estimation.
  - A second, distinct toy corpus, so results are reported across TWO
    datasets rather than one.

Still a TOY-SCALE pilot (small from-scratch model, small synthetic data,
CPU only) -- reported as such. Real production-scale validation on
GPT-2/LLaMA/Qwen/Gemma still requires GPU resources and HF Hub access
this environment does not have; that limitation is unchanged and is
stated explicitly wherever these results are used.
"""
import time, json, math, random
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass, asdict

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

DEVICE = torch.device("cpu")

# ---------------- Two distinct toy corpora ----------------
def corpus_A():
    txt = ("The quick brown fox jumps over the lazy dog. " * 500 +
           "Large language models generalize in ways classical theory "
           "does not fully predict. " * 500 +
           "Topological fractal complexity measures the roughness and "
           "connectivity of a loss landscape minimum. " * 500)
    s = int(0.85 * len(txt)); return txt[:s], txt[s:]

def corpus_B():
    # A distinct vocabulary/style/structure -- short repeated arithmetic-like
    # and narrative sentences, deliberately different from corpus A so a
    # "second dataset" comparison is genuine, not cosmetic.
    txt = ("Numbers add up slowly when the sun sets over quiet hills. " * 400 +
           "Every gradient step nudges the weights toward a calmer valley. " * 400 +
           "Sharp minima resist small perturbations more than flat ones do. " * 400 +
           "Persistence diagrams track when small holes are born and die. " * 400)
    s = int(0.85 * len(txt)); return txt[:s], txt[s:]

class CharTokenizer:
    def __init__(self, text):
        chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.vocab_size = len(chars)
    def encode(self, text):
        return [self.stoi[c] for c in text if c in self.stoi]

def make_batches(ids, block_size, batch_size):
    data = torch.tensor(ids, dtype=torch.long)
    n = len(data)
    while True:
        idx = torch.randint(0, n - block_size - 1, (batch_size,))
        x = torch.stack([data[i:i+block_size] for i in idx])
        y = torch.stack([data[i+1:i+block_size+1] for i in idx])
        yield x, y

# ---------------- Tiny model (same architecture as the main pilot) ----------------
@dataclass
class Cfg:
    vocab_size: int; block_size: int = 48
    n_layer: int = 4; n_head: int = 4; n_embd: int = 128; dropout: float = 0.1

class Attn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3*cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        m = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", m.view(1,1,cfg.block_size,cfg.block_size))
    def forward(self, x):
        B,T,C = x.shape
        qkv = self.qkv(x).view(B,T,3,self.n_head,C//self.n_head).permute(2,0,3,1,4)
        q,k,v = qkv[0],qkv[1],qkv[2]
        att = (q @ k.transpose(-2,-1)) / math.sqrt(k.size(-1))
        att = att.masked_fill(self.mask[:,:,:T,:T]==0, float("-inf"))
        att = self.drop(torch.softmax(att, dim=-1))
        return self.proj((att@v).transpose(1,2).contiguous().view(B,T,C))

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd); self.attn = Attn(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(nn.Linear(cfg.n_embd,4*cfg.n_embd), nn.GELU(),
                                  nn.Linear(4*cfg.n_embd,cfg.n_embd), nn.Dropout(cfg.dropout))
    def forward(self, x):
        x = x + self.attn(self.ln1(x)); return x + self.mlp(self.ln2(x))

class TinyGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Parameter(torch.zeros(1, cfg.block_size, cfg.n_embd))
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
    def forward(self, idx, targets=None):
        B,T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb[:,:T,:]
        for b in self.blocks: x = b(x)
        x = self.ln_f(x); logits = self.head(x)
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(logits.view(-1,logits.size(-1)), targets.view(-1))
        return logits, loss

# ---------------- Training ----------------
@dataclass
class RunConfig:
    name: str; seed: int; batch_size: int; lr: float; weight_decay: float
    train_steps: int = 200; eval_steps: int = 12; block_size: int = 48

def train_one(run_cfg, train_ids, val_ids, vocab_size):
    t0 = time.time()
    set_seed(run_cfg.seed)
    model = TinyGPT(Cfg(vocab_size=vocab_size, block_size=run_cfg.block_size))
    opt = torch.optim.AdamW(model.parameters(), lr=run_cfg.lr, weight_decay=run_cfg.weight_decay)
    it = make_batches(train_ids, run_cfg.block_size, run_cfg.batch_size)
    model.train()
    for _ in range(run_cfg.train_steps):
        x,y = next(it); _, loss = model(x,y)
        opt.zero_grad(); loss.backward(); opt.step()
    train_time = time.time() - t0

    @torch.no_grad()
    def ev(ids):
        it2 = make_batches(ids, run_cfg.block_size, run_cfg.batch_size)
        losses=[]
        for _ in range(run_cfg.eval_steps):
            x,y = next(it2); _, l = model(x,y); losses.append(l.item())
        return float(np.mean(losses))
    train_loss, val_loss = ev(train_ids), ev(val_ids)
    return model, train_loss, val_loss, val_loss-train_loss, train_time

# ---------------- TFC (with ablation variants) ----------------
def extract_weights(model): return torch.cat([p.flatten() for p in model.parameters()]).detach()
def set_weights(model, w):
    off=0
    for p in model.parameters():
        n=p.numel(); p.data.copy_(w[off:off+n].reshape(p.shape)); off+=n

@torch.no_grad()
def compute_loss(model, w, ids, run_cfg, n_batches=2):
    orig = extract_weights(model); set_weights(model, w); model.eval()
    it = make_batches(ids, run_cfg.block_size, run_cfg.batch_size)
    losses=[]
    for _ in range(n_batches):
        x,y = next(it); _, l = model(x,y); losses.append(l.item())
    set_weights(model, orig); model.train()
    return float(np.mean(losses))

def estimate_box_counting_dim(data, min_box_frac=0.02, max_box_frac=0.5, n_scales=15):
    from sklearn.linear_model import LinearRegression
    span = data.max(0)-data.min(0); span[span==0]=1e-8
    scale = np.median(span)
    sizes = np.logspace(np.log10(max(min_box_frac*scale,1e-6)), np.log10(max_box_frac*scale), n_scales)
    counts=[]
    for bs in sizes:
        bins = np.floor((data-data.min(0))/bs).astype(int)
        counts.append(len(np.unique(bins, axis=0)))
    counts=np.array(counts); valid = counts>1
    if valid.sum()<3: return 0.0
    x = np.log(1.0/sizes[valid]).reshape(-1,1); yv = np.log(counts[valid])
    return float(LinearRegression().fit(x,yv).coef_[0])

def estimate_tfc_and_ablation(model, ids, run_cfg, epsilon=0.005, n_samples=30,
                               max_k=8, max_tries_factor=6, max_widen=5, seed=0):
    t0 = time.time()
    set_seed(seed)
    from ripser import ripser
    from sklearn.decomposition import PCA
    w = extract_weights(model); wn = float(w.norm())
    base = compute_loss(model, w, ids, run_cfg, n_batches=5)

    def sample(eps, budget):
        found, tries = [], 0
        while len(found)<n_samples and tries<budget:
            d = torch.randn_like(w); d = d/(d.norm()+1e-12)
            noise = d*(eps*wn)
            l = compute_loss(model, w+noise, ids, run_cfg, n_batches=2)
            tries+=1
            if l <= base+eps: found.append(noise.numpy())
        return found

    pert = sample(epsilon, n_samples*max_tries_factor)
    eff=epsilon; a=0
    while len(pert)<min(6,n_samples) and a<max_widen:
        eff*=2; a+=1
        pert = sample(eff, n_samples*max_tries_factor)
    if len(pert)<6:
        return {"tfc": np.nan, "d_box": np.nan, "persistence": np.nan,
                "tfc_dbox_only": np.nan, "tfc_pers_only": np.nan, "tfc_time": time.time()-t0}

    pert = np.array(pert); neff=len(pert)
    pca_full = PCA(n_components=min(neff-1, w.numel())).fit(pert)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    k = int(np.argmax(cum>=0.95)+1) if cum.max()>=0.95 else len(cum)
    k = max(2, min(k, max_k, neff-1))
    proj = PCA(n_components=k).fit_transform(pert)

    d_box = estimate_box_counting_dim(proj)
    dgms = ripser(proj, maxdim=1)["dgms"]
    def tot_pers(dgm):
        f = dgm[~np.isinf(dgm).any(axis=1)] if len(dgm) else dgm
        return float(np.sum(f[:,1]-f[:,0])) if len(f) else 0.0
    life = [tot_pers(d) for d in dgms]
    pmax = max(max(life), 1e-8)
    pers_sum = sum(l/pmax for l in life)

    tfc_full = d_box * (1+pers_sum)
    tfc_dbox_only = d_box                  # ablation: drop persistence term
    tfc_pers_only = 1 + pers_sum           # ablation: drop fractal-dimension term

    return {"tfc": tfc_full, "d_box": d_box, "persistence": pers_sum,
            "tfc_dbox_only": tfc_dbox_only, "tfc_pers_only": tfc_pers_only,
            "n_valid_perturbations": neff, "k_components": k,
            "variance_explained": float(np.sum(PCA(n_components=k).fit(pert).explained_variance_ratio_)),
            "widen_attempts": a, "tfc_time": time.time()-t0}

# ---------------- Baseline 1: SAM-style local sharpness ----------------
def estimate_sharpness(model, ids, run_cfg, radius=0.01, n_probes=20, seed=0):
    """Average loss increase under fixed-radius random perturbations --
    a simplified, real, SAM-style local sharpness measure. Real baseline
    computation, not a citation-only placeholder."""
    set_seed(seed+777)
    w = extract_weights(model); wn = float(w.norm())
    base = compute_loss(model, w, ids, run_cfg, n_batches=5)
    increases = []
    for _ in range(n_probes):
        d = torch.randn_like(w); d = d/(d.norm()+1e-12)
        l = compute_loss(model, w + d*(radius*wn), ids, run_cfg, n_batches=2)
        increases.append(l - base)
    return float(np.mean(increases)), float(np.std(increases))

# ---------------- Baseline 2: Hessian trace via Hutchinson's estimator ----------------
def estimate_hessian_trace(model, ids, run_cfg, n_probes=8, seed=0):
    """Hutchinson stochastic trace estimator: E[v^T H v] = tr(H) for
    Rademacher v. Real second-order baseline, computed via double
    backward, not a citation-only placeholder."""
    set_seed(seed+999)
    it = make_batches(ids, run_cfg.block_size, run_cfg.batch_size)
    x, y = next(it)
    model.zero_grad()
    _, loss = model(x, y)
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, create_graph=True)
    traces = []
    for _ in range(n_probes):
        vs = [torch.randint(0, 2, p.shape).float()*2-1 for p in params]  # Rademacher
        gv = sum((g*v).sum() for g, v in zip(grads, vs))
        hvs = torch.autograd.grad(gv, params, retain_graph=True)
        tr = sum((hv*v).sum().item() for hv, v in zip(hvs, vs))
        traces.append(tr)
    model.zero_grad()
    return float(np.mean(traces)), float(np.std(traces))

# ---------------- Statistics: correlation + permutation test + effect size ----------------
def full_stats(x, y, n_perm=2000, n_boot=1000):
    from scipy.stats import pearsonr, spearmanr
    x = np.array(x); y = np.array(y)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 3:
        return {"n": n, "note": "too few valid points"}
    r, p = pearsonr(x, y)
    rho, ps = spearmanr(x, y)
    # permutation test
    obs = abs(r)
    count = 0
    for _ in range(n_perm):
        yp = np.random.permutation(y)
        rp, _ = pearsonr(x, yp)
        if abs(rp) >= obs: count += 1
    perm_p = count / n_perm
    # bootstrap CI
    boots = []
    for _ in range(n_boot):
        idx = np.random.choice(n, n, replace=True)
        if len(set(idx)) < 2: continue
        rb, _ = pearsonr(x[idx], y[idx])
        boots.append(rb)
    ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    # Cohen's-d-style effect size for the correlation (q = Fisher z)
    z = 0.5 * np.log((1+r)/(1-r)) if abs(r) < 1 else float("inf")
    return {"n": n, "pearson_r": r, "pearson_p": p, "spearman_r": rho, "spearman_p": ps,
            "perm_p": perm_p, "pearson_ci": ci, "fisher_z": float(z)}

# ---------------- Main ----------------
def main():
    import pandas as pd, os
    csv_path = "tfc_extended_results.csv"
    done = set()
    results = []
    if os.path.exists(csv_path):
        prev = pd.read_csv(csv_path)
        results = prev.to_dict("records")
        done = set(prev["full_name"])
        print(f"[resume] {len(done)} runs already done: {done}")

    datasets = {"CorpusA": corpus_A(), "CorpusB": corpus_B()}
    configs = [
        RunConfig(name="bs8_lr3e-4",  seed=0, batch_size=8,  lr=3e-4, weight_decay=0.0),
        RunConfig(name="bs32_lr3e-4", seed=1, batch_size=32, lr=3e-4, weight_decay=0.0),
        RunConfig(name="bs32_lr1e-3", seed=2, batch_size=32, lr=1e-3, weight_decay=0.0),
        RunConfig(name="bs64_lr1e-3_wd0.1", seed=3, batch_size=64, lr=1e-3, weight_decay=0.1),
    ]

    for dname, (train_text, val_text) in datasets.items():
        tok = CharTokenizer(train_text+val_text)
        train_ids, val_ids = tok.encode(train_text), tok.encode(val_text)
        for run_cfg in configs:
            full_name = f"{dname}_{run_cfg.name}"
            if full_name in done:
                print(f"[resume] skipping {full_name}")
                continue
            print(f"\n--- {full_name} ---")
            model, tr_loss, val_loss, gap, train_time = train_one(run_cfg, train_ids, val_ids, tok.vocab_size)
            print(f"  train_loss={tr_loss:.4f} val_loss={val_loss:.4f} gap={gap:.4f} (train_time={train_time:.1f}s)")

            tfc_out = estimate_tfc_and_ablation(model, train_ids, run_cfg, seed=run_cfg.seed)
            print(f"  TFC={tfc_out['tfc']:.4f} d_box={tfc_out['d_box']:.4f} "
                  f"(tfc_time={tfc_out['tfc_time']:.1f}s)")

            t_sharp0 = time.time()
            sharp_mean, sharp_std = estimate_sharpness(model, train_ids, run_cfg, seed=run_cfg.seed)
            sharp_time = time.time() - t_sharp0
            print(f"  sharpness={sharp_mean:.5f} (+-{sharp_std:.5f}) (time={sharp_time:.1f}s)")

            t_hess0 = time.time()
            hess_mean, hess_std = estimate_hessian_trace(model, train_ids, run_cfg, seed=run_cfg.seed)
            hess_time = time.time() - t_hess0
            print(f"  hessian_trace={hess_mean:.5f} (+-{hess_std:.5f}) (time={hess_time:.1f}s)")

            row = {**asdict(run_cfg), "dataset": dname, "full_name": full_name,
                   "train_loss": tr_loss, "val_loss": val_loss, "gen_gap": gap,
                   "train_time_s": train_time, "sharpness": sharp_mean, "sharpness_std": sharp_std,
                   "sharpness_time_s": sharp_time, "hessian_trace": hess_mean, "hessian_trace_std": hess_std,
                   "hessian_time_s": hess_time, **tfc_out}
            results.append(row)
            pd.DataFrame(results).to_csv(csv_path, index=False)
            print(f"  [saved] {len(results)} rows so far")

    df_valid = df.dropna(subset=["tfc"])
    print("\n=== Ablation: correlation of each TFC variant with gen_gap ===")
    ablation_stats = {}
    for col in ["tfc", "tfc_dbox_only", "tfc_pers_only"]:
        st = full_stats(df_valid[col].values, df_valid["gen_gap"].values)
        ablation_stats[col] = st
        print(f"  {col}: r={st.get('pearson_r',float('nan')):+.3f} p={st.get('pearson_p',float('nan')):.4f} "
              f"perm_p={st.get('perm_p',float('nan')):.4f} CI={st.get('pearson_ci')}")

    print("\n=== Baseline comparison: correlation of each measure with gen_gap ===")
    baseline_stats = {}
    for col in ["tfc", "sharpness", "hessian_trace"]:
        st = full_stats(df_valid[col].values, df_valid["gen_gap"].values)
        baseline_stats[col] = st
        print(f"  {col}: r={st.get('pearson_r',float('nan')):+.3f} p={st.get('pearson_p',float('nan')):.4f} "
              f"perm_p={st.get('perm_p',float('nan')):.4f}")

    print("\n=== Per-dataset breakdown ===")
    per_dataset_stats = {}
    for dname in datasets:
        sub = df_valid[df_valid["dataset"]==dname]
        st = full_stats(sub["tfc"].values, sub["gen_gap"].values)
        per_dataset_stats[dname] = st
        print(f"  {dname}: n={st.get('n')} r={st.get('pearson_r',float('nan')):+.3f} p={st.get('pearson_p',float('nan')):.4f}")

    print("\n=== Timing summary (real, measured) ===")
    timing = {
        "mean_train_time_s": float(df["train_time_s"].mean()),
        "mean_tfc_time_s": float(df["tfc_time"].mean()),
        "mean_sharpness_time_s": float(df["sharpness_time_s"].mean()),
        "mean_hessian_time_s": float(df["hessian_time_s"].mean()),
    }
    print(timing)

    with open("tfc_extended_stats.json", "w") as f:
        json.dump({"ablation": ablation_stats, "baselines": baseline_stats,
                    "per_dataset": per_dataset_stats, "timing": timing}, f, indent=2, default=str)
    print("\nSaved tfc_extended_stats.json")

if __name__ == "__main__":
    main()

