# -*- coding: utf-8 -*-
"""
DB-AMAF-GNN: Dual SH encoders (structure + attribute) + parallel GCN streams
with per-layer learnable fusion gates, using global key/query attention.

Reports test accuracy and macro-F1 (at the epoch of best validation accuracy),
mean +/- 95% CI over 10 seeds, on 8 datasets.

Usage:
    python dbamaf_gnn.py                              # all 8 datasets, 20/60/20
    python dbamaf_gnn.py --datasets Texas Cornell     # subset
    python dbamaf_gnn.py --splits 20,60 40,40 60,20   # several train,val splits
    python dbamaf_gnn.py --random 50                  # random search, 50 configs per dataset
    python dbamaf_gnn.py --grid                       # full grid (1728 configs per dataset)
"""
import argparse
import csv
import itertools
import random
import shutil
import time

import numpy as np
from scipy import sparse, stats
from sklearn.metrics import f1_score
from sklearn.neighbors import kneighbors_graph

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Actor, Planetoid, WebKB, WikipediaNetwork
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_scipy_sparse_matrix

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ALL_DATASETS = ["Pubmed", "Cora", "Citeseer", "Texas", "Cornell",
                "Actor", "Squirrel", "Chameleon"]

# ---------------------------------------------------------------------------
# PER-DATASET SETTINGS  (edit these with YOUR tuned values)
# Every dataset can use its own: n_hops, knn_k, hidden, lr, dropout, weight_decay.
# Any key you leave out falls back to DEFAULT_CFG.
# ---------------------------------------------------------------------------
DEFAULT_CFG = dict(n_hops=2, knn_k=5, hidden=64, n_layers=1,
                   lr=0.01, dropout=0.5, weight_decay=5e-4,
                   epochs=1000, patience=200)

DATASET_CFG = {
    # Texas values are from your original script (weight_decay was 5e-4 there).
    "Texas":     dict(n_hops=3, knn_k=5, hidden=64, lr=0.03, dropout=0.7, weight_decay=5e-4),
    # TODO: replace the rows below with your tuned values for each dataset.
    "Cornell":   dict(n_hops=3, knn_k=5, hidden=64, lr=0.03, dropout=0.7, weight_decay=5e-4),
    "Cora":      dict(n_hops=2, knn_k=5, hidden=64, lr=0.01, dropout=0.5, weight_decay=5e-4),
    "Citeseer":  dict(n_hops=2, knn_k=5, hidden=64, lr=0.01, dropout=0.5, weight_decay=5e-4),
    "Pubmed":    dict(n_hops=1, knn_k=5, hidden=64, lr=0.01, dropout=0.5, weight_decay=5e-4),
    "Actor":     dict(n_hops=2, knn_k=5, hidden=64, lr=0.01, dropout=0.5, weight_decay=5e-4),
    "Squirrel":  dict(n_hops=1, knn_k=5, hidden=64, lr=0.01, dropout=0.5, weight_decay=5e-4),
    "Chameleon": dict(n_hops=2, knn_k=5, hidden=64, lr=0.01, dropout=0.5, weight_decay=5e-4),
}

# ---------------------------------------------------------------------------
# PER-DATASET SEEDS  (10 seeds each; edit with the seeds you actually used)
# ---------------------------------------------------------------------------
DEFAULT_SEEDS = [4019585660, 1179344480, 2108550661, 3998013, 3760184429,
                 3998251, 3760184493, 1179344477, 4019585722, 1179344481]

DATASET_SEEDS = {
    "Texas": [4019585660, 1179344480, 2108550661, 3998013, 3760184429,
              3998251, 3760184493, 1179344477, 4019585722, 1179344481],
    # TODO: add the seeds you used for each of the other datasets, e.g.
    # "Cornell": [ ... 10 integers ... ],
    # "Cora":    [ ... ],
    # "Citeseer":[ ... ],
    # "Pubmed":  [ ... ],
    # "Actor":   [ ... ],
    # "Squirrel":[ ... ],
    # "Chameleon":[ ... ],
}

# Search space (used with --grid / --random). Selection is by VALIDATION accuracy.
GRID = dict(
    lr=[0.01, 0.03, 0.05, 0.07],
    dropout=[0.3, 0.5, 0.7],
    weight_decay=[5e-6, 5e-4, 5e-3],
    hidden=[32, 64, 128],
    knn_k=[3, 5, 7, 9],
    n_hops=[0, 1, 2, 3],
)   # 4*3*3*3*4*4 = 1728 combinations per dataset


# -------------------------
# Utilities
# -------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def custom_split_mask(n_nodes, train_ratio=0.2, val_ratio=0.6, seed=None):
    rng = np.random.RandomState(seed) if seed is not None else np.random
    idx = np.arange(n_nodes)
    rng.shuffle(idx)
    n_train = int(train_ratio * n_nodes)
    n_val = int(val_ratio * n_nodes)
    parts = (idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:])
    masks = []
    for p in parts:
        m = torch.zeros(n_nodes, dtype=torch.bool)
        m[p] = True
        masks.append(m)
    return masks


def mean_and_95ci(arr):
    arr = np.array(arr, dtype=np.float64)
    mean = arr.mean() if len(arr) > 0 else 0.0
    sd = arr.std(ddof=1) if len(arr) > 1 else 0.0
    se = sd / np.sqrt(len(arr)) if len(arr) > 0 else 0.0
    t = stats.t.ppf(0.975, df=len(arr) - 1) if len(arr) > 1 else 0.0
    return mean, t * se


def load_dataset(name, retries=6):
    """Load a dataset; retries on network errors (GitHub downloads can time out)."""
    root = "./data"
    for attempt in range(retries):
        try:
            if name in ("Pubmed", "Cora", "Citeseer"):
                return Planetoid(root, name)
            if name in ("Texas", "Cornell"):
                return WebKB(root, name)
            if name == "Actor":
                return Actor(f"{root}/Actor")
            return WikipediaNetwork(root, name.lower(), geom_gcn_preprocess=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] download failed ({attempt + 1}/{retries}): {str(e)[:90]}", flush=True)
            for p in (f"{root}/{name}", f"{root}/{name.lower()}"):
                shutil.rmtree(p, ignore_errors=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Could not download {name}; try again in a few minutes.")


# -------------------------
# Sparse adjacency helpers
# -------------------------
def scipy_adj_from_edge_index(edge_index, num_nodes, add_self_loops=True):
    A = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes).astype(np.float32)
    if add_self_loops:
        A = A + sparse.eye(num_nodes, dtype=np.float32, format="csr")
    return A.tocsr()


def build_weighted_knn_by_cosine(X_np, k=8, include_self=True):
    if X_np.shape[0] <= 1:
        return sparse.csr_matrix((X_np.shape[0], X_np.shape[0]), dtype=np.float32)
    knn = kneighbors_graph(X_np, n_neighbors=min(k, X_np.shape[0] - 1),
                           mode="connectivity", include_self=include_self)
    coo = knn.tocoo()
    row, col = coo.row, coo.col
    norms = np.linalg.norm(X_np, axis=1, keepdims=True)
    Xn = X_np / (norms + 1e-12)
    sims = np.clip(np.sum(Xn[row] * Xn[col], axis=1), 0.0, 1.0)
    W = sparse.coo_matrix((sims, (row, col)), shape=knn.shape).tocsr()
    W.eliminate_zeros()
    return W


def scipy_coo_to_edge_index_and_weight(A_sp):
    A = A_sp.tocoo()
    if A.data.size == 0:
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0,), dtype=torch.float32)
    idx = torch.stack([torch.from_numpy(A.row.astype(np.int64)),
                       torch.from_numpy(A.col.astype(np.int64))], dim=0)
    return idx, torch.from_numpy(A.data.astype(np.float32))


def _to_torch_sparse(A, n):
    A = A.tocoo()
    if A.data.size == 0:
        idx = torch.empty((2, 0), dtype=torch.int64)
        vals = torch.empty((0,), dtype=torch.float32)
    else:
        idx = torch.from_numpy(np.vstack([A.row, A.col]).astype(np.int64))
        vals = torch.from_numpy(A.data.astype(np.float32))
    return torch.sparse_coo_tensor(idx, vals, (n, n)).coalesce()


# -------------------------
# Hop adjacency builders
# -------------------------
def hop_adjacency_list_from_scipy(A_sp, p_max=2, include_self=True):
    A_sp = A_sp.tocsr()
    n = A_sp.shape[0]
    A_bin = A_sp.copy()
    A_bin.data[:] = 1.0

    A_list = [sparse.eye(n, dtype=np.float32, format="csr") if include_self
              else sparse.csr_matrix((n, n), dtype=np.float32)]
    A1 = A_bin.copy()
    if include_self:
        A1 = (A1 - sparse.diags(A1.diagonal())).tocsr()
    A_list.append(A1)

    current = A1.copy()
    for _ in range(2, p_max + 1):
        current = (current @ A_bin).tocsr()
        current.data[:] = 1.0
        current.setdiag(0)
        current.eliminate_zeros()
        A_list.append(current)
    return [_to_torch_sparse(A, n) for A in A_list[:p_max + 1]]


def hop_adjacency_list_weighted(A_sp, p_max=2, include_self=True):
    A = A_sp.tocsr()
    n = A.shape[0]

    A_list = [sparse.eye(n, dtype=np.float32, format="csr") if include_self
              else sparse.csr_matrix((n, n), dtype=np.float32)]
    A1 = A.copy()
    if include_self:
        A1 = (A1 - sparse.diags(A1.diagonal())).tocsr()
    A_list.append(A1)

    current = A1.copy()
    for _ in range(2, p_max + 1):
        current = (current @ A).tocsr()
        current.setdiag(0)
        current.eliminate_zeros()
        A_list.append(current)
    return [_to_torch_sparse(M, n) for M in A_list[:p_max + 1]]


# -------------------------
# Model components
# -------------------------
class SHBlock(nn.Module):
    def __init__(self, in_dim, out_dim, n_hops=3):
        super().__init__()
        self.n_hops = n_hops
        self.Wp = nn.ModuleList([nn.Linear(in_dim, out_dim) for _ in range(n_hops + 1)])
        self.bn = nn.BatchNorm1d(out_dim)
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else None

    def forward(self, x, hop_adj_list):
        Hs = []
        for p in range(self.n_hops + 1):
            A_p = hop_adj_list[p]
            agg = torch.sparse.mm(A_p, x)
            deg = torch.sparse.sum(A_p, dim=1).to_dense().unsqueeze(1).clamp(min=1.0)
            Hs.append(self.Wp[p](agg / deg))

        H_stack = torch.stack(Hs, dim=1)
        # Global key/query attention
        k_global = H_stack.mean(dim=1)
        omega = torch.einsum("nhd,nd->nh", H_stack, k_global)
        alpha = F.softmax(omega, dim=1).unsqueeze(-1)
        out = (alpha * H_stack).sum(dim=1)

        out = F.relu(self.bn(out))
        res = x if self.res_proj is None else self.res_proj(x)
        return F.relu(out + res)


class SHEncoderLayerwise(nn.Module):
    def __init__(self, in_dim, hid_dim, n_layers=1, n_hops=1):
        super().__init__()
        self.blocks = nn.ModuleList()
        cur_in = in_dim
        for _ in range(n_layers):
            self.blocks.append(SHBlock(cur_in, hid_dim, n_hops=n_hops))
            cur_in = hid_dim

    def forward(self, x, hop_adj_list):
        outs, h = [], x
        for blk in self.blocks:
            h = blk(h, hop_adj_list)
            outs.append(h)
        return outs


class DualSH_GCN_ParallelFusion(nn.Module):
    def __init__(self, in_dim, hid_dim, n_classes, n_layers=1, n_hops=1, dropout=0.3):
        super().__init__()
        self.n_layers = n_layers
        self.struct_enc = SHEncoderLayerwise(in_dim, hid_dim, n_layers=n_layers, n_hops=n_hops)
        self.attr_enc = SHEncoderLayerwise(in_dim, hid_dim, n_layers=n_layers, n_hops=n_hops)

        self.gcn_struct = nn.ModuleList()
        self.gcn_attr = nn.ModuleList()
        for i in range(n_layers):
            in_ch = hid_dim * 2 if i == 0 else hid_dim * 3
            self.gcn_struct.append(GCNConv(in_ch, hid_dim))
            self.gcn_attr.append(GCNConv(in_ch, hid_dim))

        self.fusion_mlps = nn.ModuleList([nn.Linear(hid_dim * 2, 1) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)

        self.feat_mlp = nn.Sequential(
            nn.Linear(in_dim, hid_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hid_dim, hid_dim))
        self.classifier = nn.Linear(hid_dim * 2, n_classes)
        self.last_gates = None

    def forward(self, x, struct_hops, attr_hops,
                struct_edge_index, struct_edge_weight,
                attr_edge_index, attr_edge_weight):
        struct_outs = self.struct_enc(x, struct_hops)
        attr_outs = self.attr_enc(x, attr_hops)

        gcn_out = None
        gates_per_layer = []
        for i in range(self.n_layers):
            hs, ha = struct_outs[i], attr_outs[i]
            g_in = torch.cat([hs, ha], dim=1) if i == 0 else torch.cat([hs, ha, gcn_out], dim=1)
            g_in = self.dropout(g_in)

            g_struct = F.relu(self.gcn_struct[i](g_in, struct_edge_index, edge_weight=struct_edge_weight))
            g_attr = F.relu(self.gcn_attr[i](g_in, attr_edge_index, edge_weight=attr_edge_weight))

            gate = torch.sigmoid(self.fusion_mlps[i](torch.cat([g_struct, g_attr], dim=1)))
            gates_per_layer.append(gate.detach().mean().item())
            gcn_out = gate * g_struct + (1.0 - gate) * g_attr

        self.last_gates = gates_per_layer
        final = torch.cat([gcn_out, self.feat_mlp(x)], dim=1)
        return F.log_softmax(self.classifier(self.dropout(final)), dim=1)


# -------------------------
# Preprocessing (done once per dataset/config, reused across seeds)
# -------------------------
_PREP_CACHE = {}


def prepare(dataset_name, n_hops, knn_k):
    key = (dataset_name, n_hops, knn_k)
    if key in _PREP_CACHE:
        return _PREP_CACHE[key]
    _PREP_CACHE.clear()  # keep only one entry to save GPU memory

    dataset = load_dataset(dataset_name)
    data = dataset[0].to(DEVICE)
    n = data.num_nodes
    X = F.normalize(data.x, p=2, dim=1).float().to(DEVICE)
    X_np = X.cpu().numpy()

    struct_A = scipy_adj_from_edge_index(data.edge_index.cpu(), num_nodes=n, add_self_loops=True)
    struct_hops = [A.to(DEVICE) for A in hop_adjacency_list_from_scipy(struct_A, p_max=n_hops)]
    attr_A = build_weighted_knn_by_cosine(X_np, k=knn_k, include_self=True)
    attr_hops = [A.to(DEVICE) for A in hop_adjacency_list_weighted(attr_A, p_max=n_hops)]

    s_ei, s_ew = scipy_coo_to_edge_index_and_weight(struct_A)
    a_ei, a_ew = scipy_coo_to_edge_index_and_weight(attr_A)
    P = dict(data=data, X=X, n=n,
             in_dim=dataset.num_node_features, n_classes=dataset.num_classes,
             struct_hops=struct_hops, attr_hops=attr_hops,
             s_ei=s_ei.to(DEVICE), s_ew=s_ew.to(DEVICE) if s_ew.numel() else None,
             a_ei=a_ei.to(DEVICE), a_ew=a_ew.to(DEVICE) if a_ew.numel() else None)
    _PREP_CACHE[key] = P
    return P


# -------------------------
# Training / evaluation
# -------------------------
def train_one_split_parallel(dataset_name, seed, n_hops=2, knn_k=8, hidden=64,
                             n_layers=1, lr=0.01, epochs=300, patience=200,
                             dropout=0.5, weight_decay=5e-4,
                             train_ratio=0.2, val_ratio=0.6, verbose=False):
    """Returns dict(val_acc, test_acc, macro_f1) at the epoch of best validation accuracy."""
    set_seed(seed)
    P = prepare(dataset_name, n_hops, knn_k)
    data, X = P["data"], P["X"]
    y = data.y

    train_mask, val_mask, test_mask = [
        m.to(DEVICE) for m in custom_split_mask(P["n"], train_ratio, val_ratio, seed)]

    model = DualSH_GCN_ParallelFusion(P["in_dim"], hidden, P["n_classes"],
                                      n_layers=n_layers, n_hops=n_hops, dropout=dropout).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=10, factor=0.5)

    def forward():
        return model(X, P["struct_hops"], P["attr_hops"],
                     struct_edge_index=P["s_ei"], struct_edge_weight=P["s_ew"],
                     attr_edge_index=P["a_ei"], attr_edge_weight=P["a_ew"])

    best_val, wait = -1.0, 0
    best = dict(val_acc=0.0, test_acc=0.0, macro_f1=0.0)

    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.nll_loss(forward()[train_mask], y[train_mask])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            pred = forward().argmax(dim=1)
            val_acc = (pred[val_mask] == y[val_mask]).float().mean().item()
        sched.step(val_acc)

        if val_acc > best_val:
            best_val, wait = val_acc, 0
            y_true = y[test_mask].cpu().numpy()
            y_pred = pred[test_mask].cpu().numpy()
            best = dict(val_acc=val_acc,
                        test_acc=float((y_true == y_pred).mean()),
                        macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)))
        else:
            wait += 1
            if wait >= patience:
                break

        if verbose and (ep % 20 == 0 or ep == epochs - 1):
            print(f"Epoch {ep:03d} | Loss {loss.item():.4f} | Val {val_acc:.4f}")
    return best


# -------------------------
# Multiple-seed runner
# -------------------------
def run_n_runs(dataset_name, seeds, verbose_runs=True, **kwargs):
    runs = {"val_acc": [], "test_acc": [], "macro_f1": []}
    for i, seed in enumerate(seeds):
        r = train_one_split_parallel(dataset_name, seed=seed, **kwargs)
        for k in runs:
            runs[k].append(r[k])
        if verbose_runs:
            print(f"  run {i + 1}/{len(seeds)} | acc={r['test_acc'] * 100:.2f} | "
                  f"macro-F1={r['macro_f1'] * 100:.2f}", flush=True)
    summary = {k: mean_and_95ci(v) for k, v in runs.items()}
    return runs, summary


def parse_splits(items):
    out = []
    for s in items:
        tr, va = s.split(",")
        out.append((float(tr) / 100.0, float(va) / 100.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=ALL_DATASETS)
    ap.add_argument("--splits", nargs="+", default=["20,60"],
                    help='train,val percentages, e.g. "20,60" "40,40" "60,20" (test = remainder)')
    ap.add_argument("--grid", action="store_true",
                    help="full grid search over GRID, selected by mean VALIDATION accuracy")
    ap.add_argument("--random", type=int, default=0, metavar="N",
                    help="random search: evaluate N configs sampled from GRID instead of all 1728")
    ap.add_argument("--search_seeds", type=int, default=3,
                    help="number of seeds used to rank configs during search (final run uses all seeds)")
    ap.add_argument("--search_seed", type=int, default=0, help="RNG seed for the random search")
    args, _ = ap.parse_known_args()   # parse_known_args keeps this working inside Colab
    splits = parse_splits(args.splits)

    rows = []
    for ds in args.datasets:
        for (tr, va) in splits:
            tag = f"{round(tr * 100)}/{round(va * 100)}/{round((1 - tr - va) * 100)}"
            base = {**DEFAULT_CFG, **DATASET_CFG.get(ds, {})}
            seeds = DATASET_SEEDS.get(ds)
            if seeds is None:
                print(f"[warning] no seeds listed for {ds}; using DEFAULT_SEEDS", flush=True)
                seeds = DEFAULT_SEEDS
            if ds not in DATASET_CFG:
                print(f"[warning] no tuned config for {ds}; using DEFAULT_CFG", flush=True)
            print(f"\n######## {ds} | split {tag} | cfg={base} | seeds={seeds}", flush=True)

            if args.grid or args.random:
                keys = list(GRID)
                combos = list(itertools.product(*[GRID[k_] for k_ in keys]))
                if args.random:
                    rng = random.Random(args.search_seed)
                    combos = rng.sample(combos, min(args.random, len(combos)))
                print(f"search: {len(combos)} configs x {args.search_seeds} seeds", flush=True)
                best = None
                for ci_, combo in enumerate(combos):
                    cand = {**base, **dict(zip(keys, combo))}
                    try:
                        _, s_ = run_n_runs(ds, seeds[:args.search_seeds], train_ratio=tr,
                                           val_ratio=va, verbose_runs=False, **cand)
                    except RuntimeError as e:          # e.g. CUDA out of memory for large hops
                        if "out of memory" not in str(e).lower():
                            raise
                        print(f"  skipped (OOM): {dict(zip(keys, combo))}", flush=True)
                        _PREP_CACHE.clear(); torch.cuda.empty_cache()
                        continue
                    v = s_["val_acc"][0]
                    if best is None or v > best[0]:
                        best = (v, cand)
                    print(f"  [{ci_ + 1}/{len(combos)}] val={v * 100:.2f} {dict(zip(keys, combo))}", flush=True)
                cfg = best[1]
                print(f"best config (by validation): {cfg}", flush=True)
            else:
                cfg = base
            runs, summ = run_n_runs(ds, seeds, train_ratio=tr, val_ratio=va, **cfg)

            acc_m, acc_ci = summ["test_acc"]
            f1_m, f1_ci = summ["macro_f1"]
            print(f"==> {ds} [{tag}] acc = {acc_m * 100:.2f} +/- {acc_ci * 100:.2f} | "
                  f"macro-F1 = {f1_m * 100:.2f} +/- {f1_ci * 100:.2f}", flush=True)
            rows.append([ds, tag, f"{acc_m * 100:.2f}", f"{acc_ci * 100:.2f}",
                         f"{f1_m * 100:.2f}", f"{f1_ci * 100:.2f}", str(cfg), str(seeds)])

            with open("results.csv", "w", newline="") as f:     # checkpoint after every dataset/split
                w = csv.writer(f)
                w.writerow(["dataset", "split", "acc_mean", "acc_ci95",
                            "macro_f1_mean", "macro_f1_ci95", "config", "seeds"])
                w.writerows(rows)

    print("\n=== LaTeX cells (acc and macro-F1) ===")
    for tag in dict.fromkeys(r[1] for r in rows):
        sel = [r for r in rows if r[1] == tag]
        print(f"% split {tag} | datasets: {' | '.join(r[0] for r in sel)}")
        print("Acc : " + " & ".join(f"{r[2]}$\\pm${r[3]}" for r in sel) + " \\\\")
        print("F1  : " + " & ".join(f"{r[4]}$\\pm${r[5]}" for r in sel) + " \\\\")


if __name__ == "__main__":
    main()
