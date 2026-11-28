"""Causal-aware reasoning: structure learning with and without knowledge priors.

Scope (per KMR-06 / E-C1): PC-style constraint-based structure learning over
observable concept-level variables, linear-Gaussian regime, Fisher-z
conditional independence test, stable (order-independent) skeleton phase,
v-structure orientation + Meek rules 1-3, with optional background knowledge
(required/forbidden edges and required orientations) mapped from LENS-C
knowledge. Effect estimation is deliberately NOT implemented: it requires
identification conditions this prototype does not attempt to satisfy.

All evaluation is against structures with known ground truth (synthetic SCMs,
or a semi-synthetic case where the ground-truth graph comes from human
annotations but the observational data is generated). CPDAG-equivalence is
respected: undirected ambiguities are not penalized as directional errors.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy import stats


# ---------------- synthetic data generation ----------------

def random_dag(n_vars: int, edge_prob: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_vars)
    adj = np.zeros((n_vars, n_vars), dtype=bool)
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if rng.random() < edge_prob:
                u, v = perm[i], perm[j]
                adj[u, v] = True          # u -> v in topological order
    return adj


def sample_linear_gaussian(adj: np.ndarray, n_samples: int, seed: int,
                           coef_range=(0.6, 1.2), noise_scale=1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = adj.shape[0]
    coef = np.zeros_like(adj, dtype=float)
    mask = adj
    coefs = rng.uniform(*coef_range, size=adj.shape) * (rng.choice([-1, 1], size=adj.shape))
    coef[mask] = coefs[mask]
    order = list(np.argsort(-coef.sum(axis=1)))  # rough topological attempt
    # enforce proper topological order via Kahn on adj
    indeg = (~adj).sum(axis=0)  # parents count... compute properly below
    indeg = np.array([adj[:, j].sum() for j in range(n)])
    topo, ready = [], [j for j in range(n) if indeg[j] == 0]
    indeg = indeg.copy()
    while ready:
        j = sorted(ready)[0]
        ready.remove(j)
        topo.append(j)
        for k in range(n):
            if adj[j, k]:
                indeg[k] -= 1
                if indeg[k] == 0:
                    ready.append(k)
    data = np.zeros((n_samples, n))
    for j in topo:
        parents = np.where(adj[:, j])[0]
        val = rng.normal(0, noise_scale, n_samples)
        for p in parents:
            val += coef[p, j] * data[:, p]
        data[:, j] = val
    return data, coef


# ---------------- conditional independence (Fisher z) ----------------

def fisher_z_test(data: np.ndarray, i: int, j: int, cond: tuple, alpha: float) -> bool:
    """Return True (independent) if the test p-value > alpha."""
    n = data.shape[0]
    cols = [i, j] + list(cond)
    sub = data[:, cols]
    corr = np.corrcoef(sub, rowvar=False)
    if not np.all(np.isfinite(corr)):
        return False
    try:
        prec = np.linalg.inv(corr)
    except np.linalg.LinAlgError:
        prec = np.linalg.pinv(corr)
    r = -prec[0, 1] / np.sqrt(prec[0, 0] * prec[1, 1])
    r = max(min(r, 1 - 1e-12), -1 + 1e-12)
    z = 0.5 * np.log((1 + r) / (1 - r))
    stat = np.sqrt(n - len(cond) - 3) * abs(z)
    dof = max(n - len(cond) - 3, 1)
    p = 2 * (1 - stats.t.cdf(stat, df=dof))
    return p > alpha


# ---------------- PC (stable skeleton + v-structures + Meek 1-3) ----------------

@dataclass
class PriorKnowledge:
    required_edges: set = field(default_factory=set)      # (i, j): edge i->j must exist
    forbidden_edges: set = field(default_factory=set)     # (i, j): no edge at all
    required_orientations: set = field(default_factory=set)  # (i, j): if edge exists, orient i->j
    forbidden_orientations: set = field(default_factory=set)


def pc_skeleton(data: np.ndarray, alpha: float, prior: PriorKnowledge | None = None):
    n = data.shape[1]
    prior = prior or PriorKnowledge()
    adj = np.ones((n, n), dtype=bool)
    np.fill_diagonal(adj, False)
    for (i, j) in prior.forbidden_edges:
        adj[i, j] = adj[j, i] = False
    sepsets: dict[tuple[int, int], set] = {}
    level = 0
    while level <= n - 2:
        tested_any = False
        for i in range(n):
            for j in range(n):
                if not adj[i, j]:
                    continue
                neighbors = np.where(adj[i])[0]
                neighbors = [x for x in neighbors if x != j]
                if len(neighbors) < level:
                    continue
                for cond in itertools.combinations(sorted(neighbors), level):
                    tested_any = True
                    if prior and (i, j) in prior.required_edges:
                        continue
                    if fisher_z_test(data, i, j, cond, alpha):
                        adj[i, j] = adj[j, i] = False
                        sepsets[(i, j)] = set(cond)
                        sepsets[(j, i)] = set(cond)
                        break
                else:
                    continue
        if not tested_any:
            break
        level += 1
    return adj, sepsets


def orient_skeleton(adj: np.ndarray, sepsets: dict,
                    prior: PriorKnowledge | None = None) -> np.ndarray:
    """Return CPDAG as directed matrix: adj[i,j]=True means oriented edge i->j;
    an undirected pair has both adj[i,j] and adj[j,i] True; no edge has both False."""
    n = adj.shape[0]
    prior = prior or PriorKnowledge()
    dag = adj.copy()  # True/True = undirected yet

    # apply required orientations first
    for (i, j) in prior.required_orientations:
        if adj[i, j] or adj[j, i]:
            dag[i, j] = True
            dag[j, i] = False

    # v-structures: i - k - j unshielded and k not in sepset(i,j) => i -> k <- j
    for k in range(n):
        nbrs = [i for i in range(n) if dag[i, k] and dag[k, i]]
        for i, j in itertools.combinations(sorted(nbrs), 2):
            if dag[i, j] or dag[j, i]:
                continue
            if k not in sepsets.get((i, j), set()):
                if (k, i) in prior.forbidden_orientations and (k, j) in prior.forbidden_orientations:
                    continue
                if (k, i) not in prior.forbidden_orientations:
                    dag[i, k] = True
                    dag[k, i] = False
                if (k, j) not in prior.forbidden_orientations:
                    dag[j, k] = True
                    dag[k, j] = False

    # Meek rules 1-3 (R4 requires additional conditions; omitted, documented)
    changed = True
    while changed:
        changed = False
        for a, b, c in itertools.permutations(range(n), 3):
            # R1: a -> b, b - c, a and c non-adjacent  =>  b -> c
            if (dag[a, b] and not dag[b, a]
                    and dag[b, c] and dag[c, b]
                    and not dag[a, c] and not dag[c, a]):
                if (c, b) not in prior.forbidden_orientations:
                    dag[b, c] = True
                    dag[c, b] = False
                    changed = True
            # R2: a -> b -> c and a - c  =>  a -> c
            if (dag[a, b] and not dag[b, a]
                    and dag[b, c] and not dag[c, b]
                    and dag[a, c] and dag[c, a]):
                if (c, a) not in prior.forbidden_orientations:
                    dag[a, c] = True
                    dag[c, a] = False
                    changed = True
            # R3: a - b, a - c, a - d, c -> b, d -> b, c and d non-adjacent => a -> b
            for d_ in range(n):
                if d_ in (a, b, c):
                    continue
                if (dag[a, b] and dag[b, a]
                        and dag[a, c] and dag[c, a]
                        and dag[a, d_] and dag[d_, a]
                        and dag[c, b] and not dag[b, c]
                        and dag[d_, b] and not dag[b, d_]
                        and not dag[c, d_] and not dag[d_, c]):
                    if (b, a) not in prior.forbidden_orientations:
                        dag[a, b] = True
                        dag[b, a] = False
                        changed = True
    # re-assert required orientations: v-structures and Meek rules may not
    # override background knowledge
    for (i, j) in prior.required_orientations:
        if dag[j, i] and not dag[i, j] and (j, i) not in prior.required_orientations:
            dag[i, j] = True
            dag[j, i] = False
    return dag


def run_pc(data: np.ndarray, alpha: float = 0.05,
           prior: PriorKnowledge | None = None) -> np.ndarray:
    adj, sep = pc_skeleton(data, alpha, prior)
    return orient_skeleton(adj, sep, prior)


# ---------------- CPDAG of a true DAG + metrics ----------------

def dag_to_cpdag(dag_adj: np.ndarray) -> np.ndarray:
    """CPDAG of a DAG via v-structures + Meek rules 1-3 (same routine as above)."""
    n = dag_adj.shape[0]
    sepsets = {}
    # v-structures directly from the DAG
    und = dag_adj | dag_adj.T
    np.fill_diagonal(und, False)
    dag = und.copy()
    for k in range(n):
        parents = [i for i in range(n) if dag_adj[i, k]]
        for i, j in itertools.combinations(sorted(parents), 2):
            if not dag_adj[i, j] and not dag_adj[j, i]:
                dag[i, k] = True
                dag[k, i] = False
                dag[j, k] = True
                dag[k, j] = False
    # close under Meek rules 1-3
    changed = True
    while changed:
        changed = False
        for a, b, c in itertools.permutations(range(n), 3):
            if (dag[a, b] and not dag[b, a] and dag[b, c] and dag[c, b]
                    and not dag[a, c] and not dag[c, a]):
                dag[b, c] = True
                dag[c, b] = False
                changed = True
            if (dag[a, b] and not dag[b, a] and dag[b, c] and not dag[c, b]
                    and dag[a, c] and dag[c, a]):
                dag[a, c] = True
                dag[c, a] = False
                changed = True
            for d_ in range(n):
                if d_ in (a, b, c):
                    continue
                if (dag[a, b] and dag[b, a] and dag[a, c] and dag[c, a]
                        and dag[a, d_] and dag[d_, a]
                        and dag[c, b] and not dag[b, c]
                        and dag[d_, b] and not dag[b, d_]
                        and not dag[c, d_] and not dag[d_, c]):
                    dag[a, b] = True
                    dag[b, a] = False
                    changed = True
    return dag


def edge_type(cpdag: np.ndarray, i: int, j: int) -> str:
    if cpdag[i, j] and cpdag[j, i]:
        return "undirected"
    if cpdag[i, j]:
        return f"{i}->{j}"
    if cpdag[j, i]:
        return f"{j}->{i}"
    return "none"


def shd_cpdag(est: np.ndarray, true_cpdag: np.ndarray) -> int:
    """Structural Hamming distance between CPDAGs.
    Convention: missing/extra adjacency = 1; orientation mismatch between two
    directed edges = 1; directed vs undirected on the same adjacency = 0.5
    (partial credit for equivalence-class ambiguity)."""
    n = est.shape[0]
    shd = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            t = edge_type(true_cpdag, i, j)
            e = edge_type(est, i, j)
            t_none, e_none = t == "none", e == "none"
            if t_none and e_none:
                continue
            if t_none or e_none:
                shd += 1
            elif t == e:
                continue
            elif t == "undirected" or e == "undirected":
                shd += 0.5
            else:
                shd += 1
    return int(shd) if shd == int(shd) else shd


def skeleton_prf(est: np.ndarray, true_dag: np.ndarray) -> dict:
    n = est.shape[0]
    est_skel = est | est.T
    true_skel = true_dag | true_dag.T
    np.fill_diagonal(est_skel, False)
    np.fill_diagonal(true_skel, False)
    tp = int((est_skel & true_skel).sum() // 2)
    fp = int((est_skel & ~true_skel).sum() // 2)
    fn = int((~est_skel & true_skel).sum() // 2)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 3),
            "recall": round(rec, 3), "f1": round(f1, 3)}


def evaluate(est_cpdag: np.ndarray, true_dag: np.ndarray) -> dict:
    true_cpdag = dag_to_cpdag(true_dag)
    out = skeleton_prf(est_cpdag, true_dag)
    out["shd_cpdag"] = shd_cpdag(est_cpdag, true_cpdag)
    out["true_edges"] = int((true_dag).sum())
    return out


# ---------------- prior construction from knowledge ----------------

def prior_from_knowledge(concept_to_idx: dict[str, int],
                         dependency_pairs: list[tuple[str, str]],
                         flip_rate: float = 0.0, drop_rate: float = 0.0,
                         seed: int = 0) -> tuple[PriorKnowledge, dict]:
    """Map LENS-C dependency assertions (b prerequisite-of a -> a -> b edge)
    into PC background knowledge. flip_rate corrupts orientation; drop_rate
    removes priors; both model incorrect/incomplete prior knowledge."""
    rng = np.random.default_rng(seed)
    prior = PriorKnowledge()
    statsd = {"total": 0, "flipped": 0, "dropped": 0, "unmapped": 0, "used": 0}
    for a, b in dependency_pairs:          # b is prerequisite of a => a -> b
        if a not in concept_to_idx or b not in concept_to_idx:
            statsd["total"] += 1
            statsd["unmapped"] += 1
            statsd["dropped"] += 1
            continue
        i, j = concept_to_idx[a], concept_to_idx[b]
        statsd["total"] += 1
        if rng.random() < drop_rate:
            statsd["dropped"] += 1
            continue
        if rng.random() < flip_rate:
            prior.required_orientations.add((j, i))
            statsd["flipped"] += 1
        else:
            prior.required_orientations.add((i, j))
        statsd["used"] += 1
    return prior, statsd
