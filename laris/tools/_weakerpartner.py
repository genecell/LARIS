"""The weaker-partner test: the significance test of the cell type-specific table (v0.17.0).

One row = ligand L, receptor R, sender cell type A, receiver cell type B. Each partner is ranked, by its specificity
to its cell type, among genes of the same detection, mean and variance in the same data. The statistic is the weaker
partner's rank (the larger of the two); the P value is that rank squared, an upper bound on the chance that two
matched genes drawn independently both rank at least that high (equal to it when both ranks are attainable in sets
of the same size without ties; larger on tied or truncated sets, so the test errs on the cautious side there).

What a small P value says: the pair is more specific to (A, B) than pairs of matched genes are. In a called row of
two different genes both ranks are small: with r calls among the m rows of the family (all its rows, before any cut
of the table), each is below sqrt(alpha * r / m). This does not hold for a pair of one gene with itself between two
cell types (see "P value" below): there the gene is compared with its matched genes on both types at once, and it
can be called with two middling ranks when no matched gene is high in both.
What it does not say:
  - that each partner on its own is more specific than its matched genes. The P value is valid when neither partner
    is special (Wilkinson's maximum tests "both ordinary"). Beside a strongly specific partner, an ordinary gene only
    needs a rank below the square root of the cut-off, so it is called more easily; the two ranks are returned so
    that the weaker partner can be read;
  - that the two proteins bind (the pairing comes from the database);
  - that the two genes lie closer in space than their cell types explain. Positions enter only through the contact
    rule and the guard (a score above 0); a signal that sits within one cell type is not seen;
  - anything across the tissue. Benjamini-Hochberg runs within one sender-receiver pair; in data without signal a
    few percent of the tested sender-receiver pairs still hold a call (1.7% to 4.1% on average in the checks of the
    frozen file, up to 11% in one tissue), so a tissue with many pairs usually has some.

  reference genes  genes detected in >= min_cells cells, minus control features: var['feature_types'] (or
                   'feature_type') other than 'Gene Expression' when that column exists, and names matching CONTROL_RE.
                   LR genes outside the reference are not tested (reported).
  matching         features [detection, log(mean + 1e-8), log(variance + 1e-8)] of the matrix as given, z-scored over
                   the reference. Each LR gene g gets the k/2 nearest reference genes (Euclidean in z-space) that come
                   before it in the order (detection, log mean) and the k/2 nearest that come after it; when one side
                   has fewer, both sides are cut to the smaller count. M_g = {g} + its set.
  k                max(k_min, round(k_fraction * N_ref)); k_fraction = 0.02, k_min = 20; capped at N_ref - 1.
  specificity      the package's own path (_calculate_ligand_receptor_specificity: COSG, mu = 100, 10% / 3-cell
                   detection gate), with every reference gene scored.
  ranks            q_c(g) = #{g' in M_g : S(g', c) >= S(g, c)} / |M_g|   (ties counted against g).
  rows             every database pair x every ordered pair of cell types with >= min_contact_cells cells in direct
                   contact (20-nearest-neighbour graph, built within each section when section_key is given).
  P value          L != R : p = max(q_A(L), q_B(R))^2                     (Wilkinson's maximum)
                   L == R : A == B: p = q_A(L);
                            A != B: p = #{g' in M_L : max(r_A(g'), r_B(g')) <= max(r_A(L), r_B(L))} / |M_L|,
                            r_c = upper rank within M_L.
                   p = 1 when the row's score is <= 0 or the row is missing from the score table (the guard).
  family           L != R : z_A(L) * z_B(R) >= floor, z_c(g) = share of M_g with S > 0 in c;
                   L == R : share of M_L with S > 0 in both A and B >= floor.   floor = 0.01.
  calls            Benjamini-Hochberg within each sender-receiver pair over its family; a call is FDR < alpha = 0.05.

Everything below the imports is the reference implementation that was frozen on 2026-12-15 and run on tissues it had
never seen (SHA-256 of that file: 937727092c607d38d20f19196c6dec104f7237f06d49f4bb02f9286922b6b30f), copied without a
change. Only the imports differ: the reference file loaded the package from a fixed folder; here the package's own
modules are used. tests/test_v0170_weaker_partner.py pins that text by its SHA-256. runLARIS adds, outside this
file, the checks of the input (finite values, no entry stored twice) and the column `test_status`.
"""
from __future__ import annotations

import contextlib
import io
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import _utils as U

CONTROL_RE = re.compile(r"^(?:Blank[-_ ]|BLANK_|NegControl|Negative[-_ ]?Control|UnassignedCodeword|DeprecatedCodeword|"
                        r"SystemControl|Codeword[-_ ]|ERCC-\d|DEPRECATED_|AntiSense_|Intergenic_Control|GenomicControl)",
                        re.IGNORECASE)
DEFAULTS = dict(k=None, k_fraction=0.02, k_min=20, floor=0.01, alpha=0.05, min_cells=3, expressed_pct=0.1, mu=100,
                min_contact_cells=3, n_neighbors_contact=20)


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def control_features(var: pd.DataFrame, names: np.ndarray) -> np.ndarray:
    """True for features that are not genes: a feature-type column other than 'Gene Expression', or a control name."""
    out = np.array([bool(CONTROL_RE.match(str(g))) for g in names])
    for col in ("feature_types", "feature_type"):
        if col in var.columns:
            ft = var[col].astype(str).str.strip().str.lower().to_numpy()
            out |= ft != "gene expression"
            break
    return out


def gene_features(X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detection share, mean and variance of every column of X (cells x genes), as given. X must be non-negative, as
    COSG and the detection gate assume (a negative entry would count as detected here but not in the gate)."""
    Xc = sp.csc_matrix(X, dtype=np.float64)
    Xc.eliminate_zeros()
    if Xc.data.size and (Xc.data < 0).any():
        raise ValueError("the expression matrix has negative values; LARIS needs non-negative expression")
    n = Xc.shape[0]
    nnz = np.diff(Xc.indptr)
    mean = np.asarray(Xc.sum(0)).ravel() / n
    sq = np.asarray(Xc.multiply(Xc).sum(0)).ravel() / n
    var = np.maximum(sq - mean ** 2, 0.0)
    return nnz, mean, var


def matched_sets(Z: np.ndarray, det: np.ndarray, logm: np.ndarray, query: np.ndarray, ref: np.ndarray, k: int):
    """k/2 nearest reference genes before g and k/2 after g in the order (detection, log mean); symmetric truncation."""
    order = np.lexsort((logm[ref], det[ref]))          # primary key detection, then log mean
    rank_in_ref = np.empty(ref.size, dtype=np.int64)
    rank_in_ref[order] = np.arange(ref.size)
    pos_of = {int(g): int(rank_in_ref[i]) for i, g in enumerate(ref)}
    Zr = Z[ref]
    half = k // 2
    out, truncated = {}, 0
    for g in query:
        pg = pos_of[int(g)]
        d2 = ((Zr - Z[g]) ** 2).sum(1)
        below = np.flatnonzero(rank_in_ref < pg)
        above = np.flatnonzero(rank_in_ref > pg)
        need_lo, need_hi = half, k - half
        if below.size < need_lo or above.size < need_hi:
            truncated += 1
            need_lo = need_hi = min(below.size, above.size, half)
        pick = []
        for side, need in ((below, need_lo), (above, need_hi)):
            if need > 0:
                # deterministic: nearest first, ties broken by gene index (AGY 81), so a later version can match exactly
                pick.append(side[np.lexsort((ref[side], d2[side]))[:need]])
        out[int(g)] = ref[np.concatenate(pick)] if pick else np.array([], dtype=np.int64)
    return out, truncated


def contact_counts(coords: np.ndarray, labels: np.ndarray, types: list, obs_names, n_neighbors: int = 20,
                   sections=None) -> np.ndarray:
    """Cells in direct contact for every pair of cell types (the frozen rule), in the order of `types`. `sections`
    (one label per cell, or None) keeps the neighbour graph within each section, as the package does."""
    knn = U._sectioned_kneighbors_graph(np.asarray(coords, float), n_neighbors=n_neighbors, sections=sections,
                                        mode="distance", include_self=False,
                                        tie_breaker=np.asarray(obs_names, dtype=str))
    knn = sp.csr_matrix(U._apply_knn_kernel(knn, sigma="adaptive"))
    tix = {t: i for i, t in enumerate(types)}
    n = len(labels)
    cm = sp.csr_matrix((np.ones(n), (np.array([tix[x] for x in labels]), np.arange(n))), shape=(len(types), n))
    return U._direct_contact_counts(cm @ knn.T, cm)


def upper_ranks(v: np.ndarray) -> np.ndarray:
    """#{j : v_j >= v_i} for every i."""
    s = np.sort(v)
    return v.size - np.searchsorted(s, v, side="left")


def _empty_rows() -> pd.DataFrame:
    cols = ["sender", "receiver", "ligand", "receptor", "S_L", "S_R", "q_L", "q_R", "support", "family", "p_value",
            "p_value_fdr", "called"]
    return pd.DataFrame({c: pd.Series(dtype=object if c in ("sender", "receiver", "ligand", "receptor")
                                      else bool if c in ("family", "called") else float) for c in cols})


def bh_within(p: np.ndarray, grp: np.ndarray) -> np.ndarray:
    adj = np.full(p.shape, np.nan)
    order = np.lexsort((p, grp))
    gs = grp[order]
    bounds = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1], True])
    for s, e in zip(bounds[:-1], bounds[1:]):
        idx = order[s:e]
        m = e - s
        a = np.minimum.accumulate((p[idx] * m / np.arange(1, m + 1))[::-1])[::-1]
        adj[idx] = np.minimum(a, 1.0)
    return adj


def weaker_partner_test(A, db: pd.DataFrame, groupby: str, coords_key: str, score_table: pd.DataFrame | None = None,
                        section_key: str | None = None, **params):
    """Run the test on AnnData A (expression in A.X, as the LARIS run uses it). Returns (rows, report).

    db: DataFrame with 'ligand' and 'receptor' (deduplicated here). score_table: the frozen score's cell-type table
    (sender, receiver, ligand, receptor, interaction_score) for the guard, or None to skip the guard. section_key: column
    of A.obs naming each cell's section, so that the contact graph stays within sections (None: one section)."""
    P = {**DEFAULTS, **params}
    names = np.asarray(A.var_names).astype(str)
    if len(set(names)) != names.size:
        raise ValueError("gene names must be unique")
    db = db[["ligand", "receptor"]].astype(str).drop_duplicates().reset_index(drop=True)
    db = db[db.ligand.isin(names) & db.receptor.isin(names)].reset_index(drop=True)

    # reference genes and features
    nnz, mean, var = gene_features(A.X)
    ctrl = control_features(A.var, names)
    ref = np.flatnonzero((nnz >= P["min_cells"]) & ~ctrl)
    n_ref = int(ref.size)
    if n_ref < 2:
        raise ValueError(f"only {n_ref} reference gene(s) detected in >= {P['min_cells']} cells; the test needs at least 2")
    k = int(P["k"]) if P["k"] is not None else max(int(P["k_min"]), int(round(P["k_fraction"] * n_ref)))
    k = min(k, n_ref - 1)
    det = nnz / A.n_obs
    F = np.column_stack([det, np.log(mean + 1e-8), np.log(var + 1e-8)])
    sd = F[ref].std(0)
    sd = np.where(sd > 0, sd, 1.0)                     # a feature constant over the reference adds no distance
    Z = (F - F[ref].mean(0)) / sd
    in_ref = np.zeros(names.size, bool); in_ref[ref] = True
    pos = pd.Index(names)
    lig_pos = pos.get_indexer(db.ligand); rec_pos = pos.get_indexer(db.receptor)
    testable = in_ref[lig_pos] & in_ref[rec_pos]
    not_tested = sorted(set(names[lig_pos[~in_ref[lig_pos]]]) | set(names[rec_pos[~in_ref[rec_pos]]]))
    db = db[testable].reset_index(drop=True)
    lig_pos, rec_pos = lig_pos[testable], rec_pos[testable]
    base_report = {"params": {**P, "section_key": section_key}, "n_cells": int(A.n_obs), "n_genes": int(names.size),
                   "n_reference_genes": n_ref, "k": int(k), "k_fraction": round(k / n_ref, 4),
                   "control_features_dropped": int(ctrl.sum()), "control_examples": [str(x) for x in names[ctrl][:5]],
                   "lr_pairs_tested": int(len(db)), "lr_genes_not_tested": len(not_tested)}
    if len(db) == 0:
        return _empty_rows(), {**base_report, "calls": 0, "pairs_with_call": 0, "family_pairs": 0,
                               "warnings": ["no database pair has both genes in the reference"]}

    # specificity of every reference gene (the frozen path)
    S = _quiet(U._calculate_ligand_receptor_specificity, A, db, groupby=groupby, mu=P["mu"],
               expressed_pct=P["expressed_pct"], remove_lowly_expressed=True, specificity_reference="lr",
               extra_genes=pd.Index(names[ref]), min_cells=P["min_cells"])
    types = [str(c) for c in S.columns]
    Smat = S.reindex(index=names).fillna(0.0).to_numpy(np.float64)
    T = len(types)

    # matched sets and per-gene ranks
    query = np.unique(np.concatenate([lig_pos, rec_pos]))
    sets, truncated = matched_sets(Z, det, F[:, 1], query, ref, k)
    qi = {int(g): i for i, g in enumerate(query)}
    q = np.ones((query.size, T)); z = np.zeros((query.size, T)); size = np.zeros(query.size, np.int64)
    members = {}
    gaps = []
    for i, g in enumerate(query):
        mem = np.concatenate([[g], sets[int(g)]]).astype(np.int64)
        members[int(g)] = mem
        size[i] = mem.size
        sv = Smat[mem]
        q[i] = (sv >= Smat[g][None, :]).sum(0) / mem.size
        z[i] = (sv > 0).sum(0) / mem.size
        if mem.size > 1:
            o = mem[1:]
            gaps.append(F[g] - F[o].mean(0))
    gaps = np.asarray(gaps).reshape(-1, 3)

    # rows: database pairs x cell-type pairs in contact
    labels = A.obs[groupby].astype(str).to_numpy()
    ncon = contact_counts(np.asarray(A.obsm[coords_key]), labels, types, A.obs_names, P["n_neighbors_contact"],
                          sections=U._resolve_sections(A, section_key, A.n_obs))
    pairs = [(a, b) for a in range(T) for b in range(T) if ncon[a, b] >= P["min_contact_cells"]]
    npair, nlr = len(pairs), len(db)
    if npair == 0:
        return _empty_rows(), {**base_report, "calls": 0, "pairs_with_call": 0, "family_pairs": 0,
                               "warnings": [f"no pair of cell types has >= {P['min_contact_cells']} cells in contact"]}
    li = np.tile(np.array([qi[int(x)] for x in lig_pos]), npair)
    ri = np.tile(np.array([qi[int(x)] for x in rec_pos]), npair)
    ta = np.repeat(np.array([a for a, _ in pairs], dtype=np.int64), nlr)
    tb = np.repeat(np.array([b for _, b in pairs], dtype=np.int64), nlr)
    grp = np.repeat(np.arange(npair), nlr)
    same_gene = np.tile((lig_pos == rec_pos), npair)
    qL, qR = q[li, ta], q[ri, tb]
    p = np.maximum(qL, qR) ** 2
    sup = z[li, ta] * z[ri, tb]
    # one-gene orbit for L == R: its own support share and P value (AGY 80, 2.1.3; support column fixed, AGY 81)
    for r_ in np.flatnonzero(same_gene):
        g = int(query[li[r_]]); a, b = int(ta[r_]), int(tb[r_])
        mem = members[g]
        sa, sb = Smat[mem, a], Smat[mem, b]
        sup[r_] = ((sa > 0) & (sb > 0)).mean()
        if a == b:
            p[r_] = q[li[r_], a]
        else:
            ra, rb = upper_ranks(sa), upper_ranks(sb)
            mx = np.maximum(ra, rb)
            p[r_] = (mx <= mx[0]).sum() / mem.size           # mem[0] is the gene itself
    fam = sup >= P["floor"]
    rows = pd.DataFrame({"sender": np.array(types)[ta], "receiver": np.array(types)[tb],
                         "ligand": db.ligand.to_numpy()[np.tile(np.arange(nlr), npair)],
                         "receptor": db.receptor.to_numpy()[np.tile(np.arange(nlr), npair)],
                         "S_L": Smat[query[li], ta], "S_R": Smat[query[ri], tb], "q_L": qL, "q_R": qR,
                         "support": sup, "family": fam, "p_value": p})
    guarded = 0
    if score_table is not None:
        keys = ["sender", "receiver", "ligand", "receptor"]
        st_ = score_table[keys + ["interaction_score"]].copy()
        for c_ in keys:
            st_[c_] = st_[c_].astype(str)
        if st_.duplicated(keys).any():
            raise ValueError("the score table has more than one row for some (sender, receiver, ligand, receptor)")
        n_before = len(rows)
        rows = rows.merge(st_, on=keys, how="left", validate="many_to_one")
        assert len(rows) == n_before
        bad = ~(rows.interaction_score.to_numpy(float) > 0)
        guarded = int((bad & rows.family.to_numpy() & (rows.p_value.to_numpy() < 1)).sum())
        rows.loc[bad, "p_value"] = 1.0
    f_idx = np.flatnonzero(rows.family.to_numpy())
    fdr = np.full(len(rows), np.nan)
    fdr[f_idx] = bh_within(rows.p_value.to_numpy(float)[f_idx], grp[f_idx])
    rows["p_value_fdr"] = fdr
    rows["called"] = fdr < P["alpha"]
    fam_sizes = np.bincount(grp[f_idx], minlength=npair) if f_idx.size else np.zeros(npair, int)
    m_max = int(fam_sizes.max()) if fam_sizes.size else 0
    floor_ok = (k + 1) ** 2 >= m_max / P["alpha"] if m_max else True
    report = {**base_report, "sets_truncated": int(truncated),
              "same_gene_pairs": int((lig_pos == rec_pos).sum()),
              "cell_types": T, "sender_receiver_pairs_in_contact": npair,
              "family_rows": int(f_idx.size), "family_pairs": int((fam_sizes > 0).sum()), "m_max": m_max,
              "floor_check_ok": bool(floor_ok), "guarded_rows": guarded,
              "matching_gap_det_logmean_logvar": ({"median_abs": [round(float(x), 4) for x in np.median(np.abs(gaps), 0)],
                                                    "mean_signed_own_minus_set": [round(float(x), 4) for x in gaps.mean(0)]}
                                                   if gaps.size else None),
              "calls": int(rows.called.sum()),
              "pairs_with_call": int(rows.loc[rows.called, ["sender", "receiver"]].drop_duplicates().shape[0]),
              "warnings": [w for w, c in (("fewer than 2,500 reference genes", n_ref < 2500),
                                          ("(k + 1)^2 < m_max / alpha: no row can be called on its own", not floor_ok)) if c]}
    report["pairs_with_call_share"] = round(report["pairs_with_call"] / max(report["family_pairs"], 1), 4)
    return rows, report
