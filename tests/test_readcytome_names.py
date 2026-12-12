"""readCytome names genes the same way for a whole file as for a gene subset (v0.16.2).

``cytome.from_anndata`` stores 10x ``var['gene_ids']`` (Ensembl) as the unique ``gene_id`` and the AnnData's
var_names as ``symbol``; ``cytome.to_anndata`` indexes var by ``gene_id``. Until v0.16.1 ``readCytome(path)``
returned those ids and ignored ``gene_name_column``, while ``readCytome(path, genes=...)``,
``prepareLRInteraction``, ``prepareLRBackground`` and ``runLARIS`` on the same file used the symbols, so an
AnnData read back from such a cytome matched no ligand or receptor by name.
"""

import contextlib
import io
import warnings

import numpy as np
import pandas as pd
import pytest
import anndata as ad
import scipy.sparse as sp

import laris as la
from laris.tools import _utils as U

cytome = pytest.importorskip("cytome")

KW = dict(n_pool=40, n_matched_genes=6, use_rep_spatial="X_spatial", verbosity=0)
SYMBOLS = ["CXCL12", "CXCR4", "CD44", "SPP1", "TGFB1", "TGFBR2"]


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fn(*args, **kwargs)


def _write(A, path):
    _quiet(cytome.from_anndata, A, output=str(path)).close()
    return str(path)


def _small(names, gene_ids=True, seed=0):
    """Toy AnnData; with 10x-style var['gene_ids'] unless gene_ids=False."""
    var = pd.DataFrame(index=pd.Index(names))
    if gene_ids:
        var["gene_ids"] = [f"ENSG{i:011d}" for i in range(len(names))]
    X = sp.random(60, len(names), density=0.4, random_state=seed, format="csr", dtype=np.float32)
    A = _quiet(ad.AnnData, X=X, var=var)                  # repeated names warn
    A.obs["ct"] = pd.Categorical(np.random.default_rng(seed).choice(["A", "B"], 60))
    return A


def _planted(n=900, g=80):
    """As tests/test_cytome_parity._make (float32, genes in order), with 10x-style gene ids."""
    rng = np.random.default_rng(0)
    X = sp.random(n, g, density=0.25, random_state=1, data_rvs=lambda k: rng.poisson(4, k) + 1).tolil()
    coords = rng.random((n, 2)) * 100
    blob = np.linalg.norm(coords - [50, 50], axis=1) < 25
    ct = np.where(rng.random(n) < 0.5, "A", "B")
    X[np.flatnonzero(blob & (ct == "A")), 0] = 30
    X[np.flatnonzero(blob & (ct == "B")), 1] = 30
    X[:, g - 10:] = rng.poisson(6, (n, 10)) + 1
    X = X.tocsr()
    X.data = np.log1p(X.data * 1.7)
    A = ad.AnnData(X=sp.csr_matrix(X, dtype=np.float32),
                   var=pd.DataFrame({"gene_ids": [f"ENSG{i:011d}" for i in range(g)]},
                                    index=[f"G{i:03d}" for i in range(g)]))
    A.obsm["X_spatial"] = coords
    A.obs["ct"] = pd.Categorical(ct)
    lr_df = pd.DataFrame({"ligand": [f"G{i:03d}" for i in range(0, 24, 2)],
                          "receptor": [f"G{i:03d}" for i in range(1, 24, 2)]})
    return A, lr_df


def test_whole_file_read_uses_the_names_the_cytome_was_written_with(tmp_path):
    A = _small(SYMBOLS)
    W = la.pp.readCytome(_write(A, tmp_path / "tenx.cytome"))
    assert list(W.var_names) == SYMBOLS                       # v0.16.1: the Ensembl ids
    assert list(W.var["gene_id"]) == list(A.var["gene_ids"])  # the ids are kept
    assert W.var.index.name is None
    np.testing.assert_array_equal(W.X.toarray(), A.X.toarray())


def test_whole_file_and_subset_reads_agree(tmp_path):
    path = _write(_small(SYMBOLS), tmp_path / "tenx.cytome")
    genes = ["SPP1", "CXCL12", "TGFBR2"]
    W = la.pp.readCytome(path)
    S = la.pp.readCytome(path, genes=genes)
    assert list(S.var_names) == genes
    np.testing.assert_array_equal(W[:, genes].X.toarray(), S.X.toarray())


@pytest.mark.parametrize("column,expected", [("gene_id", "ids"), ("symbol", "names")])
def test_gene_name_column_applies_to_whole_file_reads(tmp_path, column, expected):
    A = _small(SYMBOLS)
    W = la.pp.readCytome(_write(A, tmp_path / "tenx.cytome"), gene_name_column=column)
    want = list(A.var["gene_ids"]) if expected == "ids" else SYMBOLS
    assert list(W.var_names) == want


def test_a_cytome_without_symbols_keeps_its_names(tmp_path):
    """The common case (var_names stored as gene_id, no symbol) reads as before."""
    W = la.pp.readCytome(_write(_small(SYMBOLS, gene_ids=False), tmp_path / "plain.cytome"))
    assert list(W.var_names) == SYMBOLS
    assert list(W.var["gene_id"]) == SYMBOLS


def test_a_repeated_symbol_stays_repeated(tmp_path):
    names = ["CXCL12", "TBCE", "TBCE", "CD44"]
    path = _write(_small(names), tmp_path / "dup.cytome")
    W = la.pp.readCytome(path)
    assert list(W.var_names) == names                         # not made unique: as written
    assert W.var["gene_id"].is_unique
    S = la.pp.readCytome(path, genes=["TBCE"])                # a subset keeps the first column
    np.testing.assert_array_equal(S.X.toarray().ravel(), W.X[:, 1].toarray().ravel())


def test_lr_scores_and_null_from_a_read_back_equal_the_cytome_paths(tmp_path):
    """The end-user bug: an AnnData read back from a 10x-style cytome is a stand-in for the cytome."""
    A, lr_df = _planted()
    path = _write(A, tmp_path / "planted.cytome")
    A_mem = la.pp.readCytome(path)
    assert list(A_mem.var_names) == list(A.var_names)
    lr_mem = _quiet(la.tl.prepareLRInteraction, A_mem, lr_df, use_rep_spatial="X_spatial")
    lr_ref = _quiet(la.tl.prepareLRInteraction, A, lr_df, use_rep_spatial="X_spatial")
    assert list(lr_mem.var_names) == list(lr_ref.var_names) and lr_mem.n_vars == len(lr_df)
    np.testing.assert_array_equal(lr_mem.X.toarray(), lr_ref.X.toarray())
    a = _quiet(la.tl.prepareLRBackground, A_mem, lr_df, **KW)
    b = _quiet(la.tl.prepareLRBackground, path, lr_df, **KW)
    assert a.gene_index.equals(b.gene_index)
    for side in ("matched_ligand", "matched_receptor"):
        ma, mb = getattr(a, side), getattr(b, side)
        assert list(ma) == list(mb)
        for gene in ma:
            np.testing.assert_array_equal(ma[gene], mb[gene], err_msg=f"{side}[{gene}]")
    for table in ("P", "Q"):
        np.testing.assert_array_equal(getattr(a, table), getattr(b, table), err_msg=table)


def test_duplicate_error_says_where_a_cytomes_names_come_from():
    with pytest.raises(ValueError, match="Gene names must be unique.*'symbol' column"):
        U._require_unique_gene_names(["A", "B", "A"], "cytome gene table")
    with pytest.raises(ValueError, match=r"Make them unique \(e\.g\. var_names_make_unique\(\)\)"):
        U._require_unique_gene_names(["A", "B", "A"], "var_names")
