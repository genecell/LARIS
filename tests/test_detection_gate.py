"""v0.16.2: the per-cell-type detection gate acts after the specificity unit.

Up to v0.16.1, COSG's low-expression filter zeroed the lowly detected (gene, cell type) entries inside ``cosg.cosg``,
before ``iqrLogNormalize`` fitted each cell type's q0.95 - q0.75 unit, so the threshold rescaled every entry that passed
it. LARIS now runs COSG unfiltered, fits the unit, and then applies the same rule as a 0/1 gate. Checked exactly:

1. gate on = gate off x gate, bit for bit, for both specificity references and with matched-null genes;
2. gate off = the v0.16.1 computation (COSG unfiltered, then iqrLogNormalize over the LR genes);
3. the gate removes exactly what COSG's own filter removes (cosg >= 1.2.1), including the 3-cell floor at 0%;
4. the threshold is a whole number of cells (a gene in exactly 7 of 100 cells passes at 7%);
5. runLARIS: an interaction that passes the gate keeps its score, bit for bit (rescale=False), so the gate only removes;
6. the specificity table's zeros are COSG's zeros or the gate's, nothing else;
7. the in-memory and cytome paths gate identically;
8. parameter validation.
"""
import contextlib
import io
import warnings

import anndata as ad
import cosg
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import laris as la
from laris.tools import _utils as U

SIZES = {"A": 7, "B": 12, "C": 40, "D": 141}   # the 3-cell floor binds in A and B at 10%


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fn(*args, **kwargs)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    labels = np.concatenate([[k] * n for k, n in SIZES.items()])
    n, g = len(labels), 120
    X = rng.random((n, g))
    X[X < 0.85] = 0
    X = sp.csr_matrix(np.log1p(X * 5).astype(np.float32))
    A = ad.AnnData(X=X, obs=pd.DataFrame({"ct": pd.Categorical(labels)}, index=[f"c{i}" for i in range(n)]),
                   var=pd.DataFrame(index=[f"G{i:03d}" for i in range(g)]))
    A.obsm["spatial"] = rng.random((n, 2)) * 100
    lr = pd.DataFrame({"ligand": [f"G{i:03d}" for i in range(0, 80, 2)],
                       "receptor": [f"G{i:03d}" for i in range(1, 81, 2)]})
    return A, lr


def _spec(A, lr, **kw):
    return _quiet(U._calculate_ligand_receptor_specificity, A, lr, groupby="ct", **kw)


def _gate(A, spec, pct, min_cells):
    return U._detection_gate(A[:, list(spec.index)].X, A.obs["ct"].to_numpy(), list(spec.index),
                             list(spec.columns), pct, min_cells)


@pytest.mark.parametrize("reference", ["lr", "all"])
@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("pct,min_cells", [(0.0, 3), (0.1, 3), (0.3, 3), (0.1, 0)])
def test_gate_on_equals_gate_off_times_gate(data, reference, extra, pct, min_cells):
    A, lr = data
    extra_genes = [f"G{i:03d}" for i in range(80, 110)] if extra else None
    kw = dict(expressed_pct=pct, min_cells=min_cells, specificity_reference=reference, extra_genes=extra_genes)
    on = _spec(A, lr, remove_lowly_expressed=True, **kw)
    off = _spec(A, lr, remove_lowly_expressed=False, **kw)
    assert on.index.equals(off.index) and on.columns.equals(off.columns)
    gate = _gate(A, on, pct, min_cells).to_numpy()
    assert np.array_equal(on.to_numpy(), np.where(gate, off.to_numpy(), 0.0))
    if extra:   # the matched-null genes are gated by their own detection
        assert set(extra_genes) <= set(on.index)


def test_gate_off_is_the_v0161_computation(data):
    A, lr = data
    genes = sorted(set(lr.ligand) | set(lr.receptor))
    b = A[:, genes].copy()
    _quiet(cosg.cosg, b, key_added="cosg", mu=100, expressed_pct=0.1, remove_lowly_expressed=False,
           n_genes_user=b.n_vars, groupby="ct")
    raw = cosg.indexByGene(b.uns["cosg"]["COSG"], set_nan_to_zero=True, convert_negative_one_to_zero=True)
    expected = cosg.iqrLogNormalize(raw)
    got = _spec(A, lr, remove_lowly_expressed=False)
    pd.testing.assert_frame_equal(got.reindex(index=expected.index, columns=expected.columns), expected)


@pytest.mark.parametrize("pct", [0.0, 0.05, 0.1, 0.3])
@pytest.mark.parametrize("min_cells", [0, 3, 5])
def test_gate_is_cosgs_rule(data, pct, min_cells):
    if tuple(int(x) for x in cosg.__version__.split(".")[:3]) < (1, 2, 1):
        pytest.skip("COSG's own filter is the same on every path only from cosg 1.2.1")
    A, lr = data
    spec = _spec(A, lr, expressed_pct=pct, min_cells=min_cells, remove_lowly_expressed=True)
    b = A[:, list(spec.index)].copy()
    _quiet(cosg.cosg, b, key_added="cosg", mu=100, expressed_pct=pct, remove_lowly_expressed=True,
           expressed_min_num_cells_in_target_group=min_cells, n_genes_user=b.n_vars, groupby="ct")
    raw = cosg.indexByGene(b.uns["cosg"]["COSG"], set_nan_to_zero=True, convert_negative_one_to_zero=False)
    kept_by_cosg = (raw.reindex(index=spec.index, columns=spec.columns) != -1).to_numpy()
    assert np.array_equal(_gate(A, spec, pct, min_cells).to_numpy(), kept_by_cosg)


def test_threshold_is_a_whole_number_of_cells():
    # 100 cells x 0.07 is 7.000000000000001 in float64: COSG's float rule drops a gene in exactly 7 cells
    X = np.zeros((100, 2))
    X[:7, 0] = 1.0      # 7 of 100 cells
    X[:6, 1] = 1.0      # 6 of 100 cells
    gate = U._detection_gate(sp.csr_matrix(X), np.array(["T"] * 100), ["seven", "six"], ["T"], 0.07, 0)
    assert gate.loc["seven", "T"] and not gate.loc["six", "T"]
    assert 7 < 100 * 0.07   # the float product the whole-number threshold avoids


@pytest.mark.parametrize("pct", [0.05, 0.1])
def test_runLARIS_gate_only_removes(data, pct):
    A, lr = data
    lr_adata = _quiet(la.tl.prepareLRInteraction, A, lr, number_nearest_neighbors=10, use_rep_spatial="spatial")
    kw = dict(by_celltype=True, groupby="ct", use_rep="spatial", use_rep_spatial="spatial",
              n_nearest_neighbors=10, number_nearest_neighbors=10, calculate_pvalues=False, rescale=False)
    key = ["sender", "receiver", "ligand", "receptor"]

    def scores(**extra):
        _, ct = _quiet(la.tl.runLARIS, lr_adata, A, **kw, **extra)
        return ct.set_index(key)["interaction_score"].sort_index()

    off = scores(remove_lowly_expressed_celltype=False)
    on = scores(expressed_pct_celltype=pct).reindex(off.index)
    strict = scores(expressed_pct_celltype=0.15).reindex(off.index)
    for gated in (on, strict):
        kept = gated.to_numpy() != 0
        assert kept.any()
        assert np.array_equal(gated.to_numpy()[kept], off.to_numpy()[kept])      # kept rows: same score, bit for bit
    assert set(np.flatnonzero(strict.to_numpy())) <= set(np.flatnonzero(on.to_numpy()))


def test_zeros_are_cosgs_or_the_gates(data):
    A, lr = data
    spec = _spec(A, lr, expressed_pct=0.1, remove_lowly_expressed=True)
    off = _spec(A, lr, expressed_pct=0.1, remove_lowly_expressed=False)
    gate = _gate(A, spec, 0.1, 3).to_numpy()
    assert np.array_equal(spec.to_numpy() == 0, (off.to_numpy() == 0) | ~gate)


def test_memory_and_cytome_gate_identically(data, tmp_path):
    cytome = pytest.importorskip("cytome")
    A, lr = data
    path = str(tmp_path / "gate.cytome")
    _quiet(cytome.from_anndata, A, output=path).close()
    A_mem = la.pp.readCytome(path)
    for pct, min_cells in ((0.0, 3), (0.1, 3), (0.1, 0), (0.3, 5)):
        mem = _spec(A_mem, lr, expressed_pct=pct, min_cells=min_cells, remove_lowly_expressed=True)
        cy = _spec(None, lr, expressed_pct=pct, min_cells=min_cells, remove_lowly_expressed=True,
                   cytome_source=path)
        cy = cy.reindex(index=mem.index, columns=mem.columns)
        assert np.array_equal(mem.to_numpy() == 0, cy.to_numpy() == 0)
        np.testing.assert_allclose(cy.to_numpy(), mem.to_numpy(), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("kw,match", [
    (dict(min_cells_celltype=-1), "min_cells_celltype"),
    (dict(min_cells_celltype=2.5), "min_cells_celltype"),
    (dict(expressed_pct_celltype=1.5), "expressed_pct_celltype"),
    (dict(layer_celltype="counts"), "layer_celltype"),
])
def test_validation(data, kw, match):
    A, lr = data
    lr_adata = _quiet(la.tl.prepareLRInteraction, A, lr, number_nearest_neighbors=10, use_rep_spatial="spatial")
    with pytest.raises(ValueError, match=match):
        la.tl.runLARIS(lr_adata, A, by_celltype=True, groupby="ct", use_rep="spatial", use_rep_spatial="spatial",
                       n_nearest_neighbors=10, number_nearest_neighbors=10, calculate_pvalues=False, **kw)


# --- AGY's audit of the v0.16.2 release candidate (2026-12-11, AGY notes section 53) -----------------------------

V0161_ORDER = ['lr_data', 'data', 'use_rep', 'n_nearest_neighbors', 'random_seed', 'n_repeats', 'mu', 'sigma',
               'remove_lowly_expressed', 'expressed_pct', 'n_cells_expressed_threshold', 'n_top_lr', 'by_celltype',
               'groupby', 'use_rep_spatial', 'number_nearest_neighbors', 'mu_celltype', 'sigma_celltype',
               'expressed_pct_celltype', 'remove_lowly_expressed_celltype', 'mask_threshold', 'calculate_pvalues',
               'layer_celltype', 'n_neighbors_permutation', 'n_permutations', 'chunk_size', 'prefilter_fdr',
               'prefilter_threshold', 'score_threshold', 'spatial_weight', 'use_conditional_pvalue', 'rescale',
               'cosg_backend', 'specificity_reference', 'section_key', 'background', 'min_null_support', 'sort_by',
               'lr_adata', 'adata']


def test_no_positional_argument_moved():
    """min_cells_celltype (v0.16.2) and the arguments of v0.17.0 are added after sort_by, so every v0.16.1
    parameter keeps its position (item 3a)."""
    import inspect
    names = list(inspect.signature(la.tl.runLARIS).parameters)
    i = V0161_ORDER.index("sort_by") + 1
    assert names[:i] == V0161_ORDER[:i]
    assert names[i] == "min_cells_celltype"
    added = names[i + 1:len(names) - len(V0161_ORDER[i:])]
    assert added[:2] == ["abundance_weight", "min_contact_cells"]      # v0.17.0, in this order
    assert names[len(names) - len(V0161_ORDER[i:]):] == V0161_ORDER[i:]


def test_api_signatures_are_valid_python():
    """Every signature block in api/*.md parses as a definition (item 3b: the dead runLARIS parameters were
    printed without a default; api/pl.md printed plotCCCNetwork's and plotCCCSpatial's optional `data` bare)."""
    import ast
    import re
    from pathlib import Path
    api = Path(__file__).resolve().parents[1] / "api"
    if not api.is_dir():
        pytest.skip("api/ not shipped with this copy of the tests")
    n = 0
    for page in sorted(api.glob("*.md")):
        for block in re.findall(r"```python\n(.*?)```", page.read_text(), re.S):
            m = re.match(r"\s*la\.\w+\.(\w+)\(", block)
            if m:   # parsed as a definition: a keyword-only '*' is fine, a missing default after a default is not
                ast.parse("def " + m.group(1) + block[m.end() - 1:].rstrip().rstrip("`").rstrip() + ": pass")
                n += 1
    assert n > 0


@pytest.mark.parametrize("reference", ["lr", "all"])
def test_duplicated_gene_names_are_refused(data, reference):
    """A duplicated name has no single specificity: COSG keeps one duplicate, the gate would count another (item 1)."""
    A, lr = data
    B = A.copy()
    names = list(B.var_names)
    names[5] = names[4]                                   # one ligand gene duplicated
    B.var_names = names
    with pytest.raises(ValueError, match="Gene names must be unique"):
        _spec(B, lr, expressed_pct=0.1, min_cells=3, remove_lowly_expressed=True, specificity_reference=reference)


def test_duplicate_guard_and_cytome_names():
    """The cytome writer makes gene names unique (G1, G1-1), so the streamed path never sees duplicates; the
    guard there is defensive. The guard itself refuses any duplicated list."""
    with pytest.raises(ValueError, match="Gene names must be unique"):
        U._require_unique_gene_names(["A", "B", "A"], "test")
    U._require_unique_gene_names(["A", "B", "C"], "test")


def test_tiny_fraction_still_needs_one_cell():
    """With min_cells=0, 0 < n * pct <= 1e-9 must give a threshold of 1 cell, not 0 (item 2)."""
    X = sp.csr_matrix(np.array([[0.0, 1.0]] + [[0.0, 0.0]] * 99))     # gene 0 nowhere, gene 1 in one cell
    g = U._detection_gate(X, np.array(["a"] * 100), ["g0", "g1"], ["a"], 1e-12, 0)
    assert g.loc["g0", "a"] == False and g.loc["g1", "a"] == True      # noqa: E712
    g = U._detection_gate(X, np.array(["a"] * 100), ["g0", "g1"], ["a"], 0.0, 0)
    assert g.loc["g0", "a"] == True and g.loc["g1", "a"] == True       # noqa: E712  (pct 0, min 0: no gate)


def test_empty_group_detects_nothing():
    X = sp.csr_matrix(np.ones((4, 2)))
    g = U._detection_gate(X, np.array(["a"] * 4), ["g0", "g1"], ["a", "empty"], 0.0, 0)
    assert g["a"].all() and not g["empty"].any()


@pytest.mark.parametrize("pct", [0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 1 / 3])
def test_whole_number_threshold_is_exact(pct):
    """The relative tolerance gives ceil(n * pct) of the exact rational for every n up to 5,000."""
    from fractions import Fraction
    import math
    f = Fraction(pct).limit_denominator(1000)
    for n in range(1, 5001):
        exact = -((-f.numerator * n) // f.denominator)               # ceil of the exact rational
        assert max(math.ceil(float(n) * pct * (1.0 - 1e-12)), 0) == exact, n
