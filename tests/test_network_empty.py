"""An empty network is drawn as an empty panel that says so (v0.16.2).

Until v0.16.1, when no interaction passed the filters, plotCCCNetwork and
plotCCCNetworkCumulative returned a figure with a bare pair of axes (ticks
and a frame from 0 to 1). It now has its axes off, the usual title, and a
line saying that nothing passed the filters; `save=` still writes it.
"""

import contextlib
import io
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import anndata as ad
import scipy.sparse as sp

import laris as la


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fn(*args, **kwargs)


@pytest.fixture
def adata():
    rng = np.random.default_rng(0)
    n = 60
    A = ad.AnnData(X=sp.random(n, 4, density=.5, random_state=1).tocsr(),
                   var=pd.DataFrame(index=[f"G{i}" for i in range(4)]))
    A.obs["cell_type"] = pd.Categorical(rng.choice(["A", "B", "C"], n))
    return A


@pytest.fixture
def res():
    """A sends to B (a call); nothing reaches A; nothing at all passes FDR < 0.001."""
    return pd.DataFrame([
        dict(sender="A", receiver="B", interaction_name="L1::R1", ligand="L1", receptor="R1",
             interaction_score=0.8, p_value=1e-3, p_value_fdr=0.01),
        dict(sender="B", receiver="C", interaction_name="L2::R2", ligand="L2", receptor="R2",
             interaction_score=0.5, p_value=1e-3, p_value_fdr=0.02),
    ])


def _texts(ax):
    return [t.get_text() for t in ax.texts]


def test_network_with_no_edges_is_an_empty_panel(res, adata, tmp_path):
    out = tmp_path / "empty.png"
    fig, ax = _quiet(la.pl.plotCCCNetwork, res, "A", data=adata, groupby="cell_type",
                     interaction_direction="receiving", threshold=0.05, save=str(out), return_fig=True)
    assert not ax.axison                                   # no bare frame or ticks
    assert any("No receiving interactions of A pass the filters" in t for t in _texts(ax))
    assert "Interaction Network for A (Receiving Interactions)" in ax.get_title()
    assert out.exists()                                    # saved like any network figure
    plt.close("all")


def test_cumulative_network_with_no_edges_is_an_empty_panel(res, adata):
    fig, ax = _quiet(la.pl.plotCCCNetworkCumulative, res, data=adata, groupby="cell_type",
                     threshold=0.001, return_fig=True)
    assert not ax.axison
    assert any("No interactions pass the filters" in t for t in _texts(ax))
    plt.close("all")


def test_a_network_with_edges_is_unchanged(res, adata):
    fig, ax = _quiet(la.pl.plotCCCNetwork, res, "A", data=adata, groupby="cell_type",
                     interaction_direction="sending", threshold=0.05, return_fig=True)
    assert not ax.axison
    assert not any("pass the filters" in t for t in _texts(ax))
    plt.close("all")
