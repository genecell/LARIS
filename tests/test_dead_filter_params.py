"""Dead runLARIS parameters (v0.16.2).

``remove_lowly_expressed``, ``expressed_pct`` and ``mask_threshold`` never acted in a release (in the first package
commit both branches of ``if remove_lowly_expressed:`` already assigned the same value). They stay accepted for
backward compatibility: passing one, with any value (the old defaults included), raises a FutureWarning and changes no
result; not passing them stays silent. ``layer_celltype`` was accepted and silently ignored; a layer name now raises.
"""
import warnings

import pandas as pd
import pytest


def _run(lr_adata, adata, **kw):
    import laris as la
    return la.tl.runLARIS(lr_adata, adata, by_celltype=True, groupby="cell_type", use_rep="spatial",
                          use_rep_spatial="spatial", n_nearest_neighbors=10, number_nearest_neighbors=10,
                          calculate_pvalues=False, **kw)


def test_not_passing_them_is_silent(lr_adata, synthetic_adata):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        _run(lr_adata, synthetic_adata)
        _run(lr_adata, synthetic_adata, layer_celltype=None)


@pytest.mark.parametrize("kw,match", [
    ({"expressed_pct": 0.5}, "have no effect in runLARIS"),
    ({"expressed_pct": 0.1}, "have no effect in runLARIS"),            # the old default too
    ({"remove_lowly_expressed": False}, "have no effect in runLARIS"),
    ({"remove_lowly_expressed": True}, "have no effect in runLARIS"),  # the old default too
    ({"expressed_pct": 0.0, "remove_lowly_expressed": False}, "have no effect in runLARIS"),
    ({"mask_threshold": 1e-6}, "mask_threshold has no effect"),
    ({"mask_threshold": 0.5}, "mask_threshold has no effect"),
])
def test_dead_params_warn_and_change_nothing(lr_adata, synthetic_adata, kw, match):
    lr0, ct0 = _run(lr_adata, synthetic_adata)
    with pytest.warns(FutureWarning, match=match):
        lr1, ct1 = _run(lr_adata, synthetic_adata, **kw)
    pd.testing.assert_frame_equal(lr0, lr1)
    pd.testing.assert_frame_equal(ct0, ct1)


def test_layer_celltype_raises(lr_adata, synthetic_adata):
    with pytest.raises(ValueError, match="layer_celltype"):
        _run(lr_adata, synthetic_adata, layer_celltype="counts")
