"""
LARIS Tools Utilities Module (laris.tl._utils)

Internal utility functions for LARIS analysis tools.

This module contains helper functions used internally by the main tools module:
- Matrix similarity calculations
- Data selection and ranking utilities
- Adjacency matrix construction
- Random background generation
- Cell type specificity calculations

These functions are prefixed with underscore to indicate they are primarily
intended for internal use, though advanced users may access them if needed.
"""

import pandas as pd
import scanpy as sc
import numpy as np
import anndata as ad
import scipy.sparse as sp
from scipy.sparse import csr_matrix, issparse
from scipy.spatial import cKDTree
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
import cosg
import math
import warnings
from typing import Optional, Sequence, Union, List, Tuple
from tqdm.auto import tqdm
from statsmodels.stats.multitest import multipletests
from sklearn.neighbors import KDTree


def _rowwise_cosine_similarity(
    A: sp.csr_matrix,
    B: sp.csr_matrix
) -> np.ndarray:
    """
    Compute the cosine similarity between corresponding rows of matrices A and B.
    
    This function efficiently calculates row-wise cosine similarity for both
    dense and sparse matrices. It handles zero-norm rows gracefully by returning
    zero similarity for those cases.

    Parameters
    ----------
    A : np.ndarray or scipy.sparse.csr_matrix
        A 2D array or CSR sparse matrix with shape (n, m).
    B : np.ndarray or scipy.sparse.csr_matrix
        A 2D array or CSR sparse matrix with shape (n, m).

    Returns
    -------
    np.ndarray
        A 1D array of shape (n,) containing the cosine similarity between
        corresponding rows of A and B.
        
    Raises
    ------
    ValueError
        If matrices A and B have different shapes.

    Examples
    --------
    >>> import numpy as np
    >>> import laris as la
    >>> 
    >>> # Dense matrices
    >>> A = np.array([[1, 2, 3], [4, 5, 6]])
    >>> B = np.array([[7, 8, 9], [1, 2, 3]])
    >>> similarities = la.tl._utils._rowwise_cosine_similarity(A, B)
    >>> print(similarities)
    
    >>> # Sparse matrices
    >>> from scipy.sparse import csr_matrix
    >>> A_sparse = csr_matrix(A)
    >>> B_sparse = csr_matrix(B)
    >>> similarities_sparse = la.tl._utils._rowwise_cosine_similarity(A_sparse, B_sparse)
    

    """
    if A.shape != B.shape:
        raise ValueError(f"Matrices A and B must have the same shape. Got A.shape = {A.shape}, B.shape = {B.shape}.")

    if issparse(A) and issparse(B):
        dot_products = A.multiply(B).sum(axis=1).A1  # A1 converts matrix to a flat array
        norm_A = np.sqrt(A.multiply(A).sum(axis=1)).A1
        norm_B = np.sqrt(B.multiply(B).sum(axis=1)).A1
    else:
        dot_products = np.einsum('ij,ij->i', A, B)  # Faster than (A * B).sum(axis=1)
        norm_A = np.linalg.norm(A, axis=1)
        norm_B = np.linalg.norm(B, axis=1)
    
    denominator = norm_A * norm_B
    cosine_similarities = np.divide(
        dot_products, 
        denominator, 
        out=np.zeros_like(dot_products), 
        where=denominator != 0
    )
    
    return cosine_similarities


def _apply_knn_kernel(
    cellxcell: sp.csr_matrix,
    sigma: Union[float, str] = 'adaptive'
) -> sp.csr_matrix:
    """
    Convert k-NN graph distances to edge weights with an exponential kernel.

    The weight of an edge with distance d is ``exp(-d / bandwidth)``.

    Parameters
    ----------
    cellxcell : scipy.sparse.csr_matrix
        k-NN graph in 'distance' mode (as returned by kneighbors_graph).
        Modified in place: ``.data`` is replaced by kernel weights.
    sigma : float or 'adaptive', default='adaptive'
        Kernel bandwidth. 'adaptive' uses half the mean k-NN edge distance
        of this graph (``mean(d) / 2``), which makes the kernel independent
        of the coordinate units (chip pixels, image pixels, or micrometres)
        and of the platform's physical spot spacing. A numeric value is an
        absolute distance in the same units as the coordinates; note that
        the adaptive bandwidth also depends on the chosen number of
        neighbors, since larger k includes longer edges in the mean.

    Returns
    -------
    scipy.sparse.csr_matrix
        The same matrix with kernel weights in ``.data``.
    """
    if isinstance(sigma, str):
        if sigma != 'adaptive':
            raise ValueError(
                f"sigma must be a number or 'adaptive', got {sigma!r}"
            )
        bandwidth = np.mean(cellxcell.data) / 2 if cellxcell.data.size else 0.0
        if not np.isfinite(bandwidth) or bandwidth <= 0:
            # Degenerate geometry (all coordinates identical, or a single
            # cell): every k-NN distance is 0, so the kernel is uniform.
            # Dividing by a zero bandwidth would make every weight NaN.
            warnings.warn(
                "adaptive kernel: all k-NN distances are zero (identical "
                "spatial coordinates?); using uniform edge weights.",
                UserWarning, stacklevel=2)
            cellxcell.data = np.ones_like(cellxcell.data)
            return cellxcell
    else:
        bandwidth = float(sigma)
        if bandwidth <= 0:
            raise ValueError(f"sigma must be positive, got {sigma!r}")
    cellxcell.data = np.exp(-cellxcell.data / bandwidth)
    return cellxcell


def _select_top_n(
    scores: np.ndarray, 
    n_top: int
) -> np.ndarray:
    """
    Select indices of top n highest-scoring elements.
    
    This is an internal helper function that efficiently selects the top n
    elements from an array using partial sorting (argpartition), which is
    faster than full sorting for large arrays.

    Parameters
    ----------
    scores : np.ndarray
        1D array of scores.
    n_top : int
        Number of top elements to select.

    Returns
    -------
    np.ndarray
        Array of indices corresponding to the top n scores, sorted in
        descending order by score.

    Examples
    --------
    >>> import numpy as np
    >>> import laris as la
    >>> 
    >>> scores = np.array([0.1, 0.9, 0.3, 0.7, 0.5])
    >>> top_indices = la.tl._utils._select_top_n(scores, 3)
    >>> print(top_indices)  # [1, 3, 4] (indices of 0.9, 0.7, 0.5)
    

    """
    # Clamp n_top to the array length: argpartition raises for kth out of
    # bounds when fewer elements than n_top are available (e.g. a small LR
    # database with the default n_top_lr=4000).
    n_top = min(n_top, scores.shape[0])
    reference_indices = np.arange(scores.shape[0], dtype=int)
    partition = np.argpartition(scores, -n_top)[-n_top:]
    partial_indices = np.argsort(scores[partition])[::-1]
    global_indices = reference_indices[partition][partial_indices]
    return global_indices


def _pairwise_row_multiply(
    sparse_matrix: sp.csr_matrix,
    cell_types: List[str],
    delimiter: str = "::"
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """
    Calculate element-wise multiplication between all pairs of rows in a sparse matrix.
    
    This helper function computes pairwise products between all rows of a matrix,
    including self-interactions. This is useful for modeling sender-receiver
    cell type interactions in spatial transcriptomics.

    Parameters
    ----------
    sparse_matrix : scipy.sparse.csr_matrix
        Input sparse matrix of shape (N, M) where N is the number of cell types.
    cell_types : List[str]
        Array of cell type names, length N.
    delimiter : str, default="::"
        Delimiter to use when joining cell type pair names.

    Returns
    -------
    result : scipy.sparse.csr_matrix
        Sparse matrix of shape (N*N, M) containing all pairwise multiplications.
    row_names : np.ndarray
        Array of strings representing the cell type pairs for each row,
        in the format "cell_type_i::cell_type_j".

    Raises
    ------
    ValueError
        If length of cell_types doesn't match number of rows in sparse_matrix.
    TypeError
        If sparse_matrix is not a sparse matrix.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.sparse import csr_matrix
    >>> import laris as la
    >>> 
    >>> # Create a simple sparse matrix (3 cell types × 5 cells)
    >>> data = csr_matrix([[1, 0, 2, 0, 1],
    ...                    [0, 3, 0, 1, 0],
    ...                    [2, 0, 1, 0, 3]])
    >>> cell_types = ['TypeA', 'TypeB', 'TypeC']
    >>> 
    >>> # Compute pairwise products
    >>> result, names = la.tl._utils._pairwise_row_multiply(data, cell_types)
    >>> print(result.shape)  # (9, 5) for 3×3 pairs
    >>> print(names[:3])     # ['TypeA::TypeA', 'TypeA::TypeB', 'TypeA::TypeC']
    
    Notes
    -----
    This function is used internally to model sender-receiver cell type
    interactions. The pairwise products capture the joint signal patterns
    between different cell types in spatial neighborhoods.
    
    For N cell types, this generates N² combinations including self-interactions
    (TypeA::TypeA, TypeA::TypeB, etc.).
    """
    N, M = sparse_matrix.shape

    # Validate input
    if len(cell_types) != N:
        raise ValueError(f"Length of cell_types ({len(cell_types)}) must match number of rows in matrix ({N})")

    # Ensure the input is in CSR format for efficient row slicing
    if not sp.isspmatrix_csr(sparse_matrix):
        sparse_matrix = sparse_matrix.tocsr()

    # Preallocate lists to store all the row products and row names
    row_products = []
    row_names = []

    # Iterate through all pairs of rows (including self-pairs)
    for i in range(N):
        row_i = sparse_matrix[i]
        cell_type_i = cell_types[i]

        for j in range(N):  # Include all pairs, even when i == j
            row_j = sparse_matrix[j]
            cell_type_j = cell_types[j]

            # Element-wise multiplication
            product = row_i.multiply(row_j)
            row_products.append(product)

            # Create row name for this combination
            row_name = f"{cell_type_i}{delimiter}{cell_type_j}"
            row_names.append(row_name)

    # Vertically stack all multiplied pairs
    result = sp.vstack(row_products, format='csr')
    # Canonical (sorted) indices make the rows for A::B and B::A identical
    # in storage, not only in value, so every sum over a row (norms,
    # cosine similarities) runs in the same order and the two cell-type
    # pairs get bitwise-identical co-localization values. Unsorted, they
    # differed in the last bit, which also blocked sharing their null
    # tables in the exact P-value step.
    result.sort_indices()

    # Convert row names to numpy array
    row_names = np.array(row_names)

    return result, row_names


def _compute_avg_expression(
    adata: ad.AnnData,
    groupby: str = 'Leiden',
    genes: Optional[List[str]] = None,
    groups: Optional[List[str]] = None,
    warn: bool = True
) -> pd.DataFrame:
    """
    Compute the average expression levels of genes across cell groups.

    This function calculates the mean expression values of genes for each group 
    of cells defined by `groupby`. It allows selection of specific genes and/or 
    groups for computation.

    Parameters
    ----------
    adata : AnnData
        The AnnData object containing gene expression data.
    groupby : str, default='Leiden'
        The column name in `adata.obs` that defines the cell groups. 
        Typically, this is a clustering column (e.g., 'Leiden', 'louvain', or 'cell_type').
    genes : List[str], optional
        A list of gene names to compute the average expression for. 
        If None, all genes in `adata.var_names` are included.
    groups : List[str], optional
        A list of group labels to compute the average expression for. 
        If None, all groups present in `adata.obs[groupby]` are included.

    Returns
    -------
    pd.DataFrame
        A DataFrame where:
        - Rows correspond to groups (e.g., clusters or cell types).
        - Columns correspond to genes.
        - Values represent the mean expression of each gene in the respective group.

    Raises
    ------
    ValueError
        If `groupby` is not found in `adata.obs`.
        If any gene in `genes` is not found in `adata.var_names`.
        If any group in `groups` is not found in `adata.obs[groupby]`.

    Examples
    --------
    Compute the average expression of all genes across all groups:
    
    >>> avg_expr = la.tl._compute_avg_expression(adata, groupby='Leiden')

    Compute the average expression of specific genes across all groups:
    
    >>> avg_expr = la.tl._compute_avg_expression(adata, groupby='Leiden', genes=['Gad1', 'Gad2'])

    Compute the average expression of all genes in selected groups:
    
    >>> avg_expr = la.tl._compute_avg_expression(adata, groupby='Leiden', groups=['1', '2'])

    Compute the average expression of selected genes in selected groups:
    
    >>> avg_expr = la.tl._compute_avg_expression(adata, groupby='Leiden', genes=['Gad1', 'Gad2'], groups=['1', '2'])
    """
    # Error checks
    if groupby not in adata.obs.columns:
        raise ValueError(f"'{groupby}' column not found in adata.obs. Please provide a valid column name.")
        
    if genes and not all(gene in adata.var_names for gene in genes):
        missing_genes = [gene for gene in genes if gene not in adata.var_names]
        raise ValueError(f"The following genes are not found in adata.var_names: {', '.join(missing_genes)}")
    
    if groups and not all(group in adata.obs[groupby].cat.categories for group in groups):
        missing_groups = [group for group in groups if group not in adata.obs[groupby].cat.categories]
        raise ValueError(f"The following groups are not found in adata.obs['{groupby}']: {', '.join(missing_groups)}")

    # Warning checks (suppressed for internal calls that intentionally
    # compute over an already-subset AnnData, via warn=False)
    if warn and not genes and not groups:
        warnings.warn("No genes or groups specified; computing average expression for all genes and groups. "
                      "This may be memory-intensive for large datasets.")
    
    # Filter data based on provided genes and groups
    adata_copy = adata.copy()
    # The grouping below indexes .cat.categories, so a plain string column
    # (what a cytome round-trip returns - SQLite has no categorical type)
    # would raise AttributeError. Cast a copy rather than the caller's object.
    if not isinstance(adata_copy.obs[groupby].dtype, pd.CategoricalDtype):
        adata_copy.obs[groupby] = pd.Categorical(adata_copy.obs[groupby])
    if genes:
        adata_copy = adata_copy[:, adata_copy.var_names.isin(genes)]
    if groups:
        adata_copy = adata_copy[adata_copy.obs[groupby].isin(groups), :]

    # Initialize result DataFrame with group names as index and genes as columns
    res = pd.DataFrame(columns=adata_copy.var_names, index=adata_copy.obs[groupby].cat.categories)

    # Compute mean expression per group
    for group in adata_copy.obs[groupby].cat.categories:
        res.loc[group] = adata_copy[adata_copy.obs[groupby].isin([group]), :].X.mean(0)

    return res


def _resolve_sections(obj, section_key, n_obs):
    """Section labels as a numpy array, or None when not sectioning."""
    if section_key is None:
        return None
    obs = getattr(obj, 'obs', None)
    if obs is None or section_key not in obs:
        available = list(obs.columns) if obs is not None else []
        raise ValueError(
            f"section_key='{section_key}' not found in .obs. "
            f"Available columns: {available}"
        )
    labels = np.asarray(obs[section_key].astype(str))
    if len(labels) != n_obs:
        raise ValueError(
            f"section_key='{section_key}' has {len(labels)} labels for "
            f"{n_obs} cells."
        )
    return labels


def _canonical_coord_order(
    coords: np.ndarray,
    tie_breaker: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return deterministic lexicographic ordering by spatial coordinates.

    Orders rows primarily by ``(x, y[, z, ...])`` in ``float64`` after
    normalising signed zeros (``-0.0 -> +0.0``), so distance ties on exact
    square or hexagonal lattices (e.g. Visium) break strictly by geometry
    rather than input row order or cell barcodes. When two cells share
    bitwise-identical coordinates, optional ``tie_breaker`` (typically
    ``obs_names``) breaks ties deterministically; otherwise ``np.lexsort``
    preserves relative input order.
    """
    pts = np.asarray(coords, dtype=np.float64)
    n = pts.shape[0]
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    if pts.ndim == 1:
        pts = pts[:, None]
    pts = np.where(pts == 0.0, 0.0, pts)
    keys = [pts[:, j] for j in range(pts.shape[1] - 1, -1, -1)]
    if tie_breaker is not None:
        tb = np.asarray(tie_breaker)
        if tb.shape[0] != n:
            raise ValueError(
                f"tie_breaker length ({tb.shape[0]}) != n_obs ({n})."
            )
        keys = [tb] + keys
    return np.lexsort(tuple(keys)).astype(np.int64, copy=False)


def _knn_canonical(
    pts: np.ndarray,
    n_neighbors: int,
    mode: str = 'distance',
    include_self: bool = False,
    tie_breaker: Optional[np.ndarray] = None,
    tie_rtol: float = 1e-7,
    return_tied_count: bool = False,
) -> Union[sp.csr_matrix, Tuple[sp.csr_matrix, int]]:
    """Build a distance-pure whole-shell k-NN graph invariant under all rigid motions.

    When a spot's ``k``-th neighbour falls inside a tied distance shell
    (candidates within relative tolerance ``tie_rtol``, default ``1e-7``, of
    the ``k``-th distance — e.g. a 12-spot ring on a Visium hexagonal lattice,
    an 8-spot ring on a square Visium HD lattice, mirror pairs, or stacked
    duplicate coordinates), the tied shell is treated as one indivisible
    geometric unit: kept whole if at least half of it is needed to reach
    ``n_neighbors`` (or if dropping it would leave zero non-self neighbours),
    and dropped whole otherwise. Because the neighbour set depends strictly on
    pairwise Euclidean distances, the graph is invariant to row permutations,
    cell renaming, translations, positive scalings, reflections, axis swaps,
    and arbitrary rotations (``E(d)``).

    Explicit ``0.0`` self-distances are preserved in ``CSR`` format when
    ``mode='distance'`` and ``include_self=True``.
    """
    pts_arr = np.asarray(pts, dtype=np.float64)
    if pts_arr.ndim == 1:
        pts_arr = pts_arr[:, None]
    n = int(pts_arr.shape[0])
    k_int = int(n_neighbors)
    if mode not in ('distance', 'connectivity'):
        raise ValueError(f"mode must be 'distance' or 'connectivity'; got {mode!r}.")
    if n > 0 and not bool(np.all(np.isfinite(pts_arr))):
        raise ValueError("Input coordinates contain NaN or infinity.")
    max_k = n if include_self else n - 1
    if k_int < 1 or k_int > max_k:
        raise ValueError(
            f"Expected 1 <= n_neighbors <= {max_k} (n={n}, include_self={include_self}); "
            f"got {k_int}."
        )
    if tie_breaker is not None:
        tb = np.asarray(tie_breaker)
        if tb.shape[0] != n:
            raise ValueError(f"tie_breaker length ({tb.shape[0]}) != n_obs ({n}).")

    # Warn when exact bitwise-identical coordinate stacks exceed k-NN capacity
    dup_limit = k_int if include_self else k_int + 1
    if n > dup_limit and k_int > 0:
        order_dup = _canonical_coord_order(pts_arr)
        pts_chk = np.where(pts_arr[order_dup] == 0.0, 0.0, pts_arr[order_dup])
        neq = np.any(pts_chk[1:] != pts_chk[:-1], axis=1)
        if not bool(np.all(neq)):
            changes = np.flatnonzero(neq) + 1
            starts = np.empty(changes.size + 1, dtype=np.int64)
            ends = np.empty(changes.size + 1, dtype=np.int64)
            starts[0] = 0
            starts[1:] = changes
            ends[:-1] = changes
            ends[-1] = n
            runs = ends - starts
            over = runs > dup_limit
            if np.any(over):
                n_sites = int(np.sum(over))
                n_excess = int(np.sum(runs[over] - dup_limit))
                max_dup = int(np.max(runs[over]))
                min_k = max_dup if include_self else max_dup - 1
                warnings.warn(
                    f"k-NN graph (n_neighbors={k_int}, include_self={include_self}): "
                    f"{n_sites} coordinate position(s) hold more than {dup_limit} "
                    f"bitwise-identical cells (max {max_dup}; {n_excess} cell(s) above "
                    f"capacity). Under distance-pure whole-shell k-NN, all stacked cells "
                    f"are retained symmetrically (degree {max_dup if include_self else max_dup - 1} "
                    f"> {k_int}) so no cell is dropped or chosen by barcode. Increase "
                    f"number_nearest_neighbors to at least {min_k} or resolve stacked "
                    f"coordinates.",
                    UserWarning,
                    stacklevel=3,
                )

    # Order-free midpoint centring keeps large coordinate offsets well-conditioned
    mid = 0.5 * (np.min(pts_arr, axis=0) + np.max(pts_arr, axis=0))
    pts_c = pts_arr - mid[None, :]
    idx_dtype = np.int32 if n < (1 << 31) else np.int64
    rtol = float(tie_rtol)

    k_tot = k_int if include_self else k_int + 1
    k_ext = min(k_tot + 16, n)
    tree = cKDTree(pts_c)
    if n >= 2000 and k_tot + 1 < n:
        p_idx = np.linspace(0, n - 1, 256, dtype=np.int64)
        dp, _ = tree.query(pts_c[p_idx], k=k_tot + 1)
        p_tied = float(np.mean((dp[:, k_tot - 1] <= 0.0) | (dp[:, k_tot] <= dp[:, k_tot - 1] * (1.0 + rtol))))
        k_q = k_ext if p_tied > 0.2 else min(k_tot + 1, n)
    else:
        k_q = min(k_tot + 1, n)
    dists, nbrs = tree.query(pts_c, k=k_q)
    if k_q == 1:
        dists = dists[:, None]
        nbrs = nbrs[:, None]

    if k_q > k_tot:
        d_cut = dists[:, k_tot - 1]
        d_next = dists[:, k_tot]
        is_tied = (d_cut <= 0.0) | (d_next <= d_cut * (1.0 + rtol))
    else:
        d_cut = dists[:, k_tot - 1]
        is_tied = np.zeros(n, dtype=bool)
    n_tied = int(np.sum(is_tied))

    if n_tied == 0:
        if include_self:
            cols = nbrs[:, :k_int]
            vals = dists[:, :k_int]
        else:
            self_ids = np.arange(n, dtype=nbrs.dtype)
            if bool(np.all(nbrs[:, 0] == self_ids)):
                cols = nbrs[:, 1:k_tot]
                vals = dists[:, 1:k_tot]
            else:
                cols = np.empty((n, k_int), dtype=nbrs.dtype)
                vals = np.empty((n, k_int), dtype=np.float64)
                ok_s = nbrs[:, 0] == self_ids
                cols[ok_s] = nbrs[ok_s, 1:k_tot]
                vals[ok_s] = dists[ok_s, 1:k_tot]
                for i in np.flatnonzero(~ok_s):
                    row_n = nbrs[i, :k_tot]
                    row_d = dists[i, :k_tot]
                    keep = row_n != i
                    if int(np.sum(keep)) == k_int:
                        cols[i] = row_n[keep]
                        vals[i] = row_d[keep]
                    else:
                        cols[i] = row_n[1:k_tot]
                        vals[i] = row_d[1:k_tot]
        indptr = np.arange(0, n * k_int + 1, k_int, dtype=np.int64)
        indices = np.ascontiguousarray(cols, dtype=idx_dtype).ravel()
        data = (
            np.ascontiguousarray(vals, dtype=np.float64).ravel()
            if mode == 'distance'
            else np.ones(n * k_int, dtype=np.float64)
        )
        g = sp.csr_matrix((data, indices, indptr), shape=(n, n), copy=False)
        g.sort_indices()
        return (g, 0) if return_tied_count else g

    # Mixed path: fast arrays for untied rows, vectorised whole-shell selection for tied rows
    tied_idx = np.flatnonzero(is_tied)
    min_keep = 2 if include_self else 1
    chunk_sz = 100_000

    row_deg = np.full(n, k_int, dtype=np.int64)
    tied_chunks: list = []
    overflow_rows: list = []

    for c0 in range(0, tied_idx.size, chunk_sz):
        chunk = tied_idx[c0:min(c0 + chunk_sz, tied_idx.size)]
        dc_c = d_cut[chunk]
        if k_q == k_ext:
            d_ext = dists[chunk]
            j_ext = nbrs[chunk]
        else:
            d_ext, j_ext = tree.query(pts_c[chunk], k=k_ext)
            if k_ext == 1:
                d_ext = d_ext[:, None]
                j_ext = j_ext[:, None]
        if k_ext == n:
            resolved = np.ones(chunk.size, dtype=bool)
        else:
            r_lim = np.where(dc_c > 0.0, dc_c * (1.0 + rtol), 1e-15)
            resolved = d_ext[:, -1] > r_lim

        if np.any(resolved):
            res_rows = chunk[resolved]
            dc_r = dc_c[resolved][:, None]
            d_r = d_ext[resolved]
            j_r = j_ext[resolved]
            is_self_r = j_r == res_rows[:, None]
            d_use = np.where(is_self_r, 0.0, d_r)
            in_ball = np.where(dc_r > 0.0, d_use <= dc_r * (1.0 + rtol), d_use <= 1e-15)
            if not include_self:
                in_ball &= ~is_self_r
            inner = np.where(dc_r > 0.0, in_ball & (d_use < dc_r * (1.0 - rtol)), False)
            if include_self:
                inner |= (in_ball & is_self_r)
            shell = in_ball & (~inner)
            n_in = inner.sum(axis=1)
            n_sh = shell.sum(axis=1)
            keep_shell = (2 * (k_int - n_in) >= n_sh) | (n_in < min_keep)
            sel_mask = np.where(keep_shell[:, None], in_ball, inner)
            deg_r = sel_mask.sum(axis=1).astype(np.int64)
            row_deg[res_rows] = deg_r
            flat_c = j_r[sel_mask].astype(idx_dtype, copy=False)
            flat_d = d_use[sel_mask] if mode == 'distance' else None
            tied_chunks.append((res_rows, deg_r, flat_c, flat_d))

        if not bool(np.all(resolved)):
            overflow_rows.append(chunk[~resolved])

    # Fallback to query_ball_point only for rare rows whose tied shell exceeds k_ext
    if overflow_rows:
        ov_idx = np.concatenate(overflow_rows)
        dc_ov = d_cut[ov_idx]
        r_q = np.where(dc_ov > 0.0, dc_ov * (1.0 + rtol), 1e-15)
        cands_list = tree.query_ball_point(pts_c[ov_idx], r=r_q)
        ov_deg = np.empty(ov_idx.size, dtype=np.int64)
        ov_cols_parts = []
        ov_vals_parts = []
        for pos_t, i in enumerate(ov_idx.tolist()):
            cands = np.asarray(cands_list[pos_t], dtype=idx_dtype)
            dc = float(dc_ov[pos_t])
            d_cand = np.linalg.norm(pts_c[cands] - pts_c[i], axis=1)
            is_self = cands == i
            if np.any(is_self):
                d_cand[is_self] = 0.0
            if not include_self:
                non_s = ~is_self
                cands = cands[non_s]
                d_cand = d_cand[non_s]
                is_self = np.zeros(cands.size, dtype=bool)
            if dc <= 0.0:
                inner = is_self if include_self else np.zeros(cands.size, dtype=bool)
            else:
                inner = d_cand < dc * (1.0 - rtol)
                if include_self:
                    inner = inner | is_self
            shell = ~inner
            n_in = int(np.sum(inner))
            n_sh = int(np.sum(shell))
            need = k_int - n_in
            keep_shell = (2 * need >= n_sh) or (n_in < min_keep)
            sel_c = cands if keep_shell else cands[inner]
            ov_deg[pos_t] = sel_c.size
            ov_cols_parts.append(sel_c)
            if mode == 'distance':
                ov_vals_parts.append(d_cand if keep_shell else d_cand[inner])
        row_deg[ov_idx] = ov_deg
        tied_chunks.append((
            ov_idx,
            ov_deg,
            np.concatenate(ov_cols_parts) if ov_cols_parts else np.empty(0, dtype=idx_dtype),
            (np.concatenate(ov_vals_parts) if ov_vals_parts else np.empty(0, dtype=np.float64)) if mode == 'distance' else None,
        ))

    # Assemble CSR in a single allocation with fully vectorised scatter
    indptr = np.empty(n + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(row_deg, out=indptr[1:])
    total_nnz = int(indptr[-1])
    indices = np.empty(total_nnz, dtype=idx_dtype)
    data = np.empty(total_nnz, dtype=np.float64) if mode == 'distance' else np.ones(total_nnz, dtype=np.float64)

    untied_mask = ~is_tied
    if np.any(untied_mask):
        u_idx = np.flatnonzero(untied_mask)
        if include_self:
            u_cols = nbrs[u_idx, :k_int]
            u_vals = dists[u_idx, :k_int]
        else:
            u_cols = np.empty((u_idx.size, k_int), dtype=nbrs.dtype)
            u_vals = np.empty((u_idx.size, k_int), dtype=np.float64)
            ok_u = nbrs[u_idx, 0] == u_idx
            u_cols[ok_u] = nbrs[u_idx[ok_u], 1:k_tot]
            u_vals[ok_u] = dists[u_idx[ok_u], 1:k_tot]
            for loc_u in np.flatnonzero(~ok_u):
                gi = int(u_idx[loc_u])
                rn = nbrs[gi, :k_tot]
                rd = dists[gi, :k_tot]
                kp = rn != gi
                if int(np.sum(kp)) == k_int:
                    u_cols[loc_u] = rn[kp]
                    u_vals[loc_u] = rd[kp]
                else:
                    u_cols[loc_u] = rn[1:k_tot]
                    u_vals[loc_u] = rd[1:k_tot]
        # Vectorized scatter for untied rows (every untied row has exact length k_int)
        starts_u = indptr[u_idx]
        pos_u = (starts_u[:, None] + np.arange(k_int, dtype=np.int64)[None, :]).ravel()
        indices[pos_u] = u_cols.astype(idx_dtype, copy=False).ravel()
        if mode == 'distance':
            data[pos_u] = u_vals.ravel()

    for res_rows, deg_r, flat_c, flat_d in tied_chunks:
        L = int(flat_c.size)
        if L == 0:
            continue
        starts_t = indptr[res_rows]
        cum_off = np.zeros(res_rows.size, dtype=np.int64)
        if res_rows.size > 1:
            np.cumsum(deg_r[:-1], out=cum_off[1:])
        pos_t = np.repeat(starts_t - cum_off, deg_r) + np.arange(L, dtype=np.int64)
        indices[pos_t] = flat_c
        if mode == 'distance' and flat_d is not None:
            data[pos_t] = flat_d

    g = sp.csr_matrix((data, indices, indptr), shape=(n, n), copy=False)
    g.sort_indices()
    return (g, n_tied) if return_tied_count else g


def _resolve_species_lr_genes(
    species: Optional[str],
    var_names: Sequence[str],
    extra_genes: Sequence[str] = (),
    caller: str = 'laris',
    stacklevel: int = 3,
) -> Tuple[Optional[str], set, List[str]]:
    """Resolve canonical LR database genes to exclude for ``species``.

    Normalises ``species`` via ``.strip().lower()`` (accepting ``'auto'``,
    ``'human'``, ``'mouse'``, or ``None``). Under ``species='auto'``, matches
    **exact** symbol casing first so human ``EGFR`` and mouse ``Egfr`` remain
    cleanly separated (naive ``.upper()`` makes every real dataset look
    ambiguous). Only when exact overlap is ``< 3`` does it check
    case-insensitive overlap, emitting a loud warning when non-standard symbol
    casing is actually present. Under explicit ``'human'`` or ``'mouse'``, if
    additional case-insensitive (non-exact) matches in ``var_names`` number
    ``>= 3``, warns and includes those case-folded entries in both
    ``excluded_genes`` and ``ordered_db_genes`` (preserving canonical
    ``(ligand, receptor)`` declaration order).

    Returns
    -------
    species_excluded : {'human', 'mouse'} or None
        Resolved species database name, or None if no database was excluded.
    excluded_genes : set of str
        Gene symbols to exclude from the background / TMM reference pool.
    ordered_db_genes : list of str
        Unique database gene symbols in ``(ligand, receptor)`` declaration order.
    """
    if species is None:
        return None, set(), []
    if not isinstance(species, str):
        raise ValueError(
            f"{caller}: species must be 'auto', 'human', 'mouse', or None; "
            f"got {type(species).__name__}."
        )
    sp_norm = species.strip().lower()
    from ..datasets import lrDatabase

    var_list = [str(g) for g in var_names]
    var_set = set(var_list)

    if sp_norm == 'auto':
        db_h = lrDatabase(species='human')
        db_m = lrDatabase(species='mouse')
        lh = db_h['ligand'].astype(str).tolist()
        rh = db_h['receptor'].astype(str).tolist()
        lm = db_m['ligand'].astype(str).tolist()
        rm = db_m['receptor'].astype(str).tolist()
        gh = set(lh) | set(rh)
        gm = set(lm) | set(rm)
        query = var_set | {str(g) for g in extra_genes}
        nh = len(query & gh)
        nm = len(query & gm)
        if max(nh, nm) >= 3:
            if nh >= 2 * nm:
                return 'human', gh, list(dict.fromkeys(lh + rh))
            if nm >= 2 * nh:
                return 'mouse', gm, list(dict.fromkeys(lm + rm))
            warnings.warn(
                f"{caller} (species='auto'): ambiguous gene-symbol overlap with "
                f"shipped LR databases (human={nh}, mouse={nm}); excluding only "
                f"explicitly supplied LR/excluded genes. Pass species='human', "
                f"'mouse', or None explicitly.",
                UserWarning,
                stacklevel=stacklevel,
            )
            return None, set(), []
        gh_up = {g.upper() for g in gh}
        gm_up = {g.upper() for g in gm}
        q_up = {g.upper() for g in query}
        nh_ci = len(q_up & gh_up)
        nm_ci = len(q_up & gm_up)
        gh_or_gm = gh | gm
        gh_or_gm_up = gh_up | gm_up
        n_nonstd = sum(
            1 for g in query if g not in gh_or_gm and g.upper() in gh_or_gm_up
        )
        if max(nh_ci, nm_ci) >= 3 and n_nonstd >= 1:
            warnings.warn(
                f"{caller} (species='auto'): detected non-standard gene-symbol "
                f"casing ({n_nonstd} non-standard symbol(s); exact overlap "
                f"human={nh}, mouse={nm}; case-insensitive human={nh_ci}, "
                f"mouse={nm_ci}); cannot distinguish human vs mouse "
                f"automatically. Excluding only explicitly supplied LR/excluded "
                f"genes. Pass species='human', 'mouse', or None explicitly.",
                UserWarning,
                stacklevel=stacklevel,
            )
        return None, set(), []

    db = lrDatabase(species=sp_norm)
    dl = db['ligand'].astype(str).tolist()
    dr = db['receptor'].astype(str).tolist()
    g_db = set(dl) | set(dr)
    ordered = list(dict.fromkeys(dl + dr))
    g_db_up = {g.upper() for g in g_db}
    ci_only = list(dict.fromkeys(
        g for g in var_list if g not in g_db and g.upper() in g_db_up
    ))
    if len(ci_only) >= 3:
        n_exact = len(var_set & g_db)
        warnings.warn(
            f"{caller} (species={sp_norm!r}): {n_exact} exact symbol match(es) "
            f"in var_names, plus {len(ci_only)} additional case-insensitive "
            f"matches (check whether species={sp_norm!r} matches your "
            f"gene-symbol casing); excluding those {len(ci_only)} case-folded "
            f"genes from the reference pool.",
            UserWarning,
            stacklevel=stacklevel,
        )
        g_db = g_db | set(ci_only)
        up_to_ci: dict = {}
        for cg in ci_only:
            up_to_ci.setdefault(cg.upper(), []).append(cg)
        ordered_with_ci: List[str] = []
        seen_ord: set = set()
        for dbg in ordered:
            if dbg not in seen_ord:
                ordered_with_ci.append(dbg)
                seen_ord.add(dbg)
            for cg in up_to_ci.get(dbg.upper(), ()):
                if cg not in seen_ord:
                    ordered_with_ci.append(cg)
                    seen_ord.add(cg)
        ordered = ordered_with_ci
    return sp_norm, g_db, ordered


def _sectioned_kneighbors_graph(
    coords,
    n_neighbors: int,
    sections=None,
    mode: str = 'distance',
    include_self: bool = False,
    tie_breaker=None,
    tie_rtol: float = 1e-7,
    return_tied_count: bool = False,
) -> Union[sp.csr_matrix, Tuple[sp.csr_matrix, int]]:
    """k-NN graph, optionally built independently within each section.

    When several tissue sections are tiled into one coordinate system, a
    global k-NN joins cells that are neighbours on the slide but came from
    different sections - the edge artifact reported in GitHub issue #8.
    Passing section labels builds the graph per section and assembles the
    blocks, so no edge ever crosses a section boundary. The result is
    block-diagonal under a section-sorted permutation; row and column
    indices stay in the original cell order.

    Distance ties at the ``k``-th neighbour boundary (within relative tolerance
    ``tie_rtol``, default ``1e-7``) are handled as indivisible whole distance
    shells via :func:`_knn_canonical`, making the neighbour graph strictly
    invariant to row permutations, cell renaming, shifts, scalings,
    reflections, axis swaps, and rotations (``E(d)``).

    A section with fewer cells than ``n_neighbors + 1`` uses as many
    neighbours as it has, with a warning: silently returning a denser
    graph for small sections would make them incomparable to large ones.
    """
    coords = np.asarray(coords)
    tb_arr = None if tie_breaker is None else np.asarray(tie_breaker)
    if sections is None:
        return _knn_canonical(
            coords,
            n_neighbors=n_neighbors,
            mode=mode,
            include_self=include_self,
            tie_breaker=tb_arr,
            tie_rtol=tie_rtol,
            return_tied_count=return_tied_count,
        )

    n_obs = coords.shape[0]
    rows, cols, vals = [], [], []
    reduced = []
    total_tied = 0
    for label in pd.unique(sections):
        idx = np.flatnonzero(sections == label)
        # kneighbors_graph counts self among the neighbours only when
        # include_self=True, so the reachable maximum differs by one.
        max_k = len(idx) - (0 if include_self else 1)
        k = min(n_neighbors, max_k)
        if k < 1:
            raise ValueError(
                f"section '{label}' has {len(idx)} cell(s); at least "
                f"{2 - int(include_self)} are needed to build a neighbour graph."
            )
        if k < n_neighbors:
            reduced.append((label, len(idx), k))
        tb_s = None if tb_arr is None else tb_arr[idx]
        res_blk = _knn_canonical(
            coords[idx],
            n_neighbors=k,
            mode=mode,
            include_self=include_self,
            tie_breaker=tb_s,
            tie_rtol=tie_rtol,
            return_tied_count=return_tied_count,
        )
        if return_tied_count:
            block_csr, nt_blk = res_blk
            total_tied += int(nt_blk)
        else:
            block_csr = res_blk
        block = block_csr.tocoo()
        rows.append(idx[block.row])
        cols.append(idx[block.col])
        vals.append(block.data)

    if reduced:
        detail = ', '.join(f"{lab} ({n} cells, k={k})" for lab, n, k in reduced[:5])
        more = ', ...' if len(reduced) > 5 else ''
        warnings.warn(
            f"{len(reduced)} section(s) have fewer than n_neighbors+1 cells "
            f"and used a reduced neighbourhood: {detail}{more}. Their "
            f"diffusion is over a smaller neighbourhood than the rest.",
            UserWarning,
        )

    graph = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_obs, n_obs),
    ).tocsr()
    graph.sort_indices()
    return (graph, total_tied) if return_tied_count else graph


def _build_adjacency_matrix(
    adata: ad.AnnData,
    use_rep: str = 'X_pca',
    n_nearest_neighbors: int = 10,
    sigma: Union[float, str] = 'adaptive',
    sections=None
) -> sp.csr_matrix:
    """
    Build an adjacency matrix from low-dimensional representations.
    
    This function constructs a weighted k-nearest neighbor graph from a specified
    representation (e.g., PCA, spatial coordinates). Edge weights are computed using
    distance-based exponential decay.
    
    Parameters
    ----------
    adata : AnnData
        Annotated data matrix.
    use_rep : str, default='X_pca'
        Key in adata.obsm for the representation to use (e.g., 'X_pca', 'X_umap', 'X_spatial').
    n_nearest_neighbors : int, default=10
        Number of nearest neighbors to consider.
    sigma : float, default=100.0
        Bandwidth parameter for the exponential kernel. Larger values result in
        slower distance decay.
        
    Returns
    -------
    scipy.sparse.csr_matrix
        Sparse adjacency matrix where entries represent weighted connections between cells.
        
    Examples
    --------
    >>> # Build adjacency from PCA representation
    >>> adj_pca = la.tl._build_adjacency_matrix(adata, use_rep='X_pca')
    >>> 
    >>> # Build adjacency from spatial coordinates
    >>> adj_spatial = la.tl._build_adjacency_matrix(adata, use_rep='X_spatial', sigma=50)
    

    """
    X_rep = adata.obsm[use_rep].copy()

    cellxcell = _sectioned_kneighbors_graph(
        X_rep,
        n_neighbors=n_nearest_neighbors,
        sections=sections,
        mode='distance',
        include_self=False,
        tie_breaker=np.asarray(adata.obs_names, dtype=str),
    )

    return _apply_knn_kernel(cellxcell, sigma=sigma)


def _build_random_adjacency_matrix(
    adata: ad.AnnData,
    cellxcell: sp.csr_matrix,
    n_nearest_neighbors: int = 10,
    random_seed: int = 0,
    sections=None
) -> sp.csr_matrix:
    """
    Efficiently create a random adjacency matrix for null model generation.
    
    This function shuffles the edge weights of an existing adjacency matrix while
    maintaining the same sparsity pattern (number of neighbors per cell). This is
    useful for generating null distributions in statistical tests.
    
    Parameters
    ----------
    adata : AnnData
        Annotated data matrix (used only for determining matrix dimensions).
    cellxcell : scipy.sparse.csr_matrix
        Original adjacency matrix whose weights will be shuffled.
    n_nearest_neighbors : int, default=10
        Number of nearest neighbors per cell.
    random_seed : int, default=0
        Random seed for reproducibility.
        
    Returns
    -------
    scipy.sparse.csr_matrix
        Randomized adjacency matrix with shuffled weights.
        
    Examples
    --------
    >>> # Build original adjacency
    >>> adj = la.tl._build_adjacency_matrix(adata)
    >>> 
    >>> # Generate random null model
    >>> adj_random = la.tl._build_random_adjacency_matrix(adata, adj, random_seed=42)
    

    """
    cellxcell_csr = cellxcell.tocsr()
    row_deg = np.diff(cellxcell_csr.indptr)
    total_nnz = int(cellxcell_csr.nnz)
    row_ind = np.repeat(np.arange(adata.n_obs), row_deg)
    np.random.seed(random_seed)
    if sections is None:
        col_ind = np.random.choice(np.arange(adata.n_obs), total_nnz, replace=True)
    else:
        # With sectioning the observed graph never crosses a boundary, so a
        # null that does would fold between-section batch effects into the
        # background and bias the specificity score it is subtracted from.
        col_ind = np.empty(total_nnz, dtype=int)
        indptr_c = cellxcell_csr.indptr
        for label in pd.unique(sections):
            idx = np.flatnonzero(sections == label)
            slots = np.concatenate([
                np.arange(indptr_c[c], indptr_c[c + 1])
                for c in idx
            ])
            if slots.size > 0:
                col_ind[slots] = np.random.choice(idx, slots.size, replace=True)

    # Shuffle the weights
    connectivity = cellxcell_csr.data.copy()
    np.random.shuffle(connectivity)

    cellxcell_shuffle = csr_matrix((connectivity, (row_ind, col_ind)), shape=cellxcell.shape)

    return cellxcell_shuffle


def _generate_random_background(
    adata: ad.AnnData,
    cellxcell: sp.csr_matrix,
    genexcell: Union[np.ndarray, sp.csr_matrix],
    n_nearest_neighbors: int = 10,
    n_repeats: int = 30,
    random_seed: int = 0,
    sections=None
) -> List[np.ndarray]:
    """
    Generate random background distributions for statistical significance testing.
    
    This function creates multiple randomized versions of the spatial neighborhood
    graph and computes gene spatial specificity scores for each randomization. These
    scores form a null distribution for testing.
    
    Parameters
    ----------
    adata : AnnData
        Annotated data matrix.
    cellxcell : scipy.sparse.csr_matrix
        Original cell-cell adjacency matrix.
    genexcell : np.ndarray or scipy.sparse.csr_matrix
        Gene expression matrix (genes × cells).
    n_nearest_neighbors : int, default=10
        Number of nearest neighbors per cell.
    n_repeats : int, default=30
        Number of random permutations to generate.
    random_seed : int, default=0
        Random seed for reproducibility.
        
    Returns
    -------
    List[np.ndarray]
        List of arrays, each containing gene spatial specificity scores
        for one random permutation.
        
    Examples
    --------
    >>> # Generate null distribution
    >>> adj = la.tl._build_adjacency_matrix(adata)
    >>> genexcell = adata.X.T
    >>> random_scores = la.tl._generate_random_background(
    ...     adata, adj, genexcell, n_repeats=100
    ... )
    

    """
    random_gsp_list = []
    np.random.seed(random_seed)
    
    random_seed_list = np.random.choice(1902772, size=n_repeats, replace=False)
    
    for i in np.arange(n_repeats):
        random_seed = random_seed_list[i]
    
        cellxcell_shuffle = _build_random_adjacency_matrix(
            adata,
            cellxcell,
            n_nearest_neighbors=n_nearest_neighbors,
            random_seed=random_seed,
            sections=sections
        )
        
        # Normalize the weights (L1 normalization for each row)
        cellxcell_shuffle = normalize(cellxcell_shuffle, axis=1, norm='l1')
        
        random_order1 = genexcell @ cellxcell_shuffle.T

        random_gsp_list.append(_rowwise_cosine_similarity(genexcell, random_order1))
    
    return random_gsp_list


#: Below this many ligand/receptor genes, the q0.95-q0.75 spread that
#: iqrLogNormalize divides by is estimated from too few genes to be stable -
#: and can be exactly zero, which drops into its zero-IQR fallback. Targeted
#: panels land here routinely (a Xenium breast panel matched 11 of 2,951
#: database pairs).
_MIN_LR_GENES_FOR_STABLE_IQR = 100


def _check_specificity_reference(specificity_reference: str, n_lr_genes: int) -> None:
    if specificity_reference not in ('lr', 'all'):
        raise ValueError(
            f"specificity_reference must be 'lr' or 'all', got "
            f"{specificity_reference!r}"
        )
    if specificity_reference == 'lr' and n_lr_genes < _MIN_LR_GENES_FOR_STABLE_IQR:
        warnings.warn(
            f"specificity_reference='lr' normalises cell type specificity "
            f"against the spread of the {n_lr_genes} ligand/receptor genes, "
            f"which is too few for a stable estimate (and may be exactly "
            f"zero). This is common on targeted panels. Consider "
            f"specificity_reference='all' to normalise against every gene "
            f"in the dataset instead.",
            UserWarning,
        )


def _check_detection_gate_args(expressed_pct, min_cells) -> None:
    """Validate the per-cell-type detection gate's two parameters."""
    if isinstance(expressed_pct, bool) or not isinstance(
            expressed_pct, (int, float, np.integer, np.floating)) \
            or not (0.0 <= float(expressed_pct) <= 1.0):
        raise ValueError(
            f"expressed_pct_celltype must be a number in [0, 1], got "
            f"{expressed_pct!r}")
    if isinstance(min_cells, bool) or not isinstance(
            min_cells, (int, np.integer)) or int(min_cells) < 0:
        raise ValueError(
            f"min_cells_celltype must be an integer >= 0, got {min_cells!r}")


def _detection_gate(X, labels, genes, groups, expressed_pct: float,
                    min_cells: int) -> pd.DataFrame:
    """Per-cell-type detection gate (genes x groups, bool).

    True where a gene is non-zero in at least
    ``max(ceil(expressed_pct * n_cells_in_group), min_cells)`` cells of the
    group: COSG's low-expression rule (``cosg._floor.floor_thresholds``) with
    the threshold taken as a whole number of cells. COSG compares the count
    with the floating-point product itself, so where the product should be a
    whole number k but rounds just above it (100 cells x 0.07 =
    7.000000000000001) a gene in exactly k cells is dropped, and COSG's float32
    GPU paths round differently from its float64 CPU paths. The whole-number
    threshold implements the rule as written, the same on every backend. For
    0.05, 0.1, 0.15, 0.2, 0.25, 0.3 and 0.5 it removes exactly what COSG's
    float64 rule removes, for every group of up to 20,000 cells (checked);
    0.07 differs at 153 group sizes in that range (100, 200, ...).

    LARIS applies this gate *after* the specificity unit is fitted on the
    unfiltered COSG scores (v0.16.2). Up to v0.16.1 COSG applied the same rule
    inside ``cosg.cosg``, before ``iqrLogNormalize`` fitted each cell type's
    q0.95 - q0.75 unit, so the threshold changed the unit of every gene that
    passed it. Applied afterwards, the gate only removes (gene, cell type)
    entries: changing the threshold never rescales an entry it keeps.

    ``X`` is cells x genes (sparse or dense) with columns aligned to
    ``genes``; ``labels`` gives each row's group; ``groups`` are the
    specificity table's columns (matched as strings).
    """
    lab = np.asarray(labels).astype(str)
    if sp.issparse(X):
        B = sp.csr_matrix(X, copy=True)
        B.data = (B.data != 0).astype(np.float64)
        B.eliminate_zeros()
    else:
        B = (np.asarray(X) != 0).astype(np.float64)
    out = np.zeros((len(genes), len(groups)), dtype=bool)
    for j, g in enumerate(groups):
        rows = lab == str(g)
        n = int(rows.sum())
        if n == 0:          # a group with no cells detects nothing
            continue
        # The relative tolerance absorbs the rounding of n * pct just above a whole number (100 x 0.07 =
        # 7.000000000000001) without turning a tiny positive product into 0 (an absolute - 1e-9 did,
        # with min_cells=0 and n * pct <= 1e-9; AGY's audit, 2026-12-11).
        threshold = max(math.ceil(float(n) * float(expressed_pct) * (1.0 - 1e-12)),
                        int(min_cells))
        counts = np.asarray(B[rows].sum(axis=0), dtype=np.float64).ravel()
        out[:, j] = counts >= threshold
    return pd.DataFrame(out, index=pd.Index(genes), columns=groups)


def _require_unique_gene_names(names, where: str) -> None:
    """Raise on duplicated gene names (v0.16.2). COSG's tables keep one entry per
    name (``cosg.indexByGene`` keeps the highest-scoring duplicate) while the
    detection gate would count another, so a duplicated name has no single
    specificity; ``prepareLRBackground`` already refuses them."""
    names = pd.Index(names)
    if not names.is_unique:
        dup = list(names[names.duplicated()].unique()[:5])
        fix = ("A cytome's gene names come from its genes table (the 'symbol' column "
               "where present, else 'gene_id'); 'gene_id' is made unique when the cytome "
               "is written, 'symbol' is not. Write the cytome from an AnnData with unique "
               "names (e.g. after var_names_make_unique())."
               if where.startswith("cytome") else
               "Make them unique (e.g. var_names_make_unique()).")
        raise ValueError(
            f"Gene names must be unique for the cell type specificity ({where}); "
            f"duplicated: {dup}. {fix}")


def _detection_counts(X, labels, genes, groups) -> pd.DataFrame:
    """Cells of each group in which each gene is non-zero (genes x groups, int).

    The count the detection gate compares with its threshold
    (:func:`_detection_gate`), returned so that it can be reported:
    ``n_sender_expressing`` and ``n_receiver_expressing`` of the cell-type
    results (v0.17.0). ``X`` is cells x genes with columns aligned to
    ``genes``; ``labels`` gives each row's group.
    """
    lab = np.asarray(labels).astype(str)
    if sp.issparse(X):
        B = sp.csr_matrix(X, copy=True)
        B.data = (B.data != 0).astype(np.float64)
        B.eliminate_zeros()
    else:
        B = (np.asarray(X) != 0).astype(np.float64)
    out = np.zeros((len(genes), len(groups)), dtype=np.int64)
    for j, g in enumerate(groups):
        rows = lab == str(g)
        if rows.any():
            out[:, j] = np.rint(np.asarray(
                B[rows].sum(axis=0), dtype=np.float64).ravel()).astype(np.int64)
    return pd.DataFrame(out, index=pd.Index(genes), columns=groups)


def _check_no_duplicate_entries(X, what: str = "The expression matrix") -> None:
    """Refuse a sparse matrix that stores an entry more than once.

    scipy allows it (the stored parts add up), but LARIS counts stored
    entries as detections and reads stored values one by one, so detection
    fractions, the cell-type score, the label-free association and the
    weaker-partner test would all be wrong without an error. A matrix in
    canonical form passes at once; one with unsorted indices is checked on
    a copy of its index arrays.
    """
    if not (sp.issparse(X) and getattr(X, 'format', None) in ('csr', 'csc')):
        return
    if X.has_canonical_format:
        return
    pattern = type(X)((np.ones(X.nnz, dtype=np.int8), X.indices.copy(),
                       X.indptr.copy()), shape=X.shape)
    pattern.sum_duplicates()
    extra = int(X.nnz - pattern.nnz)
    if extra:
        raise ValueError(
            f"{what} stores {extra:,} entries more than once (a sparse "
            "matrix that is not in canonical form). LARIS counts stored "
            "entries as detections, so its detection fractions, scores and "
            "P values would be wrong. Sum them first, for example with "
            "`adata.X.sum_duplicates()`.")


def _check_min_contact_cells(min_contact_cells) -> None:
    """``min_contact_cells`` must be a whole number >= 0."""
    if (isinstance(min_contact_cells, bool)
            or not isinstance(min_contact_cells, (int, np.integer))
            or min_contact_cells < 0):
        raise ValueError(
            f"min_contact_cells must be an integer >= 0, got "
            f"{min_contact_cells!r}")


def _check_exponent(name: str, value) -> None:
    """``spatial_weight`` and ``abundance_weight`` are exponents of terms of
    the score: finite numbers >= 0."""
    if (isinstance(value, bool)
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value) or value < 0):
        raise ValueError(
            f"{name} must be a finite number >= 0, got {value!r}")


def _direct_contact_counts(order1, cluster_mat) -> np.ndarray:
    """Cells in direct contact, for every pair of cell types (N x N, int).

    ``order1[b, i] > 0`` says that cell ``i`` has a cell of type ``b`` among
    its neighbours on the co-localization graph (the cell itself is not its
    own neighbour there); ``cluster_mat[a, i]`` says that cell ``i`` is of
    type ``a``. For two different cell types the count is the number of
    cells of ``a`` with a neighbour of ``b`` plus the number of cells of
    ``b`` with a neighbour of ``a``; for a cell type with itself it is the
    number of its cells that have a neighbour of their own type. Symmetric.
    """
    touch = sp.csr_matrix(order1, dtype=np.float64, copy=True)
    touch.data = (touch.data > 0).astype(np.float64)
    touch.eliminate_zeros()
    member = sp.csr_matrix(cluster_mat, dtype=np.float64)
    one_way = np.asarray((member @ touch.T).todense(), dtype=np.float64)
    n = one_way + one_way.T
    np.fill_diagonal(n, np.diag(one_way))
    return np.rint(n).astype(np.int64)


def _apply_detection_gate(spec: pd.DataFrame, gate: pd.DataFrame) -> pd.DataFrame:
    """``spec`` with every (gene, cell type) entry outside the gate set to 0.

    Entries the gate keeps are returned bit for bit; NaN rows (genes absent
    from the data) stay NaN.
    """
    g = gate.reindex(index=spec.index, columns=spec.columns, fill_value=False)
    return spec.where(g.to_numpy() | spec.isna().to_numpy(), 0.0)


def _anndata_x_layer(ds, modality: str = 'RNA') -> str:
    """The layer holding what was ``adata.X``, as a bare layer name.

    Thin alias over the reader's resolver so the streaming COSG path and
    :func:`laris.pp.readCytome` can never disagree about which matrix is
    the expression.
    """
    from ..preprocessing._io import _resolve_x_layer
    return _resolve_x_layer(ds, modality=modality)


def _cytome_detection_gate(source, genes, groups, groupby: str, modality: str,
                           expressed_pct: float, min_cells: int) -> pd.DataFrame:
    """:func:`_detection_gate` on a cytome: one streamed read of the ``genes``
    columns of the layer COSG reads (the one that held ``adata.X``), with the
    group labels from the cells table, in file order."""
    from ..preprocessing._io import (_open_cytome, _cytome_gene_names,
                                     _read_cytome_columns)

    ds, opened_here = _open_cytome(source)
    try:
        names = _cytome_gene_names(ds)
        _require_unique_gene_names(names, 'cytome gene table')
        first = {name: i for i, name in enumerate(names)}
        missing = [g for g in genes if g not in first]
        if missing:
            raise ValueError(
                f"{len(missing)} scored gene(s) are not in the cytome gene "
                f"table under LARIS's gene names (e.g. {missing[:3]}), so their "
                f"detection cannot be counted.")
        cols = np.asarray([first[g] for g in genes], dtype=np.int64)
        layer = _anndata_x_layer(ds, modality=modality)
        X = _read_cytome_columns(ds, modality, layer, cols)
        cells = ds.cells.to_pandas()
        if groupby not in cells.columns:
            raise KeyError(f"groupby={groupby!r} is not a column of the cytome "
                           f"cells table")
        labels = cells[groupby].to_numpy()
    finally:
        if opened_here:
            ds.close()
    return _detection_gate(X, labels, genes, groups, expressed_pct, min_cells)


def _cytome_detection_counts(source, genes, groups, groupby: str,
                             modality: str = 'RNA') -> pd.DataFrame:
    """:func:`_detection_counts` on a cytome: the same streamed read as
    :func:`_cytome_detection_gate` (the layer that held ``adata.X``)."""
    from ..preprocessing._io import (_open_cytome, _cytome_gene_names,
                                     _read_cytome_columns)

    ds, opened_here = _open_cytome(source)
    try:
        names = _cytome_gene_names(ds)
        first = {name: i for i, name in enumerate(names)}
        missing = [g for g in genes if g not in first]
        if missing:
            raise ValueError(
                f"{len(missing)} scored gene(s) are not in the cytome gene "
                f"table under LARIS's gene names (e.g. {missing[:3]}), so their "
                f"detection cannot be counted.")
        cols = np.asarray([first[g] for g in genes], dtype=np.int64)
        layer = _anndata_x_layer(ds, modality=modality)
        X = _read_cytome_columns(ds, modality, layer, cols)
        cells = ds.cells.to_pandas()
        labels = cells[groupby].to_numpy()
    finally:
        if opened_here:
            ds.close()
    return _detection_counts(X, labels, genes, groups)


def _support_columns(res: pd.DataFrame, adata, cytome_source, lr_adata,
                     groupby: str, groups) -> pd.DataFrame:
    """The cells behind every row, added as columns (v0.17.0).

    ``n_sender_expressing`` / ``n_receiver_expressing``: cells of the sender
    type in which the ligand is non-zero, and cells of the receiver type in
    which the receptor is non-zero (the counts of the detection gate).
    ``sender_fraction`` / ``receiver_fraction``: the same as shares of the
    cell type. ``n_contact_cells``: cells of the two types in direct contact
    (the count of the direct-contact rule). ``same_cell_type``: sender and
    receiver are the same cell type. None of them enters the score.
    """
    groups = list(groups)
    genes = list(pd.unique(np.concatenate([
        res['ligand'].to_numpy(dtype=object),
        res['receptor'].to_numpy(dtype=object)])))
    if cytome_source is not None:
        counts = _cytome_detection_counts(cytome_source, genes, groups, groupby)
    else:
        first = {name: i for i, name in enumerate(adata.var_names)}
        pos = np.asarray([first[g] for g in genes], dtype=np.int64)
        counts = _detection_counts(adata.X[:, pos],
                                   adata.obs[groupby].to_numpy(), genes, groups)
    size = (pd.Series(np.asarray(lr_adata.obs[groupby]).astype(str))
            .value_counts().reindex([str(g) for g in groups]).fillna(0)
            .to_numpy(dtype=np.float64))
    c = counts.to_numpy()
    gi = pd.Index(genes)
    col = {str(g): j for j, g in enumerate(groups)}
    s = np.fromiter((col[str(x)] for x in res['sender']), np.int64, len(res))
    r = np.fromiter((col[str(x)] for x in res['receiver']), np.int64, len(res))
    li = gi.get_indexer(res['ligand'])
    ri = gi.get_indexer(res['receptor'])
    res['n_sender_expressing'] = c[li, s]
    res['n_receiver_expressing'] = c[ri, r]
    with np.errstate(divide='ignore', invalid='ignore'):
        res['sender_fraction'] = np.where(size[s] > 0, c[li, s] / size[s], 0.0)
        res['receiver_fraction'] = np.where(size[r] > 0, c[ri, r] / size[r], 0.0)
    if len(res) and max(float(np.nanmax(res['sender_fraction'])),
                        float(np.nanmax(res['receiver_fraction']))) > 1.0 + 1e-9:
        # cannot happen when the two inputs describe the same cells with the
        # same labels (checked at the start of runLARIS)
        raise RuntimeError(
            "A detection fraction above 1: the detection counts and the "
            "cell type sizes do not come from the same cells or labels. "
            "Please report this; the inputs passed the alignment check.")
    contact = lr_adata.uns.get('cosg_lr', {}).get('n_contact_cells')
    if contact is not None:
        res['n_contact_cells'] = contact.to_numpy()[s, r]
    res['same_cell_type'] = (s == r)
    return res


def _rank_in_class(res: pd.DataFrame) -> pd.Series:
    """Rank of each row by ``interaction_score`` among the rows of its own
    class: rows between two different cell types, or rows of a cell type with
    itself. 1 is the highest score; ties share the smallest rank ('min')."""
    same = res['same_cell_type'].to_numpy(dtype=bool)
    out = pd.Series(np.zeros(len(res), dtype=np.int64), index=res.index)
    for flag in (False, True):
        m = same == flag
        if m.any():
            out[m] = res.loc[m, 'interaction_score'].rank(
                ascending=False, method='min').astype(np.int64)
    return out


def _cosg_scores_from_cytome(
    source,
    lr_set,
    groupby: str,
    mu: float,
    expressed_pct: float,
    remove_lowly_expressed: bool,
    modality: str = 'RNA',
    specificity_reference: str = 'lr',
    extra_genes=None,
    min_cells: int = 3,
):
    """COSG specificity for the LR genes, streamed from a cytome file.

    Reads the expression in chunks via ``cosg.run_cosg_cytome`` instead of
    materialising a cells x LR-genes AnnData. COSG's specificity is computed
    per gene, so scoring every gene and then keeping the LR rows gives the
    same numbers as scoring the LR subset directly - the normalisation that
    *is* gene-set dependent (``iqrLogNormalize``) is applied afterwards, to
    the same subset in the same order.

    COSG runs without its low-expression filter: the unit is fitted on the
    unfiltered scores and the per-cell-type detection gate
    (``remove_lowly_expressed``, ``expressed_pct``, ``min_cells``) is applied
    afterwards by :func:`_detection_gate`, with counts from one streamed read
    of the scored genes (v0.16.2; see :func:`_detection_gate`).

    The layer is pinned to whatever held ``adata.X``. With cosg 1.1.2 and
    cytome 0.2.6, ``layer='auto'`` applied log1p a second time to a store
    written from a log-normalised AnnData (tutorial tonsil: correlation 0.986,
    errors up to 0.11 in specificity). cosg >= 1.2.1 resolves ``'auto'`` to
    the stored matrix in that case and agrees with the in-memory path to
    float32 precision; LARIS still passes the layer explicitly, so the result
    never depends on how ``'auto'`` resolves.
    """
    from ..preprocessing._io import _open_cytome

    _check_detection_gate_args(expressed_pct, min_cells)
    ds, opened_here = _open_cytome(source)
    try:
        from ..preprocessing._io import _cytome_gene_names
        _require_unique_gene_names(_cytome_gene_names(ds), 'cytome gene table')
        n_genes = len(ds.genes.to_pandas())
        layer = _anndata_x_layer(ds, modality=modality)
        cosg_out = cosg.run_cosg_cytome(
            ds,
            groupby=groupby,
            n_genes_user=n_genes,
            mu=mu,
            expressed_pct=expressed_pct,
            remove_lowly_expressed=False,
            modality=modality,
            layer=layer,
            verbose=False,
        )
    finally:
        if opened_here:
            ds.close()

    columns = {}
    for j, group in enumerate(cosg_out['groups_order']):
        columns[f'names::{group}'] = cosg_out['names'][:, j]
        columns[f'scores::{group}'] = cosg_out['scores'][:, j]
    cosg_scores = cosg.indexByGene(
        pd.DataFrame(columns),
        set_nan_to_zero=True,
        convert_negative_one_to_zero=True,
    )

    present = [gene for gene in lr_set if gene in cosg_scores.index]
    if not present:
        raise ValueError(
            "None of the ligand/receptor genes were found in the cytome "
            "gene table while computing cell type specificity."
        )
    if len(present) < len(lr_set):
        warnings.warn(
            f"{len(lr_set) - len(present)} ligand/receptor gene(s) are absent "
            f"from the cytome gene table and were skipped when computing cell "
            f"type specificity."
        )
    _check_specificity_reference(specificity_reference, len(present))

    # iqrLogNormalize divides each cell type column by that column's
    # q0.95-q0.75 spread over the rows it is given, so the reference set is
    # decided by whether we subset before or after normalising. extra_genes
    # (the factorized-null background pool) never enter an 'lr'-reference
    # fit: the transform is fitted on the reference rows and applied.
    if extra_genes is not None:
        from ._background import _iqr_fit, _iqr_apply
        out_index = pd.Index(present).union(
            pd.Index(extra_genes).intersection(cosg_scores.index))
        if specificity_reference == 'all':
            spec = cosg.iqrLogNormalize(cosg_scores).reindex(index=out_index)
        else:
            iqr = _iqr_fit(cosg_scores, fit_rows=present)
            full = pd.DataFrame(_iqr_apply(cosg_scores.values, iqr.values),
                                index=cosg_scores.index,
                                columns=cosg_scores.columns)
            spec = full.reindex(index=out_index)
    elif specificity_reference == 'all':
        spec = cosg.iqrLogNormalize(cosg_scores).reindex(index=present)
    else:
        spec = cosg.iqrLogNormalize(cosg_scores.reindex(index=present))

    # The detection gate comes after the unit (v0.16.2): it removes entries,
    # it never rescales the ones it keeps.
    if remove_lowly_expressed:
        gate = _cytome_detection_gate(
            source, list(spec.index), list(spec.columns), groupby, modality,
            expressed_pct, min_cells)
        spec = _apply_detection_gate(spec, gate)
    return spec


def _calculate_ligand_receptor_specificity(
    adata: Optional[ad.AnnData],
    laris_lr: pd.DataFrame,
    groupby: str = 'CellTypes',
    mu: float = 100,
    expressed_pct: float = 0.1,
    remove_lowly_expressed: bool = True,
    mask_threshold: float = 1e-6
,
    specificity_reference: str = 'lr',
    cytome_source=None,
    extra_genes=None,
    min_cells: int = 3,
) -> pd.DataFrame:
    """
    Calculate cell type specificity of individual ligands and receptors.
    
    This function computes how specifically each ligand and receptor gene is expressed
    in different cell types using the COSG (COSine similarity-based Gene specificity)
    method. Results are normalized to create a gene × cell type matrix.
    
    Parameters
    ----------
    adata : AnnData
        Annotated data matrix with gene expression data.
    laris_lr : pd.DataFrame
        DataFrame containing ligand-receptor pairs (from `runLARIS()`).
        Must have 'ligand' and 'receptor' columns.
    groupby : str, default='CellTypes'
        Column in adata.obs defining cell type groups.
    mu : float, default=100
        Regularization parameter for COSG algorithm.
    expressed_pct : float, default=0.1
        Detection gate: a gene's specificity in a cell type is set to 0 when
        fewer than ``max(expressed_pct * n_cells, min_cells)`` of the type's
        cells express it (COSG's rule).
    remove_lowly_expressed : bool, default=True
        Whether to apply the detection gate. The gate is applied after the
        unit is fitted on the unfiltered COSG scores (v0.16.2), so it only
        removes entries and never rescales the entries it keeps.
    mask_threshold : float, default=1e-6
        Not used.
    min_cells : int, default=3
        Minimum number of expressing cells of the detection gate (COSG's
        ``expressed_min_num_cells_in_target_group``).
        
    Returns
    -------
    pd.DataFrame
        DataFrame where:
        - Rows: Gene names (ligands and receptors)
        - Columns: Cell types
        - Values: Normalized specificity scores [0, 1]
        
    Examples
    --------
    >>> # Calculate specificity of L and R genes
    >>> lr_specificity = la.tl._calculate_ligand_receptor_specificity(
    ...     adata, laris_results, groupby='cell_type'
    ... )
    >>> 
    >>> # Check specificity of a specific ligand
    >>> print(lr_specificity.loc['Vegfa', :])
    

    """
    # Extract unique ligands and receptors
    lr_set = np.unique(np.hstack([laris_lr['ligand'].values, laris_lr['receptor'].values]))

    # A cytome source is scored straight from disk - no cells x LR-genes
    # AnnData is ever built.
    if cytome_source is not None:
        return _cosg_scores_from_cytome(
            cytome_source, lr_set, groupby=groupby, mu=mu,
            expressed_pct=expressed_pct,
            remove_lowly_expressed=remove_lowly_expressed,
            specificity_reference=specificity_reference,
            extra_genes=extra_genes,
            min_cells=min_cells,
        )
    _check_detection_gate_args(expressed_pct, min_cells)
    _require_unique_gene_names(adata.var_names, 'var_names')

    _check_specificity_reference(specificity_reference, len(lr_set))

    # COSG's specificity is computed per gene, so scoring the whole
    # transcriptome and keeping the LR rows gives the same raw scores as
    # scoring the LR subset. Only the normalisation below is gene-set
    # dependent, which is exactly what specificity_reference selects.
    # extra_genes (the factorized-null background pool) ride along in the
    # scored set but never enter an 'lr'-reference IQR fit: the transform is
    # fitted on the reference population and applied to them.
    if extra_genes is not None:
        score_set = pd.Index(lr_set).union(pd.Index(extra_genes))
        score_set = score_set[score_set.isin(adata.var_names)]
    else:
        score_set = lr_set
    lr_gene_adata = (adata[:, score_set].copy()
                     if specificity_reference == 'lr' else adata.copy())

    # COSG without its low-expression filter: the unit below is fitted on the
    # unfiltered scores and the detection gate is applied afterwards (v0.16.2).
    # Up to v0.16.1 COSG's filter zeroed the lowly expressed entries first, so
    # the threshold changed every cell type's q0.95 - q0.75 unit.
    cosg.cosg(
        lr_gene_adata,
        key_added='cosg',
        mu=mu,
        expressed_pct=expressed_pct,
        remove_lowly_expressed=False,
        n_genes_user=lr_gene_adata.n_vars,
        groupby=groupby
    )
    ### Normalize the COSG scores
    cosg_scores=cosg.indexByGene(
        lr_gene_adata.uns['cosg']['COSG'],
        # gene_key="names", score_key="scores",
        set_nan_to_zero=True,
        convert_negative_one_to_zero=True
    )
    if specificity_reference == 'all':
        out_index = score_set if extra_genes is not None else lr_set
        gene_by_group_cosg = cosg.iqrLogNormalize(cosg_scores).reindex(index=out_index)
    elif extra_genes is not None:
        # Fit the IQR on the LR reference rows only (matching the
        # extra_genes=None behaviour bit for bit), then apply the fitted
        # transform to the whole scored set including the background pool.
        from ._background import _iqr_fit, _iqr_apply
        fit_rows = pd.Index(lr_set).intersection(cosg_scores.index)
        iqr = _iqr_fit(cosg_scores, fit_rows=fit_rows)
        gene_by_group_cosg = pd.DataFrame(
            _iqr_apply(cosg_scores.values, iqr.values),
            index=cosg_scores.index, columns=cosg_scores.columns)
    else:
        gene_by_group_cosg = cosg.iqrLogNormalize(cosg_scores)

    # The detection gate comes after the unit (v0.16.2): it removes entries,
    # it never rescales the ones it keeps. Counted on the matrix COSG scored.
    if remove_lowly_expressed:
        genes = list(gene_by_group_cosg.index)
        first = {name: i for i, name in enumerate(adata.var_names)}   # unique: checked above
        pos = np.asarray([first.get(g, -1) for g in genes], dtype=np.int64)
        found = pos >= 0
        X = adata.X[:, pos[found]] if found.any() else None
        gate = pd.DataFrame(False, index=pd.Index(genes),
                            columns=gene_by_group_cosg.columns)
        if X is not None:
            kept = [g for g, f in zip(genes, found) if f]
            gate.loc[kept] = _detection_gate(
                X, adata.obs[groupby].to_numpy(), kept,
                list(gene_by_group_cosg.columns), expressed_pct, min_cells
            ).to_numpy()
        gene_by_group_cosg = _apply_detection_gate(gene_by_group_cosg, gate)

    # # Process COSG result and prepare to populate the DataFrame
    # names = pd.DataFrame(lr_gene_adata.uns['cosg']['names']).T
    # scores = pd.DataFrame(lr_gene_adata.uns['cosg']['scores']).T
    # cell_types = names.index.values

    # # Initialize DataFrame for results
    # flat_genes = np.unique(np.concatenate(names.values))
    # gene_by_group_cosg = pd.DataFrame(index=flat_genes, columns=cell_types)

    # # Fill the DataFrame with scores
    # for cell_type in cell_types:
    #     gene_names = names.loc[cell_type].values
    #     gene_scores = scores.loc[cell_type].values
    #     gene_by_group_cosg.loc[gene_names, cell_type] = gene_scores

    # # Mask and normalize
    # mask_tiny = gene_by_group_cosg < mask_threshold
    # gene_by_group_cosg[mask_tiny] = 0
    # gene_by_group_cosg = normalize(gene_by_group_cosg, norm="l1", axis=0)
    # gene_by_group_cosg = pd.DataFrame(gene_by_group_cosg, columns=cell_types, index=flat_genes)
    # gene_by_group_cosg[mask_tiny] = 0

    return gene_by_group_cosg


def _calculate_diffused_lr_specificity(
    lr_adata: ad.AnnData,
    groupby: str = 'CellTypes',
    mu: float = 100,
    expressed_pct: float = 0.05,
    remove_lowly_expressed: bool = True,
    mask_threshold: float = 1e-6
) -> pd.DataFrame:
    """
    Calculate cell type specificity of diffused ligand-receptor interaction scores.
    
    This function computes how specifically each LR interaction score (computed by
    `prepareLRInteraction()`) is enriched in different cell types.
    
    Parameters
    ----------
    lr_adata : AnnData
        AnnData object containing LR interaction scores.
    groupby : str, default='CellTypes'
        Column in lr_adata.obs defining cell type groups.
    mu : float, default=100
        Regularization parameter for COSG algorithm.
    expressed_pct : float, default=0.05
        Minimum fraction of cells in a group that must have non-zero LR score.
    remove_lowly_expressed : bool, default=True
        Whether to filter lowly expressed LR pairs.
    mask_threshold : float, default=1e-6
        Threshold below which values are set to 0.
        
    Returns
    -------
    pd.DataFrame
        DataFrame where:
        - Rows: LR pair names (format: "ligand::receptor")
        - Columns: Cell types
        - Values: Min-max normalized specificity scores [0, 1]
        
    Examples
    --------
    >>> # Calculate diffused LR specificity
    >>> lr_spec = la.tl._calculate_diffused_lr_specificity(
    ...     lr_adata, groupby='cell_type'
    ... )
    

    """
    # Perform COSG analysis
    cosg.cosg(
        lr_adata,
        key_added='cosg',
        mu=mu,
        expressed_pct=expressed_pct,
        remove_lowly_expressed=remove_lowly_expressed,
        n_genes_user=lr_adata.n_vars,
        groupby=groupby
    )


    ### Normalize the COSG scores
    cosg_scores=cosg.indexByGene(
        lr_adata.uns['cosg']['COSG'],
        # gene_key="names", score_key="scores",
        set_nan_to_zero=True,
        convert_negative_one_to_zero=True
    )
    lr_by_group_cosg=cosg.iqrLogNormalize(cosg_scores)

    # # Retrieve names and scores from COSG results
    # names = pd.DataFrame(lr_adata.uns['cosg']['names']).T
    # scores = pd.DataFrame(lr_adata.uns['cosg']['scores']).T
    # cell_types = names.index.values

    # # Initialize lists to store the ordered gene names and scores
    # ordered_genes = []
    # ordered_scores = []

    # # Collect genes and scores per cell type
    # for cell_type in cell_types:
    #     gene_names = names.loc[cell_type].values
    #     gene_scores = scores.loc[cell_type].values
    #     ordered_genes.append(gene_names)
    #     ordered_scores.append(gene_scores)

    # # Create a flat list of unique gene names
    # flat_genes = np.unique(np.concatenate(ordered_genes))

    # # Initialize a DataFrame to hold the final results
    # df = pd.DataFrame(index=flat_genes, columns=cell_types)

    # # Populate the DataFrame with scores
    # for i, cell_type in enumerate(cell_types):
    #     gene_names = ordered_genes[i]
    #     gene_scores = ordered_scores[i]
    #     df.loc[gene_names, cell_type] = gene_scores

    # # Normalize and handle tiny values
    # df.fillna(0, inplace=True)
    # df[df < mask_threshold] = 0
    # df = (df - df.min(axis=0)) / (df.max(axis=0) - df.min(axis=0))

    return lr_by_group_cosg


def _calculate_specificity_in_spatial_neighborhood(
    adata: ad.AnnData,
    lr_adata: ad.AnnData,
    groupby: str = 'CellTypes',
    use_rep_spatial: str = 'X_spatial',
    number_nearest_neighbors: int = 10,
    mu: float = 100,
    sigma: Union[float, str] = 'adaptive',
    return_by_group: bool = True,
    key_added: str = 'cosg',
    column_delimiter: str = '@@',
    section_key=None,
    return_internals: bool = False,
    min_contact_cells: int = 3,
) -> pd.DataFrame:
    """
    Calculate cell type pair specificity scores in spatial neighborhoods.
    
    This function computes how specifically each LR interaction is enriched in
    different combinations of spatially neighboring cell types. It considers
    both the cell types of sender and receiver cells and their spatial proximity.
    
    Parameters
    ----------
    adata : AnnData
        Annotated data matrix with spatial coordinates and cell type annotations.
        Must have `.obsm[use_rep_spatial]` and `.obs[groupby]`.
    lr_adata : AnnData
        AnnData object containing LR interaction scores.
        Must have `.X` with scores and `.var_names` with LR pair identifiers.
    groupby : str, default='CellTypes'
        Key in adata.obs for cell type/group annotations.
    use_rep_spatial : str, default='X_spatial'
        Key in adata.obsm for spatial coordinates.
    number_nearest_neighbors : int, default=10
        Number of neighbors to consider in the spatial neighborhood.
    mu : float, default=100
        Regularization parameter for the COSG-style specificity calculation.
        Higher values increase regularization strength.
    return_by_group : bool, default=True
        Whether to return results organized by cell type pairs.
    key_added : str, default='cosg'
        Key under which to store results in lr_adata.uns.
    column_delimiter : str, default='@@'
        Delimiter used to separate attributes in multi-level column names.
    min_contact_cells : int, default=3
        Direct-contact rule (v0.17.0). A pair of cell types with fewer than
        this many cells in direct contact on the co-localization graph gets
        no co-localization field, so every one of its values is 0. The count
        is, for two different cell types, the cells of the first with a
        neighbour of the second plus the cells of the second with a
        neighbour of the first; for a cell type with itself, its cells with
        a neighbour of their own type. 0 switches the rule off (the
        behaviour up to v0.16.2). The counts are stored in
        ``lr_adata.uns[key_added]['n_contact_cells']``.
    
    Returns
    -------
    pd.DataFrame
        DataFrame where:
        - Rows: LR pair names (format: "ligand::receptor")
        - Columns: Cell type pair names (format: "cell_type_i::cell_type_j")
        - Values: IQR log-normalized specificity scores
    
    Raises
    ------
    ValueError
        If required data is missing from AnnData objects or if parameters
        have invalid values.
    
    Examples
    --------
    >>> # Calculate spatial neighborhood specificity
    >>> spatial_spec = la.tl._calculate_specificity_in_spatial_neighborhood(
    ...     adata, lr_adata, groupby='cell_type'
    ... )
    >>> 
    >>> # Check specificity for a specific LR pair and cell type combination
    >>> print(spatial_spec.loc['Vegfa::Kdr', 'Endothelial::Tumor'])
    
    Notes
    -----
    This function:
    1. Builds a spatial neighborhood graph
    2. Computes cell type composition of each cell's neighborhood
    3. Creates all pairwise cell type combinations
    4. Calculates cosine similarity between LR scores and cell type pair patterns
    5. Applies regularization and normalization
    
    The results quantify how much each LR interaction is associated with
    specific sender-receiver cell type pairs in the spatial context.
    
    This function stores results in lr_adata.uns[key_added] and returns
    a DataFrame of normalized scores.
    """
    # Check if required data exists in AnnData objects
    if groupby not in adata.obs:
        raise ValueError(f"'{groupby}' not found in adata.obs")
    if use_rep_spatial not in adata.obsm:
        raise ValueError(f"'{use_rep_spatial}' not found in adata.obsm")

    # Get group information
    group_info = adata.obs[groupby].copy()
    n_cell = adata.n_obs
    
    # Determine group order
    if hasattr(group_info, "cat"):
        groups_order = list(group_info.cat.categories)
    else:
        unique_values = group_info.unique()
        
        # Helper function to check if all values are numeric
        def _is_all_numeric(groups):
            try:
                [float(x) for x in groups]
                return True
            except ValueError:
                return False

        if _is_all_numeric(unique_values):
            groups_order = sorted(unique_values, key=lambda x: float(x))
        else:
            groups_order = sorted(unique_values)
    
    n_cluster = len(groups_order)
    
    # Create sparse matrix for cluster membership
    group_to_row = {group: i for i, group in enumerate(groups_order)}
    row_indices = np.array([group_to_row[group] for group in group_info])
    col_indices = np.arange(n_cell)
    data = np.ones_like(col_indices, dtype=int)
    cluster_mat = csr_matrix((data, (row_indices, col_indices)), shape=(n_cluster, n_cell))
    
    # Create spatial neighborhood graph
    X_spatial = adata.obsm[use_rep_spatial].copy()
    cellxcell = _sectioned_kneighbors_graph(
        X_spatial,
        n_neighbors=number_nearest_neighbors,
        sections=_resolve_sections(adata, section_key, adata.n_obs),
        mode='distance',
        include_self=False,
        tie_breaker=np.asarray(adata.obs_names, dtype=str),
    )
    cellxcell = _apply_knn_kernel(cellxcell, sigma=sigma)
    
    # Calculate first-order neighborhood composition
    order1 = cluster_mat @ cellxcell.T
    
    # Get cell type pair interactions
    ctXct_cell, ctXct = _pairwise_row_multiply(order1, cell_types=groups_order)

    # Direct-contact rule (v0.17.0). The field of a pair (A, B) is the product
    # of the two neighbourhood compositions over ALL cells, so it is non-zero
    # at a cell of a third type that has an A cell and a B cell among its
    # neighbours, also when no A cell has a B neighbour: a thin layer of a
    # third cell type bridges the two. Such a column holds small values only,
    # its own unit then scales them up, and rows between cell types that
    # never touch reach the top of the ranking. A pair with fewer than
    # ``min_contact_cells`` cells in direct contact therefore gets no field.
    # The rows are zeroed BEFORE the cosine, so the pair also leaves the sum
    # over cell-type pairs in the regularization below and in the
    # matched-gene null (an all-zero field scores 0 for every pseudo-pair).
    _check_min_contact_cells(min_contact_cells)
    n_contact = _direct_contact_counts(order1, cluster_mat)
    if min_contact_cells > 0:
        _has_contact = (n_contact >= min_contact_cells).ravel()   # row i * N + j, as built above
        if not _has_contact.all():
            ctXct_cell = (sp.diags(_has_contact.astype(np.float64))
                          @ ctXct_cell).tocsr()
            ctXct_cell.eliminate_zeros()
            ctXct_cell.sort_indices()
    n_contact = pd.DataFrame(n_contact, index=list(groups_order),
                             columns=list(groups_order))
    
    # Row norms of the cell-type-pair composition vectors, needed to score
    # pseudo-pairs against the same columns (factorized null).
    _y_norms = np.sqrt(np.asarray(ctXct_cell.multiply(ctXct_cell)
                                  .sum(axis=1)).ravel())

    # Calculate cosine similarity between genes and cell type pairs
    cosine_sim = cosine_similarity(
        X=lr_adata.X.T,
        Y=ctXct_cell,
        dense_output=False
    )
    
    # Apply regularization to cosine similarity
    genexlambda = cosine_sim.copy()
    genexlambda.data = np.multiply(genexlambda.data, genexlambda.data)
    e_power2_sum = np.array(genexlambda.sum(axis=1)).flatten()
    
    if mu == 1:
        genexlambda.data = genexlambda.data / np.repeat(e_power2_sum, np.diff(genexlambda.indptr))
    else:
        genexlambda.data = genexlambda.data / (
            (1 - mu) * genexlambda.data + mu * np.repeat(e_power2_sum, np.diff(genexlambda.indptr))
        )
    
    genexlambda.data = np.multiply(genexlambda.data, cosine_sim.data)
    
    # Set up storage for results
    if key_added is None:
        key_added = 'cosg'
        
    lr_adata.uns[key_added] = {}
    lr_adata.uns[key_added]['params'] = dict(
        groupby=groupby,
        method='COSG',
        mu=mu,
        min_contact_cells=int(min_contact_cells),
    )
    # cells in direct contact per pair of cell types (rows and columns in
    # the order of the cell types); reported as ``n_contact_cells``
    lr_adata.uns[key_added]['n_contact_cells'] = n_contact

    ### No expression percentage filtering here, as it's already filtered in the ligand/receptor specificity calculation
    # # Get gene expression matrix
    # cellxgene = lr_adata.X.copy()
    
    # # Helper function for counting non-zeros
    # if sp.issparse(cellxgene):
    #     cellxgene.eliminate_zeros()
    #     get_nonzeros = lambda X: X.getnnz(axis=0)
    # else:
    #     get_nonzeros = lambda X: np.count_nonzero(X, axis=0)
    
    # Process each cell type
    rank_stats = None
    order_i = 0
    
    for group_i in ctXct:
        # # Create boolean mask for cells in this group
        # idx_i = group_info == group_i
        # idx_i = idx_i.values  # Convert to numpy array
        
        # Get specificity scores
        if sp.issparse(genexlambda):
            scores = genexlambda[:, order_i].toarray()[:, 0]
        else:
            scores = genexlambda[:, order_i]
        
        # # Filter lowly expressed genes if requested
        # if remove_lowly_expressed:
        #     n_cells_expressed = get_nonzeros(cellxgene[idx_i])
        #     n_cells_i = np.sum(idx_i)
        #     scores[n_cells_expressed < n_cells_i * expressed_pct] = -1
        
        # Select top genes
        global_indices = _select_top_n(scores, lr_adata.n_vars)
        
        # Initialize DataFrame if needed
        if rank_stats is None:
            rank_stats = pd.DataFrame()
        
        # Prepare data for new columns
        columns_data = {
            (group_i, 'names'): lr_adata.var_names.values[global_indices],
            (group_i, 'scores'): scores[global_indices]
        }
        
        # Create and concatenate new data
        new_data = pd.DataFrame(columns_data)
        rank_stats = pd.concat([rank_stats, new_data], axis=1)
        
        order_i = order_i + 1
    
    # Create by-group results if requested
    if return_by_group:
        # Swap levels to ensure attribute comes first, then cell group
        rank_stats_swapped = rank_stats.copy()
        rank_stats_swapped.columns = rank_stats_swapped.columns.swaplevel()
        
        # Create flattened column names
        flattened_columns = [column_delimiter.join(map(str, col)) for col in rank_stats_swapped.columns]
        cosg_results = rank_stats_swapped.copy()
        cosg_results.columns = flattened_columns
        
        lr_adata.uns[key_added]['COSG'] = cosg_results
    
    # Store results in lr_adata
    dtypes = {
        'names': 'O',
        'scores': 'float32',
        'logfoldchanges': 'float32',
    }
    
    rank_stats.columns = rank_stats.columns.swaplevel()
    for col in rank_stats.columns.levels[0]:
        lr_adata.uns[key_added][col] = rank_stats[col].to_records(
            index=False, column_dtypes=dtypes[col]
        )
    
    # Process and return normalized results
    cosg_lr_ctc_raw = cosg.indexByGene(
        lr_adata.uns[key_added]['COSG'],
        column_delimiter=column_delimiter,
    )
    # Equivalent to cosg.iqrLogNormalize(cosg_lr_ctc_raw), but with the
    # fitted per-column IQR kept, so the identical transform (fitted on the
    # real pairs only) can be applied to factorized-null pseudo-pairs.
    from ._background import _iqr_fit, _iqr_apply
    _iqr = _iqr_fit(cosg_lr_ctc_raw)
    cosg_lr_ctc = pd.DataFrame(
        _iqr_apply(cosg_lr_ctc_raw.values, _iqr.values),
        index=cosg_lr_ctc_raw.index, columns=cosg_lr_ctc_raw.columns)

    if return_internals:
        internals = dict(
            raw=cosg_lr_ctc_raw,
            iqr=_iqr,
            ctXct_cell=ctXct_cell,
            ctc_names=list(ctXct),
            y_norms=_y_norms,
            n_contact=n_contact,
        )
        return cosg_lr_ctc, internals
    return cosg_lr_ctc

def _prepare_background_genes(
    adata: ad.AnnData,
    layer: str = None,
    n_nearest_neighbors: int = 30,
    leaf_size: int = 30
) -> pd.DataFrame:
    """
    Pre-calculates a nearest-neighbor graph for all genes based on their
    mean expression and variance.
    """
    print("Preparing background gene set by calculating mean and variance for all genes...")
    if layer is not None and layer in adata.layers:
        expression_matrix = adata.layers[layer]
    else:
        expression_matrix = adata.X

    if not sp.isspmatrix_csr(expression_matrix):
        expression_matrix = expression_matrix.tocsr()

    mean_expression = np.array(expression_matrix.mean(axis=0)).flatten()
    mean_squared_expression = np.array(expression_matrix.power(2).mean(axis=0)).flatten()
    variance_expression = mean_squared_expression - (mean_expression ** 2)
    mean_variance_data = np.array([mean_expression, variance_expression]).T

    print(f"Building KDTree to find {n_nearest_neighbors} nearest neighbors for each gene...")
    kdt = KDTree(mean_variance_data, leaf_size=leaf_size, metric='euclidean')
    _, indices = kdt.query(mean_variance_data, k=n_nearest_neighbors + 1)
    
    neighbor_indices = indices[:, 1:]
    knn_df = pd.DataFrame(neighbor_indices, index=adata.var_names)
    print("Finished preparing background gene set.")
    return knn_df


def _prepare_background_interactions(
    lr_adata: ad.AnnData,
    n_nearest_neighbors: int = 30,
    leaf_size: int = 30
) -> pd.DataFrame:
    """
    Build a background set of similar interactions for permutation testing.
    
    This function creates a reference set for each ligand-receptor (LR) pair by 
    identifying other LR pairs with similar diffused score profiles. Similarity 
    is determined by computing the mean and variance of diffused scores across 
    cells, then finding nearest neighbors in this 2D feature space using a KDTree.
    
    The rationale is that interactions with similar expression patterns across 
    space should serve as appropriate null controls for statistical testing, 
    rather than using completely random interactions.
    
    Parameters
    ----------
    lr_adata : AnnData
        AnnData object with interactions in `.var` and diffused scores in `.X`.
        Rows are cells, columns are LR pairs (e.g., "Tgfb1::Tgfbr1").
    n_nearest_neighbors : int, default=30
        Number of similar interactions to identify for each LR pair. These will
        be used to build the null distribution during permutation testing.
    leaf_size : int, default=30
        Leaf size parameter for the KDTree algorithm. Larger values can speed up
        construction but may slow down queries.
        
    Returns
    -------
    pd.DataFrame
        DataFrame where:
        - Index: interaction names (e.g., 'Tgfb1::Tgfbr1')
        - Columns: [0, 1, ..., n_nearest_neighbors-1]
        - Values: Integer indices corresponding to positions in `lr_adata.var_names`
        
        For each row (interaction), the values represent the indices of its
        n_nearest_neighbors most similar interactions based on diffused score profiles.
    
    Notes
    -----
    The background interactions are used during statistical testing to create a
    more biologically meaningful null distribution. Rather than comparing each
    LR pair to all possible interactions, we compare it to interactions with
    similar spatial expression patterns.
    
    The features used for similarity are:
    - Mean diffused score: Average interaction strength across all cells
    - Variance: Spatial heterogeneity of the interaction
    
    Examples
    --------
    >>> background = _prepare_background_interactions(lr_adata, n_nearest_neighbors=50)
    >>> # For the first interaction, get its control set
    >>> first_interaction = lr_adata.var_names[0]
    >>> control_indices = background.loc[first_interaction].values
    >>> control_names = lr_adata.var_names[control_indices]
    """
    print(f"  - Calculating summary statistics for {lr_adata.n_vars} interactions...")
    
    # Ensure the expression matrix is in CSR format for efficient row operations
    expression_matrix = lr_adata.X
    if not sp.isspmatrix_csr(expression_matrix):
        expression_matrix = expression_matrix.tocsr()
    
    # Compute mean and variance of diffused scores across cells
    # Mean: E[X]
    mean_scores = np.asarray(expression_matrix.mean(axis=0)).flatten()
    
    # Variance: E[X^2] - (E[X])^2
    mean_squared_scores = np.asarray(expression_matrix.power(2).mean(axis=0)).flatten()
    var_scores = mean_squared_scores - (mean_scores ** 2)
    
    # Create feature matrix: each interaction is represented by (mean, variance)
    features = np.column_stack([mean_scores, var_scores])
    
    # Clamp to the number of available interactions: the KDTree query needs
    # k <= n points (k = n_nearest_neighbors + 1, +1 for self). Warn because a
    # smaller background set weakens the permutation null.
    max_neighbors = features.shape[0] - 1
    if n_nearest_neighbors > max_neighbors:
        warnings.warn(
            f"n_neighbors_permutation={n_nearest_neighbors} exceeds the "
            f"number of other interactions ({max_neighbors}); using "
            f"{max_neighbors}. With this few LR pairs the permutation null "
            f"is weak - interpret p-values with caution.",
            UserWarning,
            stacklevel=2,
        )
        n_nearest_neighbors = max_neighbors

    print(f"  - Building KDTree to find {n_nearest_neighbors} nearest neighbors...")

    # Build KDTree for efficient nearest neighbor search
    # We query for n+1 neighbors because the first neighbor is always the point itself
    kdt = KDTree(features, leaf_size=leaf_size, metric='euclidean')
    distances, indices = kdt.query(features, k=n_nearest_neighbors + 1)
    
    # Remove self from neighbors (always at index 0, with distance=0)
    neighbor_indices = indices[:, 1:]
    
    # Create DataFrame with interaction names as index
    background_df = pd.DataFrame(
        neighbor_indices,
        index=lr_adata.var_names,
        columns=range(n_nearest_neighbors)
    )
    
    print(f"  - Background set prepared: {len(background_df)} interactions")
    
    return background_df




def _resolve_min_null_support(min_null_support, background) -> int:
    """``'auto'`` is 2 x n_matched_genes with a background, else 0.

    Below 2k non-zero pseudo-pairs the null's non-zero part can come from a
    single matched gene's row or column of the k x k cross, and a tiny
    observed score beats an otherwise all-zero null: the test then measures
    whether the pair clears the COSG detection gate, not its strength.
    The floor is a property of the null, fixed in advance, so it keeps the
    FDR valid (v0.15.0).
    """
    if isinstance(min_null_support, str):
        if min_null_support != 'auto':
            raise ValueError(
                f"min_null_support must be an int or 'auto', got "
                f"{min_null_support!r}")
        if background is None:
            return 0
        return 2 * int(background.params.get('n_matched_genes', 0))
    value = int(min_null_support)
    if value < 0:
        raise ValueError(f"min_null_support must be >= 0, got {value}")
    return value


def _fdr_family(res: pd.DataFrame, exact_null: bool, min_null_support: int,
                prefilter_fdr: bool, prefilter_threshold: float) -> pd.Series:
    """Rows that enter Benjamini-Hochberg within their sender-receiver pair.

    With the exact matched-gene null the family is defined by the null
    alone: every row whose null has at least ``max(1, min_null_support)``
    non-zero pseudo-pairs. Its p-value counts all valid pseudo-pairs, zeros
    included, so it is valid only if the family does not depend on the
    observed score; a row whose null is identically zero cannot reach
    significance (p = 1) and is left out. Restricting the family to rows
    with a positive score instead (v0.14.1 and earlier) leaves each null
    row's p-value too small by the share of non-zero pseudo-pairs and
    inflates the FDR. ``min_null_support`` is a property of the null, fixed
    in advance, so any value keeps the FDR valid.

    The legacy sampled path keeps ``prefilter_fdr``: there the p-value
    is the conditional one whenever the family is restricted (see
    ``use_conditional_pvalue``).
    """
    p_ok = res['p_value'].notna()
    if exact_null:
        support = res['null_support'] if 'null_support' in res else 0
        return p_ok & (support >= max(1, int(min_null_support)))
    if prefilter_fdr:
        return p_ok & (res['interaction_score'] > prefilter_threshold)
    return p_ok


def _bh_within_pairs(res: pd.DataFrame, family: pd.Series) -> pd.Series:
    """Benjamini-Hochberg within each sender-receiver pair over ``family``.

    Rows outside the family get FDR 1.0. P-values are rounded to six
    decimals first, as LARIS always has, so ties are resolved the same way
    on every platform.
    """
    fdr = pd.Series(1.0, index=res.index)
    sub = res.loc[family, ['sender', 'receiver', 'p_value']]
    if len(sub):
        for _, idx in sub.groupby(['sender', 'receiver'],
                                  observed=True).groups.items():
            p = sub.loc[idx, 'p_value'].round(6)
            fdr.loc[idx] = multipletests(p, method='fdr_bh')[1]
    return fdr

def _calculate_laris_score_by_celltype(
    adata: Optional[ad.AnnData],
    lr_adata: ad.AnnData,
    laris_lr: pd.DataFrame,
    groupby: str = 'CellTypes',
    use_rep_spatial: str = 'X_spatial',
    number_nearest_neighbors: int = 10,
    mu: float = 100,
    sigma: Union[float, str] = 'adaptive',
    expressed_pct: float = 0.1,
    remove_lowly_expressed: bool = True,
    mask_threshold: float = 1e-6,
    calculate_pvalues: bool = True,
    layer: Optional[str] = None,
    n_nearest_neighbors: int = 30,
    n_permutations: int = 1000,
    chunk_size: int = 50000,
    prefilter_fdr: bool = True,
    prefilter_threshold: float = 0.0,
    score_threshold: float = 1e-6,
    spatial_weight: float = 0.0,
    use_conditional_pvalue: Optional[bool] = None,
    rescale: bool = True,
    section_key=None,
    specificity_reference: str = 'lr',
    cytome_source=None,
    background=None,
    mu_gsp: float = 0.25,
    min_null_support: Union[int, str] = 'auto',
    sort_by: str = 'interaction_score',
    min_cells: int = 3,
    abundance_weight: float = 0.0,
    min_contact_cells: int = 3,
) -> pd.DataFrame:
    """
    Calculate cell type-specific LARIS interaction scores with statistical testing.
    
    This is the core function for computing sender-receiver cell type pair interaction
    scores. It integrates multiple sources of information to identify biologically
    meaningful ligand-receptor interactions:
    
    1. **Spatial specificity**: From the runLARIS() output, indicating which LR pairs
       show spatial co-localization patterns
    2. **Cell type specificity**: Expression specificity of ligand and receptor genes
       in different cell types (computed using COSG algorithm)
    3. **Diffused LR scores**: Neighborhood-averaged interaction scores that capture
       local microenvironment effects
    4. **Spatial co-localization**: How frequently sender-receiver cell types are
       found in proximity
    5. **Statistical significance**: Permutation-based p-values and FDR correction
    
    Parameters
    ----------
    adata : AnnData
        Annotated data matrix with gene expression and spatial information.
        Must contain:
        - `.obs[groupby]`: Cell type annotations
        - `.obsm[use_rep_spatial]`: Spatial coordinates
        - `.X` or `.layers[layer]`: Gene expression data
        
    lr_adata : AnnData
        AnnData object containing LR interaction scores from prepareLRInteraction().
        Must have the same cells as `adata`.
        
    laris_lr : pd.DataFrame
        DataFrame of spatially-specific LR pairs from runLARIS(). Must contain:
        - 'ligand': Ligand gene names
        - 'receptor': Receptor gene names
        - 'score': LARIS spatial specificity scores
        
    groupby : str, default='CellTypes'
        Column name in `adata.obs` that defines cell type groups.
        
    use_rep_spatial : str, default='X_spatial'
        Key in `adata.obsm` containing spatial coordinates (n_cells × 2 or 3).
        
    number_nearest_neighbors : int, default=10
        Number of spatial neighbors to consider for neighborhood analysis.
        Larger values capture broader spatial contexts.
        
    mu : float, default=100
        Regularization parameter for COSG specificity calculation.
        Higher values increase penalty for broadly expressed genes.
        
    expressed_pct : float, default=0.1
        Detection gate: a gene's cell type specificity is set to 0 in a cell
        type where fewer than ``max(expressed_pct * n_cells, min_cells)`` of
        the type's cells express it.
        
    remove_lowly_expressed : bool, default=True
        Whether to apply the detection gate. It is applied after the
        specificity unit is fitted (v0.16.2), so it never rescales the
        entries it keeps.
        
    mask_threshold : float, default=1e-6
        Not used.
        
    calculate_pvalues : bool, default=True
        Whether to perform permutation testing for statistical significance.
        If False, only interaction scores are computed (much faster).
        
    layer : str, optional
        Not used: cell type specificity is computed from ``adata.X``.
        
    n_nearest_neighbors : int, default=30
        Number of similar interactions to use as background for permutation testing.
        These are selected based on similarity of diffused score profiles.
        
    n_permutations : int, default=1000
        Legacy resampled-pair null only; ignored when ``background`` is
        given, where the null is enumerated exactly and the floor is
        1/(n_matched_genes**2 + 1). More permutations give more precise
        p-values but take longer. Common values: 1000-10000.
        P-values have a floor of 1/(n_permutations+1), and BH within a
        sender-receiver group of m tests raises the smallest attainable FDR
        to (m/k)/(n_permutations+1), where k is the number of interactions
        reaching that floor. The default is ample when a group has several
        significant interactions; raise it when an isolated interaction in a
        large group must clear a strict threshold (n_permutations >= 20*m for
        FDR < 0.05, 100*m for FDR < 0.01). A warning fires when the bound for
        an isolated hit exceeds 0.05.
        
    chunk_size : int, default=50000
        Number of interactions to process simultaneously during permutation testing.
        Larger values are faster but use more memory.
        
    prefilter_fdr : bool, default=True
        If True, only interactions with scores > prefilter_threshold are tested.
        Others are assigned FDR p-value = 1.0. This reduces multiple testing burden
        and focuses power on high-scoring interactions.
        
    prefilter_threshold : float, default=0.0
        Minimum interaction score for FDR testing (if prefilter_fdr=True).
        
    score_threshold : float, default=1e-6
        Numerical precision threshold. Scores below this are set to exactly 0.0
        to avoid floating-point artifacts in p-value calculations.
        
    spatial_weight : float, default=0.0
        Exponent applied to the spatial specificity score before it
        multiplies the cell-type interaction score:
        ``interaction_score *= max(delta, 0) ** spatial_weight``. Despite
        the name it is a power, not a multiplicative weight.
        - 0: Ignore spatial specificity (all factors = 1)
        - 1: Linear influence
        - >1: Stronger emphasis on spatially specific LR pairs
        - <1: Weaker emphasis
        Negative delta is clamped to 0 first, so a pair whose spatial
        pattern is no stronger than the random background contributes
        nothing rather than a NaN (fractional exponent) or a sign flip
        (even exponent).
        
    use_conditional_pvalue : bool, default=False
        Use conditional p-value calculation for zero-inflated data. Recommended
        for sparse datasets. When True:
        - Interactions with score=0 get p-value=1.0
        - Non-zero scores are compared only to non-zero background scores
        This prevents artificially significant p-values from sparse null distributions.
        
    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with one row per sender-receiver-LR combination.
        Columns:
        - 'sender': Cell type sending the ligand
        - 'receiver': Cell type receiving the signal  
        - 'ligand': Ligand gene name
        - 'receptor': Receptor gene name
        - 'interaction_name': Format "ligand::receptor"
        - 'interaction_score': Integrated LARIS score (higher = stronger interaction)
        - 'p_value': Raw p-value from permutation test (if calculate_pvalues=True)
        - 'p_value_fdr': Benjamini-Hochberg FDR-corrected p-value per cell type pair
        - 'nlog10_p_value_fdr': -log10(p_value_fdr) for visualization
        
        Sorted by interaction_score (descending); with sort_by='p_value',
        by p_value (ascending), ties by interaction_score (descending).
    
    Examples
    --------
    >>> # Basic usage with default parameters
    >>> results = _calculate_laris_score_by_celltype(
    ...     adata=adata,
    ...     lr_adata=lr_adata,
    ...     laris_lr=laris_lr
    ... )
    
    >>> # Fast mode without p-values
    >>> results = _calculate_laris_score_by_celltype(
    ...     adata=adata,
    ...     lr_adata=lr_adata, 
    ...     laris_lr=laris_lr,
    ...     calculate_pvalues=False
    ... )
    
    >>> # Conservative testing for sparse data
    >>> results = _calculate_laris_score_by_celltype(
    ...     adata=adata,
    ...     lr_adata=lr_adata,
    ...     laris_lr=laris_lr,
    ...     use_conditional_pvalue=True,
    ...     n_permutations=5000
    ... )
    
    >>> # Emphasize spatial specificity
    >>> results = _calculate_laris_score_by_celltype(
    ...     adata=adata,
    ...     lr_adata=lr_adata,
    ...     laris_lr=laris_lr,
    ...     spatial_weight=2.0
    ... )
    
    See Also
    --------
    runLARIS : Identifies spatially-specific LR pairs (upstream of this function)
    prepareLRInteraction : Computes diffused LR scores (upstream of this function)
    """
    
    # =========================================================================
    # STEP 1: Calculate Cell Type Specificity Scores
    # =========================================================================
    print("\n" + "="*70)
    print("LARIS CELL TYPE ANALYSIS")
    print("="*70)
    print("\n--- Step 1: Calculating ligand and receptor cell type specificity ---")
    
    _extra_genes = None
    if background is not None:
        _extra_genes = background.gene_index
    gene_by_group_cosg = _calculate_ligand_receptor_specificity(
        adata,
        laris_lr,
        groupby=groupby,
        mu=mu,
        expressed_pct=expressed_pct,
        remove_lowly_expressed=remove_lowly_expressed,
        mask_threshold=mask_threshold,
        cytome_source=cytome_source,
        specificity_reference=specificity_reference,
        extra_genes=_extra_genes,
        min_cells=min_cells,
    )
    
    print(f"  ✓ Computed specificity for {gene_by_group_cosg.shape[0]} genes "
          f"across {gene_by_group_cosg.shape[1]} cell types")
    
    # =========================================================================
    # STEP 2: Calculate Diffused LR-score Distribution
    # =========================================================================
    # The share of each cell type's cells with a non-zero LR score (the
    # abundance term of the score up to v0.16.2). It enters the score only
    # with ``abundance_weight != 0`` (v0.17.0), so it is computed only then.
    _check_exponent('abundance_weight', abundance_weight)
    _check_exponent('spatial_weight', spatial_weight)
    if abundance_weight != 0:
        print("\n--- Step 2: Calculating diffused LR-score distribution ---")

        # Create binary version of lr_adata for presence/absence calculation
        lr_adata_percentage = lr_adata.copy()
        lr_adata_percentage.X = sp.csr_matrix(lr_adata_percentage.X)
        lr_adata_percentage.X.data = np.ones_like(lr_adata_percentage.X.data)

        # Compute average expression per cell type
        avg_gene_expr_lr = _compute_avg_expression(
            lr_adata_percentage,
            groupby=groupby,
            warn=False
        ).T
        del lr_adata_percentage

        # Ensure column order matches cell type order
        avg_gene_expr_lr = avg_gene_expr_lr.loc[:, gene_by_group_cosg.columns]

        print(f"  ✓ Computed diffused scores for {avg_gene_expr_lr.shape[0]} interactions")
    else:
        avg_gene_expr_lr = None
        print("\n--- Step 2: abundance term not used (abundance_weight=0) ---")

    # =========================================================================
    # STEP 3: Compute Interaction Scores for All Sender-Receiver Pairs
    # =========================================================================
    print(f"\n--- Step 3: Computing interaction scores (spatial_weight={spatial_weight}, "
          f"abundance_weight={abundance_weight}) ---")
    
    results = []
    n_processed = 0
    n_skipped = 0
    
    # Iterate over each LR pair in laris_lr
    for idx, row in laris_lr.iterrows():
        ligand = row['ligand']
        receptor = row['receptor']
        spatial_score = row['score']
        interaction_name = f"{ligand}::{receptor}"

        # Skip if ligand or receptor not in cell type specificity data
        if ligand not in gene_by_group_cosg.index or receptor not in gene_by_group_cosg.index:
            n_skipped += 1
            continue

        # Get cell type specificity scores
        ligand_scores = gene_by_group_cosg.loc[ligand, :]
        receptor_scores = gene_by_group_cosg.loc[receptor, :]
        
        # Get diffused LR scores per cell type (abundance term, if used)
        if avg_gene_expr_lr is not None:
            lr_by_group_cosg_i = avg_gene_expr_lr.loc[interaction_name]
        
        # Apply spatial weight transformation. The spatial specificity score
        # (delta) can be negative; clamp at 0 before powering, because
        # np.power(negative, w) is NaN for fractional w and positive for even
        # w (a sign flip that would rank an anti-correlated pair as
        # interacting). A non-positive spatial specificity should remove the
        # interaction, not flip its sign.
        if spatial_weight == 0:
            spatial_factor = 1.0
        else:
            spatial_factor = np.power(max(spatial_score, 0.0), spatial_weight)
        
        # Create interaction matrix: outer product of ligand and receptor specificity
        interaction_matrix = np.outer(ligand_scores, receptor_scores) * spatial_factor
        
        interaction_df = pd.DataFrame(
            interaction_matrix,
            index=gene_by_group_cosg.columns,
            columns=gene_by_group_cosg.columns
        )
        
        # Incorporate diffused LR scores (sender × receiver outer product):
        # the abundance term, used only with abundance_weight != 0. With
        # abundance_weight=1 the arithmetic is that of v0.16.2, bit for bit.
        if avg_gene_expr_lr is not None:
            _share = np.outer(lr_by_group_cosg_i, lr_by_group_cosg_i)
            if abundance_weight != 1:
                _share = np.power(_share, abundance_weight)
            lr_interaction_df = pd.DataFrame(
                _share,
                index=gene_by_group_cosg.columns,
                columns=gene_by_group_cosg.columns
            )

            # Multiply the two components
            interaction_df = lr_interaction_df.multiply(interaction_df)
        
        # Convert to long format
        interaction_df = interaction_df.reset_index().melt(
            id_vars='index',
            var_name='receiver',
            value_name='interaction_score'
        )
        interaction_df.rename(columns={'index': 'sender'}, inplace=True)
        interaction_df['ligand'] = ligand
        interaction_df['receptor'] = receptor
        interaction_df['interaction_name'] = interaction_name
        
        results.append(interaction_df)
        n_processed += 1

    print(f"  ✓ Processed {n_processed} interactions")
    if n_skipped > 0:
        print(f"  ⚠ Skipped {n_skipped} interactions (genes not found)")

    # Concatenate all results
    if results:
        res_laris = pd.concat(results, ignore_index=True)
    else:
        print("  ✗ No valid interactions found!")
        return pd.DataFrame(
            columns=['sender', 'receiver', 'ligand', 'receptor', 
                    'interaction_name', 'interaction_score']
        )

    res_laris = res_laris.sort_values(by='interaction_score', ascending=False)
    res_laris.reset_index(drop=True, inplace=True)
    
    # =========================================================================
    # STEP 3.5: Rescale Scores
    # =========================================================================
    # The scale factor is dataset-dependent (it pins the top-100 mean score to
    # 0.1), so it is recorded in lr_adata.uns and res_laris.attrs to allow
    # putting separate runs back on a common scale. Pass rescale=False to keep
    # raw interaction scores.
    scale_factor = 1.0
    if rescale:
        print("\n--- Step 3.5: Rescaling interaction scores ---")

        if not res_laris.empty:
            n_for_scaling = min(100, len(res_laris))
            top_scores_mean = res_laris['interaction_score'].head(n_for_scaling).mean()

            if top_scores_mean > 0:
                scale_factor = 0.1 / top_scores_mean
                print(f"  - Scaling factor: {scale_factor:.6f} (based on top {n_for_scaling} scores)")
                res_laris['interaction_score'] *= scale_factor
            else:
                print("  ⚠ Skipping rescaling: Mean of top scores is 0")
        else:
            print("  ⚠ Skipping rescaling: No interaction scores")
    else:
        print("\n--- Step 3.5: Rescaling disabled (rescale=False) ---")
    lr_adata.uns['laris_scale_factor'] = float(scale_factor)
    
    # =========================================================================
    # STEP 4: Incorporate Spatial Cell Type Neighborhood Information
    # =========================================================================
    print("\n--- Step 4: Incorporating spatial cell type co-localization ---")
    
    # Only obs[groupby], obsm[use_rep_spatial] and n_obs are read here, and
    # lr_adata carries all three - so this step works with the expression
    # object left on disk (streaming COSG passes adata=None).
    _ctc_internals = None
    cosg_lr_ctc = _calculate_specificity_in_spatial_neighborhood(
        adata if adata is not None else lr_adata,
        lr_adata,
        return_internals=(background is not None),
        section_key=section_key,
        groupby=groupby,
        use_rep_spatial=use_rep_spatial,
        number_nearest_neighbors=number_nearest_neighbors,
        mu=mu,
        sigma=sigma,
        return_by_group=True,
        key_added='cosg_lr',
        column_delimiter='@@',
        min_contact_cells=min_contact_cells,
    )
    _n_contact = lr_adata.uns['cosg_lr']['n_contact_cells'].to_numpy()
    _n_pairs_ct = _n_contact.shape[0] * (_n_contact.shape[0] + 1) // 2
    _n_without = int((np.triu(_n_contact < min_contact_cells)).sum()) \
        if min_contact_cells > 0 else 0
    print(f"  - Direct-contact rule (min_contact_cells={min_contact_cells}): "
          f"{_n_without} of {_n_pairs_ct} pairs of cell types (a cell type "
          f"with itself included) have too few touching cells and score 0")
    
    if background is not None:
        cosg_lr_ctc, _ctc_internals = cosg_lr_ctc
    print(f"  ✓ Calculated co-localization for {cosg_lr_ctc.shape[0]} interactions "
          f"and {cosg_lr_ctc.shape[1]} sender-receiver pairs")

    if not res_laris.empty:
        ctc_cosg_scores = []
        for row in res_laris.itertuples():
            ctc_i = f"{row.sender}::{row.receiver}"
            lr_i = row.interaction_name
            ctc_cosg_score_i = cosg_lr_ctc.loc[lr_i, ctc_i]
            ctc_cosg_scores.append(ctc_cosg_score_i)

        res_laris['interaction_score'] *= ctc_cosg_scores
        res_laris = res_laris.sort_values('interaction_score', ascending=False, ignore_index=True)
        print(f"  ✓ Applied co-localization weights")
    
    # =========================================================================
    # STEP 4.5: Clean Up Numerical Precision Issues
    # =========================================================================
    print(f"\n--- Step 4.5: Cleaning up numerical precision (threshold={score_threshold}) ---")
    
    res_laris['interaction_score'] = res_laris['interaction_score'].astype(np.float64)
    
    n_below_threshold = (res_laris['interaction_score'] < score_threshold).sum()
    n_exact_zero = (res_laris['interaction_score'] == 0.0).sum()
    
    print(f"  - Before: {n_below_threshold:,} scores < threshold, "
          f"{n_exact_zero:,} exactly zero")
    
    # Set very small values to exactly 0.0
    res_laris.loc[res_laris['interaction_score'] < score_threshold, 'interaction_score'] = 0.0
    
    n_zero_after = (res_laris['interaction_score'] == 0.0).sum()
    print(f"  - After: {n_zero_after:,} scores set to exactly 0.0")

    # The cells behind every row (v0.17.0); none of these columns enters the score
    res_laris = _support_columns(res_laris, adata, cytome_source, lr_adata,
                                 groupby, gene_by_group_cosg.columns)
    
    # =========================================================================
    # STEP 5: Statistical Significance Testing (Optional)
    # =========================================================================
    min_null_support = _resolve_min_null_support(
        min_null_support,
        background if calculate_pvalues else None)
    if calculate_pvalues and background is not None:
        from . import _background as _bg_mod
        print("\n" + "="*70)
        print("STATISTICAL SIGNIFICANCE TESTING (factorized matched-gene null)")
        print("="*70)
        k_side = background.params.get('n_matched_genes', 0)
        print(f"  - Support per pair: up to {k_side}x{k_side} = {k_side**2:,} "
              f"pseudo-pairs (exact floor {1.0/(k_side**2+1):.2e})")
        print(f"  - Tested: interactions whose null has at least "
              f"{max(1, min_null_support):,} non-zero pseudo-pairs; "
              f"Benjamini-Hochberg within each sender-receiver pair")
        _pv = _bg_mod.compute_factorized_pvalues(
            res_laris,
            background,
            laris_lr,
            spec_ext=gene_by_group_cosg,
            group_labels=np.asarray(lr_adata.obs[groupby]),
            groups_order=list(gene_by_group_cosg.columns),
            ctc_internals=_ctc_internals,
            scale_factor=scale_factor,
            spatial_weight=spatial_weight,
            mu_gsp=mu_gsp,
            mu_celltype=mu,
            min_null_support=min_null_support,
            score_threshold=score_threshold,
            abundance_weight=abundance_weight,
        )
        res_laris['p_value'] = _pv['p_value']
        # Pairs with a gene whose matched set is truncated (the few most
        # and least abundant genes): the set still straddles the gene, so
        # the pair stays in the FDR family; the flag is reported.
        if background.params.get('truncation') != 'symmetric':
            warnings.warn(
                "This background was built before the v0.15.0 edge repair: "
                "genes at the edge of the candidate pool got matched sets "
                "backfilled from one side, which biases their pairs' nulls. "
                "Rebuild it with prepareLRBackground.",
                UserWarning, stacklevel=2)
        _edge = getattr(background, 'edge_genes', None) or frozenset()
        res_laris['edge_limited'] = (res_laris['ligand'].isin(_edge)
                                     | res_laris['receptor'].isin(_edge))
        _mfb = background.match_frac_below
        if _mfb:
            # worst of the two genes: 1.0 means every matched gene is
            # weaker than the real one, so the pair's null is
            # systematically easy and its p-value overstates
            res_laris['null_matchability'] = np.maximum(
                res_laris['ligand'].map(_mfb).astype(float),
                res_laris['receptor'].map(_mfb).astype(float))
            _sat = ((res_laris['null_matchability'] >= 0.99)
                    & (res_laris['p_value'] < 0.05))
            if _sat.any():
                _genes = sorted(set(res_laris.loc[_sat, 'ligand']) |
                                set(res_laris.loc[_sat, 'receptor']))
                warnings.warn(
                    f"{int(_sat.sum()):,} interactions with p < 0.05 involve "
                    "a gene whose matched set lies entirely below it "
                    "(null_matchability >= 0.99) - their nulls are "
                    "systematically weak and the p-values overstate. "
                    f"Genes involved include {_genes[:6]}. If the pool "
                    "augmentation was disabled, re-run prepareLRBackground "
                    "with augment_pool=True; under the default balanced "
                    "matching such genes get a smaller matched set that "
                    "straddles them (edge_limited).",
                    UserWarning, stacklevel=2)
        # the null's effective support: how many of the k*k pseudo-pairs
        # actually scored above zero. A row whose support is mostly zeros
        # cannot resolve the p-value it reports - see the column's use in
        # tutorial 07.
        res_laris['null_support'] = _pv['null_support']
        # each row's own support: k**2 minus the database pairs inside its
        # block, smaller for a gene with a truncated matched set
        res_laris['null_size'] = _pv['null_size']
        # descriptive: the observed pair's rank among its ligand's matched
        # genes paired with the observed receptor, and vice versa
        res_laris['ligand_rank'] = _pv['ligand_rank']
        res_laris['receptor_rank'] = _pv['receptor_rank']
        _ns = res_laris['null_support']
        print(f"  - Effective null support: median {int(_ns.median()):,} "
              f"of {k_side ** 2:,}; "
              f"{int((_ns < 100).sum()):,} rows below 100")
        n_permutations = k_side ** 2   # drives the FDR floor accounting below
        _run_sampled_permutations = False
    elif calculate_pvalues:
        _run_sampled_permutations = True
    else:
        _run_sampled_permutations = False

    if _run_sampled_permutations:
        # A BH family restricted to non-zero scores needs a p-value that
        # conditions on the score being non-zero; the unconditional one
        # counts the zeros of the null and is too small on exactly the rows
        # the filter keeps (v0.15.0).
        if use_conditional_pvalue is None:
            use_conditional_pvalue = bool(prefilter_fdr)
        elif prefilter_fdr and not use_conditional_pvalue:
            warnings.warn(
                "prefilter_fdr=True restricts the FDR to non-zero scores, "
                "which is only valid with a p-value that conditions on the "
                "score being non-zero; using use_conditional_pvalue=True. "
                "Pass prefilter_fdr=False to adjust the unconditional "
                "p-values over every interaction instead.",
                UserWarning, stacklevel=2)
            use_conditional_pvalue = True
        print("\n" + "="*70)
        print("STATISTICAL SIGNIFICANCE TESTING")
        print("="*70)

        # Step 5.1: Prepare Background Interactions
        print("\n--- Step 5.1: Preparing background interaction sets ---")
        
        all_interaction_names = lr_adata.var_names.values
        
        background_interactions = _prepare_background_interactions(
            lr_adata, 
            n_nearest_neighbors=n_nearest_neighbors
        )
        
        # Step 5.2: Calculate P-values via Permutation Testing
        print(f"\n--- Step 5.2: Calculating p-values ({n_permutations:,} permutations) ---")
        print(f"  - Method: {'Conditional' if use_conditional_pvalue else 'Standard'}")
        print(f"  - Chunk size: {chunk_size:,}")
        
        p_values_list = []
        grouped_interactions = res_laris.groupby(['sender', 'receiver'])
        
        n_cell_type_pairs = len(grouped_interactions)
        print(f"  - Testing {n_cell_type_pairs} sender-receiver pairs")

        for (sender, receiver), group_df in tqdm(
            grouped_interactions, 
            total=n_cell_type_pairs,
            desc="  Processing pairs"
        ):
            # Create score lookup for this cell type pair.
            # Key is the full "ligand::receptor" interaction_name string to avoid
            # collisions when multiple rows share the same (ligand, receptor) pair.
            score_lookup = {
                row.interaction_name: row.interaction_score
                for row in group_df.itertuples()
            }

            # Same lookup, aligned to `all_interaction_names` so the null draw
            # can index it directly. The background is drawn as integer indices
            # into that array, so resolving each draw through the dict by name
            # meant one Python-level lookup per (row x permutation) - hundreds
            # of millions of them on a real dataset, and the dominant cost of
            # the whole permutation step. Building the vector once per group is
            # O(n_pairs) and lets NumPy do the rest.
            group_score_vector = np.fromiter(
                (score_lookup.get(name, 0.0) for name in all_interaction_names),
                dtype=np.float64,
                count=len(all_interaction_names),
            )
            
            # Process in chunks to manage memory
            for i in range(0, len(group_df), chunk_size):
                chunk_df = group_df.iloc[i:i + chunk_size]
                n_in_chunk = len(chunk_df)

                # Get observed data
                interaction_names = chunk_df['interaction_name'].values
                observed_scores = chunk_df['interaction_score'].values
                
                # Sample background interactions
                control_interaction_indices = background_interactions.loc[interaction_names].values
                
                rand_indices = np.random.randint(
                    0, control_interaction_indices.shape[1],
                    size=(n_in_chunk, n_permutations)
                )
                
                row_idx = np.arange(n_in_chunk)[:, np.newaxis]
                control_indices = control_interaction_indices[row_idx, rand_indices]
                
                # Scores for the drawn background interactions. Indexing the
                # per-group score vector is equivalent to resolving
                # all_interaction_names[control_indices] through score_lookup,
                # and gives bit-identical values.
                null_distribution = group_score_vector[control_indices]
                
                # Calculate p-values
                if use_conditional_pvalue:
                    # Conditional p-value for zero-inflated data
                    p_values_chunk = np.ones(n_in_chunk, dtype=np.float64)
                    non_zero_obs_mask = observed_scores > 0.0
                    
                    if np.any(non_zero_obs_mask):
                        obs_to_test = observed_scores[non_zero_obs_mask]
                        null_to_test = null_distribution[non_zero_obs_mask, :]
                        
                        null_non_zero_mask = null_to_test > 0.0
                        n_null_nonzero = np.sum(null_non_zero_mask, axis=1)
                        
                        is_greater_all = null_to_test >= obs_to_test[:, np.newaxis]
                        is_greater_and_nonzero = is_greater_all & null_non_zero_mask
                        n_numerator = np.sum(is_greater_and_nonzero, axis=1)
                        
                        p_values_calculated = (n_numerator + 1) / (n_null_nonzero + 1)
                        p_values_chunk[non_zero_obs_mask] = p_values_calculated
                else:
                    # Standard p-value calculation
                    is_greater = null_distribution >= observed_scores[:, np.newaxis]
                    p_values_chunk = (np.sum(is_greater, axis=1) + 1) / (n_permutations + 1)
                
                p_values_list.append(pd.Series(p_values_chunk, index=chunk_df.index))

        if p_values_list:
            res_laris['p_value'] = pd.concat(p_values_list)
        else:
            res_laris['p_value'] = np.nan
        
        print(f"  ✓ Calculated p-values for {len(res_laris):,} interaction combinations")

    # FDR correction applies to whichever p-value path ran above (sampled
    # permutations or the factorized matched-gene null); n_permutations is
    # the effective support size for the floor accounting either way.
    if calculate_pvalues:
        # Step 5.3: FDR Correction
        print("\n--- Step 5.3: Applying FDR correction (Benjamini-Hochberg) ---")
        family = _fdr_family(res_laris, background is not None,
                             min_null_support, prefilter_fdr,
                             prefilter_threshold)
        res_laris['p_value_fdr'] = _bh_within_pairs(res_laris, family)
        n_interactions_tested = int(family.sum())
        n_interactions_filtered = int(len(res_laris) - n_interactions_tested)
        _fam_sizes = family.groupby(
            [res_laris['sender'], res_laris['receiver']], observed=True).sum()
        _fam_sizes = _fam_sizes[_fam_sizes > 0]
        n_pairs_corrected = int(len(_fam_sizes))
        n_groups_fdr_floor_above_005 = int(
            (_fam_sizes / (n_permutations + 1) > 0.05).sum())

        # Clean up FDR values. Direct assignment instead of chained
        # .fillna(inplace=True), which stops working in pandas 3.0
        # (chained assignment on a Series view).
        res_laris['p_value_fdr'] = res_laris['p_value_fdr'].clip(upper=1.0)
        res_laris['p_value_fdr'] = res_laris['p_value_fdr'].fillna(1.0)

        # Calculate -log10(FDR) for visualization
        res_laris['nlog10_p_value_fdr'] = -np.log10(res_laris['p_value_fdr'] + 1e-10)
        res_laris['nlog10_p_value_fdr'] = res_laris['nlog10_p_value_fdr'].clip(lower=0)

        # Breadth: the fraction of tested sender-receiver combinations in
        # which this pair is called at FDR < 0.05. Genuine cell-type-
        # specific results are narrow (measured medians 1-2% across four
        # datasets); a pair called across much of the grid (> ~0.25)
        # carries no cell-type information - typically a tissue-ubiquitous
        # pair - however real its expression is.
        _n_combos = res_laris[['sender', 'receiver']].drop_duplicates().shape[0]
        if _n_combos:
            _called = (res_laris['p_value_fdr'] < 0.05)
            res_laris['pair_breadth'] = (
                _called.groupby(res_laris['interaction_name'])
                .transform('sum') / _n_combos)

        print(f"  ✓ Corrected {n_pairs_corrected} sender-receiver pairs")

        # Both nulls have a floor: 1/(n_permutations+1) when sampled,
        # 1/(n_matched_genes**2+1) when enumerated against a background.
        # Within-group BH scales that floor by m/k, where m is the size of
        # the group's family and k the number of its tests reaching the
        # floor, so the smallest achievable FDR in the group is
        # (m/k)/(support+1). The binding case is an isolated hit (k=1),
        # giving m/(support+1); warn when that exceeds 0.05, i.e. when a
        # single strong interaction could not clear FDR < 0.05 for purely
        # numerical reasons.
        if n_groups_fdr_floor_above_005 > 0:
            # The arithmetic is identical for both nulls, but the knob is
            # not: with a background the support is the enumerated
            # n_matched_genes**2 and n_permutations does nothing, so
            # naming it here would send the user to a no-op.
            if background is not None:
                _k = background.params.get('n_matched_genes', 0)
                _advice = (
                    f"the exact floor is 1/(n_matched_genes**2 + 1) = "
                    f"1/{_k ** 2 + 1:,} with n_matched_genes={_k}. To make "
                    f"an isolated hit attainable, raise n_matched_genes in "
                    f"prepareLRBackground so that n_matched_genes**2 >= 20*m "
                    f"for FDR < 0.05, 100*m for FDR < 0.01 and 1000*m for "
                    f"FDR < 0.001 (n_permutations does not affect this null, "
                    f"which is enumerated exactly)")
            else:
                _advice = (
                    f"the sampling floor is 1/(n_permutations+1) with "
                    f"n_permutations={n_permutations}. To make an isolated "
                    f"hit attainable, use n_permutations >= 20*m for "
                    f"FDR < 0.05, 100*m for FDR < 0.01 and 1000*m for "
                    f"FDR < 0.001")
            warnings.warn(
                f"{n_groups_fdr_floor_above_005} of {n_pairs_corrected} "
                f"sender-receiver groups have a minimum achievable FDR above "
                f"0.05 (the smallest possible FDR in a group of m tests "
                f"where k of them reach the floor is (m/k)/(support+1), and "
                f"this bound is for an isolated hit, k=1). Groups with "
                f"several genuinely significant interactions are unaffected. "
                f"Here {_advice}.",
                UserWarning,
                stacklevel=2,
            )
        print(f"  - Interactions tested: {n_interactions_tested:,}")
        print(f"  - Interactions not tested (null support below the floor): "
              f"{n_interactions_filtered:,}")
        
        # Report significant interactions
        n_sig_05 = (res_laris['p_value_fdr'] < 0.05).sum()
        n_sig_01 = (res_laris['p_value_fdr'] < 0.01).sum()
        n_sig_10 = (res_laris['p_value_fdr'] < 0.10).sum()
        print(f"\n  Significant interactions:")
        print(f"  - FDR < 0.01: {n_sig_01:,} ({100*n_sig_01/len(res_laris):.2f}%)")
        print(f"  - FDR < 0.05: {n_sig_05:,} ({100*n_sig_05/len(res_laris):.2f}%)")
        print(f"  - FDR < 0.10: {n_sig_10:,} ({100*n_sig_10/len(res_laris):.2f}%)")

        # Order (changes no value). Default: the score, descending, as in
        # earlier versions and as the simulation benchmark ranks. With
        # sort_by='p_value': most significant first, the score among ties
        # (the exact null's floor ties the strongest rows).
        if sort_by == 'p_value':
            res_laris = res_laris.sort_values(
                ['p_value', 'interaction_score'], ascending=[True, False],
                kind='mergesort', na_position='last', ignore_index=True)
        else:
            res_laris = res_laris.sort_values(
                'interaction_score', ascending=False, kind='mergesort',
                ignore_index=True)

        print("\n" + "="*70)
        print("STATISTICAL TESTING COMPLETE")
        print("="*70)
    else:
        # No p-value calculation
        res_laris['p_value'] = np.nan
        res_laris['p_value_fdr'] = np.nan
        res_laris['nlog10_p_value_fdr'] = np.nan

    print("\n" + "="*70)
    print("LARIS CELL TYPE ANALYSIS COMPLETE")
    print("="*70)
    print(f"\nFinal results: {len(res_laris):,} sender-receiver-LR combinations")
    print(f"Score range: [{res_laris['interaction_score'].min():.6f}, "
          f"{res_laris['interaction_score'].max():.6f}]")

    # Rank within the row's class (v0.17.0): rows between two cell types and
    # rows of a cell type with itself are ranked apart. A cell type is always
    # its own neighbour, so the co-localization term says little for the
    # second class, and mixing the two rankings hides how many of the top
    # rows are of that kind.
    res_laris['rank_in_class'] = _rank_in_class(res_laris)

    # Set attrs at the end: intermediate DataFrame operations do not reliably
    # propagate .attrs. The factor is also stored in lr_adata.uns above.
    res_laris.attrs['laris_scale_factor'] = float(scale_factor)
    res_laris.attrs['laris_score'] = dict(
        spatial_weight=float(spatial_weight),
        abundance_weight=float(abundance_weight),
        min_contact_cells=int(min_contact_cells))

    return res_laris

# Define public API for utility functions (advanced users)
__all__ = [
    '_rowwise_cosine_similarity',
    '_select_top_n',
    '_calculate_laris_score_by_celltype',
    '_calculate_specificity_in_spatial_neighborhood',
]
