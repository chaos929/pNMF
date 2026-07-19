from collections.abc import Sequence
from typing import List, Tuple
import numpy as np

from model.nndsvda import NNDSVDA
from model.multi_scale_topology_graphs import (
    AdjacencyMatrixSequence,
    DegreeMatrixSequence,
    construct_multi_scale_adjacencies,
)
from model.gnmf import GNMF


def initialize(
    X: np.ndarray,
    lambda_1: float,
    dataname: str
) -> Tuple[
    List[np.ndarray],
    List[np.ndarray],
    Sequence[np.ndarray],
    Sequence[np.ndarray],
    List[np.ndarray],
    List[float],
]:
    """
    Initialize matrices W and H using NNDSVDA, then refine them with GNMF
    across multiple scales of topology graphs.

    Parameters
    ----------
    X : np.ndarray, shape (M, N)
        Input data matrix where M is the number of features and N is the number of samples.
    lambda_1 : float
        Regularization parameter for the GNMF model.
    dataname : str
        Dataset name, used to determine the number of components in NNDSVDA.

    Returns
    -------
    W_matrices : list of np.ndarray
        List of refined basis matrices W across different scales.
    H_matrices : list of np.ndarray
        List of refined coefficient matrices H across different scales.
    A : sequence of np.ndarray
        Lazily reconstructed adjacency matrices for each scale.
    D : sequence of np.ndarray
        Lazily reconstructed degree matrices for each scale.
    L : list of np.ndarray
        List of Laplacian matrices for each scale.
    RG_loss : list of float
        List of reconstruction + geometric regularization losses for each scale.
    """

    # -----------------------------
    # 1. Initialize W and H using NNDSVDA
    # -----------------------------
    W, H = NNDSVDA(X, dataname)

    # -----------------------------
    # 2. Construct multi-scale topology graphs
    # -----------------------------
    # Retain adjacencies only until their GNMF initialization has completed.
    # Degree matrices are represented by their diagonals, and each adjacency is
    # replaced by its Laplacian as the loop progresses.
    A, degree_vectors = construct_multi_scale_adjacencies(X)
    L: List[np.ndarray] = []

    # -----------------------------
    # 3. Initialize lists to store W, H, and losses for each scale
    # -----------------------------
    W_matrices: List[np.ndarray] = []
    H_matrices: List[np.ndarray] = []
    RG_loss: List[float] = []

    n_scales = len(A)

    # -----------------------------
    # 4. Iterate over each scale and refine W and H using GNMF
    # -----------------------------
    for t in range(n_scales):
        L_t = np.diag(degree_vectors[t]) - A[t]

        # Initialize GNMF model for current scale
        gnmf_model = GNMF(n_components=W.shape[1], l=lambda_1)

        # Fit GNMF and update W, H
        W, H, rg_loss = gnmf_model.fit_transform(
            X,
            W,
            H,
            A[t],
            degree_vectors[t],
            L_t,
        )

        # Store results for this scale
        W_matrices.append(W)
        H_matrices.append(H)
        RG_loss.append(rg_loss)
        L.append(L_t)

        # The outer pNMF stage only needs D and L. Release this dense A as soon
        # as GNMF has finished with the scale to keep peak memory bounded.
        A[t] = None

    # Reverse lists to have the finest scale first
    degree_vectors = degree_vectors[::-1]
    L = L[::-1]
    A_compact = AdjacencyMatrixSequence(degree_vectors, L)
    D_compact = DegreeMatrixSequence(degree_vectors)
    return (
        W_matrices[::-1],
        H_matrices[::-1],
        A_compact,
        D_compact,
        L,
        RG_loss[::-1],
    )
