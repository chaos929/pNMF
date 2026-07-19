import numpy as np
from collections.abc import Sequence
from typing import List, Optional, Tuple, Union

from model.utils import Euclidean_distance
from model.persistent_homology import Persistent_Homology_Calculation


class DegreeMatrixSequence(Sequence[np.ndarray]):
    """Array-compatible sequence of diagonal degree matrices.

    Only the diagonals are retained in memory. Indexing materializes one dense
    degree matrix, preserving the matrix interface used by the original code.
    """

    def __init__(self, degree_vectors: Sequence[np.ndarray]):
        self._degree_vectors = degree_vectors

    def __len__(self) -> int:
        return len(self._degree_vectors)

    def __getitem__(self, index: Union[int, slice]):
        if isinstance(index, slice):
            return DegreeMatrixSequence(self._degree_vectors[index])
        return np.diag(self._degree_vectors[index])

    def degree_vector(self, index: int) -> np.ndarray:
        """Return the retained diagonal without materializing a dense matrix."""
        return self._degree_vectors[index]


class AdjacencyMatrixSequence(Sequence[np.ndarray]):
    """Array-compatible adjacency matrices derived lazily from ``D - L``."""

    def __init__(
        self,
        degree_vectors: Sequence[np.ndarray],
        laplacian_matrices: Sequence[np.ndarray],
    ):
        self._degree_vectors = degree_vectors
        self._laplacian_matrices = laplacian_matrices

    def __len__(self) -> int:
        return len(self._laplacian_matrices)

    def __getitem__(self, index: Union[int, slice]):
        if isinstance(index, slice):
            return AdjacencyMatrixSequence(
                self._degree_vectors[index],
                self._laplacian_matrices[index],
            )
        return np.diag(self._degree_vectors[index]) - self._laplacian_matrices[index]


def induced_adjacency_matrix(
    distance: np.ndarray,
    threshold: float,
    off_diagonal_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Construct an adjacency matrix based on a distance matrix and a threshold.

    Parameters
    ----------
    distance : np.ndarray, shape (N, N)
        Pairwise symmetric distance matrix between N samples.
    threshold : float
        Threshold for connectivity. An edge (i, j) is created if distance[i, j] < threshold.

    Returns
    -------
    adjacency_matrix : np.ndarray, shape (N, N)
        Weighted adjacency matrix. Entries (i, j) = exp(-distance^2 / threshold^1.5)
        if distance[i, j] < threshold; 0 otherwise. Diagonal entries are always 0.
    """
    # Initialize adjacency matrix with zeros
    adjacency_matrix = np.zeros_like(distance)

    # Mask for entries below threshold (exclude self-loops)
    if off_diagonal_mask is None:
        off_diagonal_mask = ~np.eye(distance.shape[0], dtype=bool)
    mask = (distance < threshold) & off_diagonal_mask

    # Apply weighting
    adjacency_matrix[mask] = np.exp(-distance[mask] ** 2 / threshold ** 1.5)

    return adjacency_matrix


def construct_multi_scale_adjacencies(
    X: np.ndarray,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Construct adjacency matrices and retain degree diagonals compactly.

    The adjacency and degree values are produced by the same operations as the
    original graph constructor. Laplacians are intentionally deferred so that
    initialization can replace each no-longer-needed adjacency matrix with its
    Laplacian instead of retaining three dense matrices per scale.
    """
    adjacency_matrices: List[np.ndarray] = []
    degree_vectors: List[np.ndarray] = []

    distance = Euclidean_distance(X.T)
    ph_calculator = Persistent_Homology_Calculation()
    pairs_0 = ph_calculator(distance)

    thresholds = distance[(pairs_0[:, 0], pairs_0[:, 1])]
    thresholds = np.append(thresholds, np.max(distance) + 1e-9)
    thresholds = sorted(thresholds, reverse=True)
    off_diagonal_mask = ~np.eye(distance.shape[0], dtype=bool)

    for threshold in thresholds:
        A = induced_adjacency_matrix(distance, threshold, off_diagonal_mask)
        A = np.maximum(A, A.T)
        adjacency_matrices.append(A)
        degree_vectors.append(np.sum(A, axis=0))

    return adjacency_matrices, degree_vectors


def construct_multi_scale_topology_graphs(
    X: np.ndarray,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """
    Construct multi-scale topology graphs using 0-dimensional persistent homology.

    For each threshold derived from persistent homology, construct adjacency,
    degree, and Laplacian matrices.

    Parameters
    ----------
    X : np.ndarray, shape (M, N)
        Input data matrix (M features × N samples).

    Returns
    -------
    adjacency_matrices : List[np.ndarray]
        List of adjacency matrices, one per threshold.
    degree_matrices : List[np.ndarray]
        List of degree matrices, one per threshold.
    laplacian_matrices : List[np.ndarray]
        List of Laplacian matrices, one per threshold.
    """

    # -----------------------------
    # 1. Initialize lists
    # -----------------------------
    adjacency_matrices, degree_vectors = construct_multi_scale_adjacencies(X)
    degree_matrices, laplacian_matrices = [], []

    # -----------------------------
    # 5. Construct adjacency, degree, Laplacian matrices per threshold
    # -----------------------------
    for A, degree in zip(adjacency_matrices, degree_vectors):
        # Degree matrix
        D = np.diag(degree)

        # Laplacian matrix
        L = D - A

        # Store matrices
        degree_matrices.append(D)
        laplacian_matrices.append(L)

    return adjacency_matrices, degree_matrices, laplacian_matrices
