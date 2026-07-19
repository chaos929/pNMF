"""
This file contains components are inspired by the implementation of

Hozumi, Y., and Wei, G.-W.
Analyzing single cell RNA sequencing with topological nonnegative matrix factorization,
Journal of Computational and Applied Mathematics, 2024.

Original repository:
https://github.com/hozumiyu/TopologicalNMF-scRNAseq
"""


import numpy as np
from typing import Optional, Tuple


class GNMF:
    """
    Graph-regularized Non-negative Matrix Factorization (GNMF) model.
    
    Performs NMF with a geometric regularization term using a graph Laplacian.
    """

    def __init__(self, n_components: int, l: float, max_iter: int = 1000, tol: float = 1e-3):
        """
        Initialize the GNMF model.

        Parameters
        ----------
        n_components : int
            Number of latent components.
        l : float
            Regularization parameter for the graph Laplacian term.
        max_iter : int
            Maximum number of iterations (default 1000).
        tol : float
            Relative tolerance for convergence (default 1e-3).
        """
        self.n_components = n_components
        self.l = l
        self.max_iter = max_iter
        self.tol = tol

        # Internal attributes to store data and graph matrices
        self.X: np.ndarray = None
        self.A: np.ndarray = None
        self.D: np.ndarray = None
        self.L: np.ndarray = None

    def compute_loss(self, W: np.ndarray, H: np.ndarray) -> float:
        """
        Compute the GNMF loss: reconstruction error + geometric regularization.

        Parameters
        ----------
        W : np.ndarray, shape (M, n_components)
            Basis matrix.
        H : np.ndarray, shape (n_components, N)
            Coefficient matrix.

        Returns
        -------
        float
            Total loss value.
        """
        loss, _ = self._compute_loss_and_product(W, H)
        return loss

    def _compute_loss_and_product(
        self,
        W: np.ndarray,
        H: np.ndarray,
    ) -> Tuple[float, np.ndarray]:
        """Compute the loss and retain ``W @ H`` for the next W update."""
        reconstruction_product = W @ H
        recon_loss = np.sum((self.X - reconstruction_product) ** 2)
        geom_loss = self.l * np.sum((H @ self.L) * H)
        return recon_loss + geom_loss, reconstruction_product

    def updateW(
        self,
        W: np.ndarray,
        H: np.ndarray,
        reconstruction_product: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Update basis matrix W using multiplicative update rule.

        Parameters
        ----------
        W : np.ndarray, shape (M, n_components)
        H : np.ndarray, shape (n_components, N)

        Returns
        -------
        np.ndarray
            Updated W.
        """
        if reconstruction_product is None:
            reconstruction_product = W @ H
        return W * ((self.X @ H.T) / (reconstruction_product @ H.T + 1e-9))

    def updateH(self, W: np.ndarray, H: np.ndarray) -> np.ndarray:
        """
        Update coefficient matrix H using multiplicative update rule.

        Parameters
        ----------
        W : np.ndarray, shape (M, n_components)
        H : np.ndarray, shape (n_components, N)

        Returns
        -------
        np.ndarray
            Updated H.
        """
        WtW = W.T @ W
        numerator = W.T @ self.X + self.l * H @ self.A
        denominator = WtW @ H + (self.l * H) * self.degree[None, :] + 1e-9
        return H * numerator / denominator

    def multiplicative_update(
        self,
        W: np.ndarray,
        H: np.ndarray,
        reconstruction_product: np.ndarray = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform one multiplicative update for both W and H, then normalize W.

        Parameters
        ----------
        W : np.ndarray, shape (M, n_components)
        H : np.ndarray, shape (n_components, N)

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            Updated W and H.
        """
        W = self.updateW(W, H, reconstruction_product)
        H = self.updateH(W, H)

        # Normalize columns of W to unit norm and scale H accordingly
        scale = np.linalg.norm(W, axis=0)
        W /= scale[None, :]
        H *= scale[:, None]

        return W, H

    def fit_transform(
        self,
        X: np.ndarray,
        W: np.ndarray,
        H: np.ndarray,
        A: np.ndarray,
        D: np.ndarray,
        L: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Fit GNMF to the data using multiplicative updates.

        Parameters
        ----------
        X : np.ndarray, shape (M, N)
            Input data matrix.
        W : np.ndarray, shape (M, n_components)
            Initial basis matrix.
        H : np.ndarray, shape (n_components, N)
            Initial coefficient matrix.
        A : np.ndarray
            Adjacency matrix.
        D : np.ndarray
            Degree matrix or its diagonal vector.
        L : np.ndarray
            Laplacian matrix.

        Returns
        -------
        W : np.ndarray
            Optimized basis matrix.
        H : np.ndarray
            Optimized coefficient matrix.
        curr_loss : float
            Final loss value.
        """
        self.X = X
        self.A = A
        self.degree = D if D.ndim == 1 else np.diag(D)
        self.L = L

        iteration = 0
        loss_prev = 1e9
        curr_loss, reconstruction_product = self._compute_loss_and_product(W, H)

        while iteration < self.max_iter and np.abs(loss_prev - curr_loss) / loss_prev > self.tol:
            loss_prev = curr_loss
            W, H = self.multiplicative_update(W, H, reconstruction_product)
            curr_loss, reconstruction_product = self._compute_loss_and_product(W, H)
            iteration += 1

        if iteration == self.max_iter:
            print("Warning: GNMF reached the maximum number of iterations.")

        return W, H, curr_loss
