import unittest

import numpy as np

from model.gnmf import GNMF
from model.initialization import initialize
from model.multi_scale_topology_graphs import (
    AdjacencyMatrixSequence,
    DegreeMatrixSequence,
    construct_multi_scale_adjacencies,
    construct_multi_scale_topology_graphs,
)
from model.nndsvda import NNDSVDA
from model.pnmf import pNMF
from model.sequential_alternating_optimization import (
    sequential_alternating_optimization,
)


class ReferenceGNMF:
    """Frozen equations from commit 648db4a7df4a9d95a96800e0e6d5479760a04c4b."""

    def __init__(self, n_components, l, max_iter=1000, tol=1e-3):
        self.n_components = n_components
        self.l = l
        self.max_iter = max_iter
        self.tol = tol

    def compute_loss(self, W, H):
        recon_loss = np.sum((self.X - W @ H) ** 2)
        geom_loss = self.l * np.sum((H @ self.L) * H)
        return recon_loss + geom_loss

    def updateW(self, W, H):
        return W * ((self.X @ H.T) / (W @ H @ H.T + 1e-9))

    def updateH(self, W, H):
        numerator = W.T @ self.X + self.l * H @ self.A
        denominator = W.T @ W @ H + self.l * H @ self.D + 1e-9
        return H * numerator / denominator

    def multiplicative_update(self, W, H):
        W = self.updateW(W, H)
        H = self.updateH(W, H)
        scale = np.linalg.norm(W, axis=0)
        W /= scale[None, :]
        H *= scale[:, None]
        return W, H

    def fit_transform(self, X, W, H, A, D, L):
        self.X = X
        self.A = A
        self.D = D
        self.L = L
        iteration = 0
        loss_prev = 1e9
        curr_loss = self.compute_loss(W, H)
        while (
            iteration < self.max_iter
            and np.abs(loss_prev - curr_loss) / loss_prev > self.tol
        ):
            loss_prev = curr_loss
            W, H = self.multiplicative_update(W, H)
            curr_loss = self.compute_loss(W, H)
            iteration += 1
        return W, H, curr_loss


class ReferencePNMF:
    """Frozen equations from commit 648db4a7df4a9d95a96800e0e6d5479760a04c4b."""

    def __init__(self, l1, l2, alpha, beta, l3, max_iter=1000, tol=1e-3):
        self.l1 = l1
        self.l2 = l2
        self.alpha = alpha
        self.beta = beta
        self.l3 = l3
        self.max_iter = max_iter
        self.tol = tol

    def compute_loss(self, W, H):
        recon_loss = np.sum((self.X - W @ H) ** 2)
        geom_loss = self.l1 * np.sum((H @ self.L) * H)
        scale_smooth_loss = self.alpha * np.sum((H - self.H_before) ** 2) + \
            self.beta * np.sum((H - self.H_after) ** 2)
        scale_anchor_loss = self.l3 * np.sum(H ** 2)
        loss = recon_loss + geom_loss + scale_smooth_loss + scale_anchor_loss
        return loss, recon_loss + geom_loss

    def updateW(self, W, H):
        grad_W = -self.X @ H.T + W @ H @ H.T
        W_safe = np.where(grad_W >= 0, W, np.maximum(W, 1e-9))
        return W - (W_safe / (W_safe @ H @ H.T + 1e-9)) * grad_W

    def updateH(self, W, H):
        grad_H = -W.T @ self.X + W.T @ W @ H + self.l1 * H @ self.L + \
            self.alpha * (H - self.H_before) + \
            self.beta * (H - self.H_after) + self.l3 * H
        H_safe = np.where(grad_H >= 0, H, np.maximum(H, 1e-9))
        denominator = W.T @ W @ H_safe + self.l1 * H_safe @ self.D + \
            (self.alpha + self.beta + self.l3) * H_safe + 1e-9
        return H - (H_safe / denominator) * grad_H

    def multiplicative_update(self, W, H):
        W = self.updateW(W, H)
        H = self.updateH(W, H)
        scale = np.linalg.norm(W, axis=0)
        W = W / scale[None, :]
        H = H * scale[:, None]
        return W, H

    def fit_transform(self, X, W, H, H_before, H_after, A, D, L):
        self.X = X
        self.A = A
        self.D = D
        self.L = L
        self.H_before = H_before
        self.H_after = H_after
        iteration = 0
        loss_prev = 1e9
        curr_loss, rg_loss = self.compute_loss(W, H)
        while (
            iteration < self.max_iter
            and np.abs(loss_prev - curr_loss) / loss_prev > self.tol
        ):
            loss_prev = curr_loss
            W, H = self.multiplicative_update(W, H)
            curr_loss, rg_loss = self.compute_loss(W, H)
            iteration += 1
        return W, H, rg_loss


def reference_initialize(X, lambda_1, dataname):
    W, H = NNDSVDA(X, dataname)
    A, D, L = construct_multi_scale_topology_graphs(X)
    W_matrices = []
    H_matrices = []
    rg_loss = []
    for t in range(len(L)):
        model = ReferenceGNMF(W.shape[1], lambda_1)
        W, H, loss = model.fit_transform(X, W, H, A[t], D[t], L[t])
        W_matrices.append(W)
        H_matrices.append(H)
        rg_loss.append(loss)
    return (
        W_matrices[::-1],
        H_matrices[::-1],
        A[::-1],
        D[::-1],
        L[::-1],
        rg_loss[::-1],
    )


def reference_sequential(X, W, H, l1, l2, l3, A, D, L):
    rg_loss = []
    last = len(H) - 1
    for t in range(len(H)):
        alpha = 0 if t == 0 else l2
        beta = 0 if t == last else l2
        before = H[t] if t == 0 else H[t - 1]
        after = H[t] if t == last else H[t + 1]
        model = ReferencePNMF(l1, l2, alpha, beta, l3)
        W[t], H[t], loss = model.fit_transform(
            X, W[t], H[t], before, after, A[t], D[t], L[t]
        )
        rg_loss.append(loss)
    return W, H, rg_loss


class ResultPreservationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20260720)
        self.X = rng.random((12, 8)) + 0.05

    def assert_array_sequence_equal(self, expected, actual):
        self.assertEqual(len(expected), len(actual))
        for expected_item, actual_item in zip(expected, actual):
            np.testing.assert_array_equal(expected_item, actual_item)

    def test_compact_graph_representation_is_bitwise_identical(self):
        expected_A, expected_D, expected_L = construct_multi_scale_topology_graphs(
            self.X
        )
        adjacency, degrees = construct_multi_scale_adjacencies(self.X)
        compact_L = [np.diag(degree) - A for A, degree in zip(adjacency, degrees)]
        compact_A = AdjacencyMatrixSequence(degrees, compact_L)
        compact_D = DegreeMatrixSequence(degrees)

        self.assert_array_sequence_equal(expected_A, compact_A)
        self.assert_array_sequence_equal(expected_D, compact_D)
        self.assert_array_sequence_equal(expected_L, compact_L)

    def test_gnmf_is_bitwise_identical_to_frozen_reference(self):
        A, D, L = construct_multi_scale_topology_graphs(self.X)
        W, H = NNDSVDA(self.X, '3D_concentric_circles')
        expected = ReferenceGNMF(2, 100.0, max_iter=50).fit_transform(
            self.X, W.copy(), H.copy(), A[0], D[0], L[0]
        )
        actual = GNMF(2, 100.0, max_iter=50).fit_transform(
            self.X, W.copy(), H.copy(), A[0], D[0], L[0]
        )
        np.testing.assert_array_equal(expected[0], actual[0])
        np.testing.assert_array_equal(expected[1], actual[1])
        self.assertEqual(expected[2], actual[2])

    def test_pnmf_is_bitwise_identical_to_frozen_reference(self):
        A, D, L = construct_multi_scale_topology_graphs(self.X)
        W, H = NNDSVDA(self.X, '3D_concentric_circles')
        H_before = H * 0.9
        H_after = H * 1.1
        expected_model = ReferencePNMF(100.0, 100.0, 100.0, 100.0, 1.0, 50)
        actual_model = pNMF(100.0, 100.0, 100.0, 100.0, 1.0, 50)
        expected = expected_model.fit_transform(
            self.X,
            W.copy(),
            H.copy(),
            H_before,
            H_after,
            A[0],
            D[0],
            L[0],
        )
        actual = actual_model.fit_transform(
            self.X,
            W.copy(),
            H.copy(),
            H_before,
            H_after,
            A[0],
            D[0],
            L[0],
        )
        np.testing.assert_array_equal(expected[0], actual[0])
        np.testing.assert_array_equal(expected[1], actual[1])
        self.assertEqual(expected[2], actual[2])

    def test_complete_initialization_and_outer_update_are_bitwise_identical(self):
        expected = reference_initialize(self.X, 100.0, '3D_concentric_circles')
        actual = initialize(self.X, 100.0, '3D_concentric_circles')

        for index in range(6):
            self.assert_array_sequence_equal(expected[index], actual[index])

        expected_outer = reference_sequential(
            self.X,
            [item.copy() for item in expected[0]],
            [item.copy() for item in expected[1]],
            100.0,
            100.0,
            1.0,
            expected[2],
            expected[3],
            expected[4],
        )
        actual_outer = sequential_alternating_optimization(
            self.X,
            [item.copy() for item in actual[0]],
            [item.copy() for item in actual[1]],
            100.0,
            100.0,
            1.0,
            actual[2],
            actual[3],
            actual[4],
        )

        self.assert_array_sequence_equal(expected_outer[0], actual_outer[0])
        self.assert_array_sequence_equal(expected_outer[1], actual_outer[1])
        np.testing.assert_array_equal(expected_outer[2], actual_outer[2])


if __name__ == '__main__':
    unittest.main()
