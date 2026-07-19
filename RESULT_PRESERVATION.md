# Result-preserving performance optimization

This branch uses commit `648db4a7df4a9d95a96800e0e6d5479760a04c4b`
as the frozen reference implementation.

## Equality contract

The optimized and reference implementations are required to produce bitwise
equal NumPy arrays (`numpy.array_equal`), equal loss values, and equal inner
iteration counts when they run with the same Python, NumPy, BLAS, thread count,
input data, and hyperparameters.

The test suite contains compact copies of the frozen GNMF and pNMF equations and
compares them with the optimized implementation:

```bash
python -m unittest discover -s tests -v
```

The validation performed for this change includes:

- all graph matrices, initialization matrices, losses, and iteration counts;
- all `W_t` and `H_t` matrices after every one of the 10 outer iterations on
  `3D_concentric_circles`;
- one complete pNMF inner iteration at the full Dendritic and GSE matrix sizes.

All comparisons were bitwise equal, with maximum absolute difference `0.0`.

Numerical libraries can produce different last bits across hardware, BLAS
implementations, or thread settings. That limitation also applies to the frozen
reference code; comparisons should therefore use the same execution environment.

## Accepted optimizations

- Reuse the exact `W @ H` array already computed by the loss function in the
  following W update.
- Reuse `W.T @ W` within an H update.
- Store degree matrices by their diagonals and replace dense diagonal matrix
  multiplication with element-wise multiplication in the same arithmetic order.
- During initialization, replace each no-longer-needed adjacency matrix with its
  Laplacian. After initialization, retain only Laplacians and degree diagonals;
  adjacency and degree matrices remain available through lazy sequence views.
- Reuse the off-diagonal mask during graph construction.
- Stop the persistent-homology edge scan after the required `n - 1` successful
  merges.

The implementation intentionally does **not** reassociate
`W @ H @ H.T` as `W @ (H @ H.T)`, and does not reuse `H @ L` from the loss
function. Those faster alternatives changed floating-point results and were
rejected by the equality gate.

## Memory estimate

The estimates below cover graph matrices, all `W_t` and `H_t`, and `X`, but not
short-lived BLAS temporaries.

| Dataset | Frozen implementation | Optimized implementation | Reduction |
|---|---:|---:|---:|
| Dendritic | 2.21 GiB | 1.37 GiB | 38.1% |
| GSE75748time | 13.00 GiB | 6.51 GiB | 49.9% |

Avoiding swap is expected to be the largest real-world speed improvement on the
GSE dataset.

## Compute benchmark

Median time for one complete pNMF inner iteration, using one BLAS thread and
synthetic arrays with the real dataset dimensions:

| Dataset | Frozen | Optimized | Change |
|---|---:|---:|---:|
| Dendritic `(15426, 384, 20)` | 0.1856 s | 0.1649 s | 11.2% faster |
| GSE `(19189, 758, 28)` | 0.4971 s | 0.4769 s | 4.1% faster |

These kernel timings exclude any additional gain from eliminating memory swap.

## GSE reference result

Metadata and checksums for the original GSE `pNMF.mat` are recorded in
`results/GSE75748time/pNMF.reference.json`. The 123 MiB binary is not a normal
Git object because it exceeds GitHub's 100 MiB per-file limit; it must be stored
as a GitHub Release asset or with Git LFS.
