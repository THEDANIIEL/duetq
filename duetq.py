"""Small-matrix DuetQ-inspired reconstruction reference.

Implements alternating scaled-ADMM updates for X @ W reconstruction with
independent scalar K-means codebooks per output channel. This deliberately
isn't a production LLM quantizer: the dense linear algebra is pure Python and
intended for tiny test matrices.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

Matrix = list[list[float]]


def _matrix(value: Sequence[Sequence[float]], name: str) -> Matrix:
    result = [list(map(float, row)) for row in value]
    if not result or not result[0] or any(len(row) != len(result[0]) for row in result):
        raise ValueError(f"{name} must be a non-empty rectangular matrix")
    return result


def _transpose(a: Matrix) -> Matrix:
    return [list(col) for col in zip(*a)]


def _matmul(a: Matrix, b: Matrix) -> Matrix:
    if len(a[0]) != len(b):
        raise ValueError("incompatible matrix shapes")
    bt = _transpose(b)
    return [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]


def _solve(a: Matrix, b: Matrix) -> Matrix:
    """Gauss-Jordan solve for small square A and matrix RHS B."""
    n = len(a)
    if any(len(row) != n for row in a) or len(b) != n:
        raise ValueError("A must be square and RHS row count must match")
    aug = [list(a[i]) + list(b[i]) for i in range(n)]
    width = len(b[0])
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-14:
            raise ValueError("singular linear system")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            aug[row] = [x - factor * y for x, y in zip(aug[row], aug[col])]
    return [row[n : n + width] for row in aug]


def _kmeans_1d(values: Sequence[float], k: int, iterations: int = 100) -> tuple[list[float], list[int]]:
    """Exact global 1-D squared-error k-means via sorted contiguous partitions."""
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if not n or not 1 <= k <= n:
        raise ValueError("k must be between one and number of values")
    prefix = [0.0]
    squares = [0.0]
    for value in ordered:
        prefix.append(prefix[-1] + value)
        squares.append(squares[-1] + value * value)

    def segment_cost(i: int, j: int) -> float:
        total = prefix[j] - prefix[i]
        sq = squares[j] - squares[i]
        return max(0.0, sq - total * total / (j - i))

    # DP is O(k*n^2), fine for toy vectors and exact (up to float arithmetic).
    dp = [[math.inf] * (n + 1) for _ in range(k + 1)]
    back = [[-1] * (n + 1) for _ in range(k + 1)]
    dp[0][0] = 0.0
    for groups in range(1, k + 1):
        for end in range(groups, n + 1):
            for start in range(groups - 1, end):
                candidate = dp[groups - 1][start] + segment_cost(start, end)
                if candidate < dp[groups][end]:
                    dp[groups][end], back[groups][end] = candidate, start
    centers: list[float] = []
    end = n
    for groups in range(k, 0, -1):
        start = back[groups][end]
        centers.append((prefix[end] - prefix[start]) / (end - start))
        end = start
    centers.reverse()
    assignments = [min(range(k), key=lambda c: (value - centers[c]) ** 2) for value in values]
    return centers, assignments


def _project_columns(matrix: Matrix, levels: int) -> tuple[Matrix, list[list[float]]]:
    quantized = [[0.0] * len(matrix[0]) for _ in matrix]
    codebooks = []
    for col in range(len(matrix[0])):
        values = [row[col] for row in matrix]
        codebook, assignment = _kmeans_1d(values, min(levels, len(values)))
        codebooks.append(codebook)
        for row, index in enumerate(assignment):
            quantized[row][col] = codebook[index]
    return quantized, codebooks


def _norm(a: Matrix) -> float:
    return math.sqrt(sum(v * v for row in a for v in row))


def _add_scaled(a: Matrix, b: Matrix, scale: float) -> Matrix:
    return [[x + scale * y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def _sub(a: Matrix, b: Matrix) -> Matrix:
    return [[x - y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


@dataclass(frozen=True)
class DuetQResult:
    quantized: Matrix
    codebooks: list[list[float]]
    iterations: int
    reconstruction_loss: float
    converged: bool


def quantize_linear(
    inputs: Sequence[Sequence[float]],
    weights: Sequence[Sequence[float]],
    levels: int,
    *,
    penalty: float = 1.0,
    max_iterations: int = 30,
    tolerance: float = 1e-7,
    sample_weights: Sequence[float] | None = None,
) -> DuetQResult:
    """Quantize each weight-matrix output channel using small-matrix DuetQ.

    Solves min ||X(Q)-XW||_F^2/2 subject to at most `levels` unique values
    per output column. Optional `sample_weights` apply weighted squared error
    to calibration rows. This pedagogical solver keeps penalty fixed and uses
    direct Gauss-Jordan solves; it is not suitable for neural network scales.
    """
    x, w = _matrix(inputs, "inputs"), _matrix(weights, "weights")
    if len(x[0]) != len(w) or not isinstance(levels, int) or not 1 <= levels <= len(w):
        raise ValueError("incompatible dimensions or invalid quantization levels")
    if penalty <= 0 or max_iterations <= 0 or tolerance <= 0:
        raise ValueError("penalty, iteration count, and tolerance must be positive")
    if sample_weights is not None:
        if len(sample_weights) != len(x) or any(float(value) <= 0 for value in sample_weights):
            raise ValueError("sample_weights must be positive with one value per input row")
        x = [[value * math.sqrt(float(sample_weights[i])) for value in row] for i, row in enumerate(x)]
    h = _matmul(_transpose(x), x)
    target = _matmul(x, w)
    wk = [row[:] for row in w]
    z = [[0.0] * len(w[0]) for _ in w]
    qk, codebooks = _project_columns(wk, levels)
    system = [[h[i][j] + (penalty if i == j else 0.0) for j in range(len(h))] for i in range(len(h))]
    converged = False
    used = 0
    for used in range(1, max_iterations + 1):
        rhs = _add_scaled(_matmul(_transpose(x), target), qk, penalty)
        rhs = _sub(rhs, z)
        wk = _solve(system, rhs)
        qk, codebooks = _project_columns(_add_scaled(wk, z, 1.0 / penalty), levels)
        residual = _sub(wk, qk)
        z = _add_scaled(z, residual, penalty)
        if _norm(residual) <= tolerance * max(1.0, _norm(wk)):
            converged = True
            break
    final, codebooks = _project_columns(wk, levels)
    loss = 0.5 * _norm(_sub(_matmul(x, final), target)) ** 2
    return DuetQResult(final, codebooks, used, loss, converged)


def _scale(a: Matrix, factor: float) -> Matrix:
    return [[factor * value for value in row] for row in a]
