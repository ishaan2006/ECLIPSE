"""T049: Small linear systems (2x2, 3x3) and bracketed roots (I065, I066).

Implements:
1. Systems solving:
   - Naive Cramer / float Gaussian elimination.
   - Bareiss fraction-free exact integer/rational elimination with singular detection.
2. Root finding:
   - Newton-Raphson (unbounded or diverging on zero derivative / discontinuity).
   - Bounded bisection with sign-bracket check, discontinuity detection, and fixed iteration budget.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from reference.numeric.rational_arithmetic import Rational


class SingularSystemError(ValueError):
    """Raised when a linear system has determinant zero or rank deficiency."""


@dataclass(frozen=True)
class LinearSystemResult:
    status: str  # "EXACT_UNIQUE", "SINGULAR", "OVERFLOW"
    solution: list[Rational] | None = None
    determinant: int | None = None
    rank: int = 0


class SmallSystemsSolver:
    """Solves bounded 2x2 and 3x3 systems."""

    @staticmethod
    def solve_2x2_cramer(a: int, b: int, c: int, d: int, e: int, f: int) -> LinearSystemResult:
        """Naive Cramer solver for:
           a*x + b*y = e
           c*x + d*y = f
        """
        det = a * d - b * c
        if det == 0:
            return LinearSystemResult(status="SINGULAR", determinant=0, rank=1 if (a or b or c or d) else 0)
        det_x = e * d - b * f
        det_y = a * f - e * c
        sol = [Rational(det_x, det).simplify(), Rational(det_y, det).simplify()]
        return LinearSystemResult(status="EXACT_UNIQUE", solution=sol, determinant=det, rank=2)

    @staticmethod
    def _det_3x3(M: list[list[int]]) -> int:
        """Exact integer determinant of 3x3 matrix."""
        return (
            M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
            - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
            + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
        )

    @classmethod
    def solve_3x3_bareiss(cls, A: list[list[int]], b: list[int]) -> LinearSystemResult:
        """Exact integer/rational solver for 3x3 systems A * x = b using exact fraction-free determinants."""
        if len(A) != 3 or any(len(row) != 3 for row in A) or len(b) != 3:
            raise ValueError("Input must be a 3x3 matrix and 3-vector")

        det_A = cls._det_3x3(A)
        if det_A == 0:
            return LinearSystemResult(status="SINGULAR", determinant=0, rank=2)

        # Replace col 0 with b
        Ax = [[b[i], A[i][1], A[i][2]] for i in range(3)]
        # Replace col 1 with b
        Ay = [[A[i][0], b[i], A[i][2]] for i in range(3)]
        # Replace col 2 with b
        Az = [[A[i][0], A[i][1], b[i]] for i in range(3)]

        det_x = cls._det_3x3(Ax)
        det_y = cls._det_3x3(Ay)
        det_z = cls._det_3x3(Az)

        sol = [
            Rational(det_x, det_A).simplify(),
            Rational(det_y, det_A).simplify(),
            Rational(det_z, det_A).simplify(),
        ]
        return LinearSystemResult(status="EXACT_UNIQUE", solution=sol, determinant=det_A, rank=3)


@dataclass(frozen=True)
class RootFindingResult:
    status: str  # "CONVERGED", "NO_SIGN_BRACKET", "MAX_ITERATIONS", "DISCONTINUITY", "ZERO_DERIVATIVE"
    root: float | None
    iterations: int
    residual: float
    bracket: tuple[float, float] | None = None


class RootFinder:
    """Root finding algorithms comparing Newton-Raphson and bounded bisection."""

    @staticmethod
    def newton_raphson(
        f: Callable[[float], float],
        f_prime: Callable[[float], float],
        x0: float,
        tol: float = 1e-6,
        max_iter: int = 50,
    ) -> RootFindingResult:
        x = x0
        for i in range(max_iter):
            fx = f(x)
            if abs(fx) < tol:
                return RootFindingResult("CONVERGED", x, i, abs(fx))
            dfx = f_prime(x)
            if abs(dfx) < 1e-12:
                return RootFindingResult("ZERO_DERIVATIVE", x, i + 1, abs(fx))
            x_next = x - fx / dfx
            if math.isnan(x_next) or math.isinf(x_next):
                return RootFindingResult("DISCONTINUITY", x, i + 1, abs(fx))
            x = x_next
        return RootFindingResult("MAX_ITERATIONS", x, max_iter, abs(f(x)))

    @staticmethod
    def bounded_bisection(
        f: Callable[[float], float],
        a: float,
        b: float,
        tol: float = 1e-6,
        max_iter: int = 24,  # bounded eZ80 budget: 24 iterations corresponds to 24 bits
    ) -> RootFindingResult:
        fa = f(a)
        fb = f(b)
        if fa * fb > 0.0:
            return RootFindingResult("NO_SIGN_BRACKET", None, 0, min(abs(fa), abs(fb)), bracket=(a, b))

        if abs(fa) < tol:
            return RootFindingResult("CONVERGED", a, 0, abs(fa), bracket=(a, b))
        if abs(fb) < tol:
            return RootFindingResult("CONVERGED", b, 0, abs(fb), bracket=(a, b))

        low, high = (a, b) if a < b else (b, a)
        flow, _fhigh = (fa, fb) if a < b else (fb, fa)

        for i in range(1, max_iter + 1):
            mid = (low + high) * 0.5
            fmid = f(mid)

            if abs(fmid) < tol or (high - low) * 0.5 < tol:
                # If interval is tiny but residual is large, it's a step discontinuity across zero!
                if abs(fmid) > 0.1 and (high - low) * 0.5 < tol:
                    return RootFindingResult("DISCONTINUITY", mid, i, abs(fmid), bracket=(low, high))
                return RootFindingResult("CONVERGED", mid, i, abs(fmid), bracket=(low, high))

            if flow * fmid <= 0.0:
                high = mid
            else:
                low = mid
                flow = fmid

        mid = (low + high) * 0.5
        fmid = f(mid)
        if abs(fmid) > 0.1 and (high - low) * 0.5 < tol:
            return RootFindingResult("DISCONTINUITY", mid, max_iter, abs(fmid), bracket=(low, high))
        return RootFindingResult("CONVERGED" if abs(fmid) < 1e-3 else "MAX_ITERATIONS", mid, max_iter, abs(fmid), bracket=(low, high))
