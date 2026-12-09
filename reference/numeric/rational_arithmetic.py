"""T047: Rational arithmetic with cross-cancellation and selective wider fallback (I063).

Compares:
1. Arm 1: Naive bounded 24-bit fractions (overflows readily on intermediate products).
2. Arm 2: Cross-cancellation before multiplication/addition using 24-bit GCD.
3. Arm 3: Selective wider fallback (24-bit fast path + 64-bit wider fallback on overflow).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

CALC_INT24_MIN = -8388608
CALC_INT24_MAX = 8388607


class RationalOverflowError(OverflowError):
    """Raised when an intermediate or result exceeds the integer bounds of the arm."""


@dataclass(frozen=True)
class Rational:
    num: int
    den: int

    def __post_init__(self) -> None:
        if self.den == 0:
            raise ZeroDivisionError("Denominator cannot be zero")
        if self.den < 0:
            object.__setattr__(self, "num", -self.num)
            object.__setattr__(self, "den", -self.den)

    def is_int24(self) -> bool:
        return CALC_INT24_MIN <= self.num <= CALC_INT24_MAX and 1 <= self.den <= CALC_INT24_MAX

    def as_tuple(self) -> tuple[int, int]:
        return (self.num, self.den)

    def simplify(self) -> Rational:
        g = math.gcd(abs(self.num), self.den)
        return Rational(self.num // g, self.den // g)


def _check_int24(val: int) -> None:
    if val < CALC_INT24_MIN or val > CALC_INT24_MAX:
        raise RationalOverflowError(f"Value {val} exceeds 24-bit range [{CALC_INT24_MIN}, {CALC_INT24_MAX}]")


class RationalOps:
    """Operations implemented under naive, cross-cancellation, and wider fallback strategies."""

    # --- Arm 1: Naive Bounded 24-bit ---
    @staticmethod
    def mul_naive_int24(a: Rational, b: Rational) -> Rational:
        """Naive multiplication: (n1*n2)/(d1*d2) with 24-bit bounds on every intermediate."""
        _check_int24(a.num)
        _check_int24(a.den)
        _check_int24(b.num)
        _check_int24(b.den)

        num = a.num * b.num
        _check_int24(num)
        den = a.den * b.den
        _check_int24(den)

        res = Rational(num, den).simplify()
        _check_int24(res.num)
        _check_int24(res.den)
        return res

    @staticmethod
    def add_naive_int24(a: Rational, b: Rational) -> Rational:
        """Naive addition: (n1*d2 + n2*d1)/(d1*d2) with 24-bit bounds on every intermediate."""
        _check_int24(a.num)
        _check_int24(a.den)
        _check_int24(b.num)
        _check_int24(b.den)

        t1 = a.num * b.den
        _check_int24(t1)
        t2 = b.num * a.den
        _check_int24(t2)
        num = t1 + t2
        _check_int24(num)
        den = a.den * b.den
        _check_int24(den)

        res = Rational(num, den).simplify()
        _check_int24(res.num)
        _check_int24(res.den)
        return res

    # --- Arm 2: Cross-Cancellation 24-bit ---
    @staticmethod
    def mul_cross_cancel_int24(a: Rational, b: Rational) -> Rational:
        """Cross-cancellation: GCD(a.num, b.den) and GCD(b.num, a.den) before multiplying."""
        _check_int24(a.num)
        _check_int24(a.den)
        _check_int24(b.num)
        _check_int24(b.den)

        g1 = math.gcd(abs(a.num), b.den)
        g2 = math.gcd(abs(b.num), a.den)

        n1_red = a.num // g1
        d2_red = b.den // g1
        n2_red = b.num // g2
        d1_red = a.den // g2

        num = n1_red * n2_red
        _check_int24(num)
        den = d1_red * d2_red
        _check_int24(den)

        return Rational(num, den)

    @staticmethod
    def add_cross_cancel_int24(a: Rational, b: Rational) -> Rational:
        """Addition factoring out common denominator factor GCD(a.den, b.den)."""
        _check_int24(a.num)
        _check_int24(a.den)
        _check_int24(b.num)
        _check_int24(b.den)

        g = math.gcd(a.den, b.den)
        d1_p = a.den // g
        d2_p = b.den // g

        t1 = a.num * d2_p
        _check_int24(t1)
        t2 = b.num * d1_p
        _check_int24(t2)
        t = t1 + t2
        _check_int24(t)

        g2 = math.gcd(abs(t), g)
        num = t // g2
        _check_int24(num)
        den = (d1_p * b.den) // g2
        _check_int24(den)

        return Rational(num, den)

    # --- Arm 3: Selective Wider Fallback ---
    @classmethod
    def mul_selective_fallback(cls, a: Rational, b: Rational) -> tuple[Rational, str]:
        """Try 24-bit cross-cancellation; fall back to 64-bit on overflow."""
        try:
            res = cls.mul_cross_cancel_int24(a, b)
            return res, "fast_path_int24"
        except RationalOverflowError:
            # Wider 64-bit path
            g1 = math.gcd(abs(a.num), b.den)
            g2 = math.gcd(abs(b.num), a.den)
            num = (a.num // g1) * (b.num // g2)
            den = (a.den // g2) * (b.den // g1)
            g = math.gcd(abs(num), den)
            return Rational(num // g, den // g), "fallback_wider"

    @classmethod
    def add_selective_fallback(cls, a: Rational, b: Rational) -> tuple[Rational, str]:
        """Try 24-bit cross-cancellation; fall back to 64-bit on overflow."""
        try:
            res = cls.add_cross_cancel_int24(a, b)
            return res, "fast_path_int24"
        except RationalOverflowError:
            g = math.gcd(a.den, b.den)
            d1_p = a.den // g
            d2_p = b.den // g
            t = a.num * d2_p + b.num * d1_p
            g2 = math.gcd(abs(t), g)
            num = t // g2
            den = (d1_p * b.den) // g2
            return Rational(num, den), "fallback_wider"
