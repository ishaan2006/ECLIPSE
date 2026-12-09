"""T050: Approximate functions and probabilities (I067, I068).

Compares:
1. Transcendental functions:
   - Interpolated table lookup (LUT).
   - Range-reduced minimax/Taylor polynomial.
   - CORDIC shift-and-add rotations.
2. Combinatorics and probabilities:
   - Naive factorial combinatorics (overflows rapidly).
   - Cancellation-based integer combinatorics (exact up to word limit).
   - Fixed-point/rational normal and binomial distributions with tail underflow detection.
"""
from __future__ import annotations

import math

CALC_INT24_MAX = 8388607
LUT_SIZE = 65
_SIN_LUT = [math.sin(i * (math.pi / 2.0) / (LUT_SIZE - 1)) for i in range(LUT_SIZE)]


class TranscendentalApproximator:
    """Methods for evaluating sin, cos, exp, ln, sqrt."""

    # 1. Table with linear interpolation for sin(x) on [0, pi/2]
    LUT_SIZE = LUT_SIZE
    _sin_lut = _SIN_LUT

    @classmethod
    def sin_lut_interp(cls, x: float) -> float:
        """Table lookup with linear interpolation on [0, pi/2]."""
        # Range reduce to [0, pi/2]
        x = x % (2.0 * math.pi)
        if x < 0:
            x += 2.0 * math.pi
        
        sign = 1.0
        if x > math.pi:
            x -= math.pi
            sign = -1.0
        if x > math.pi / 2.0:
            x = math.pi - x

        idx_float = x / (math.pi / 2.0) * (cls.LUT_SIZE - 1)
        idx = int(idx_float)
        idx = min(idx, cls.LUT_SIZE - 2)
        frac = idx_float - idx
        y0 = cls._sin_lut[idx]
        y1 = cls._sin_lut[idx + 1]
        return sign * (y0 + frac * (y1 - y0))

    # 2. Polynomial approximation
    @staticmethod
    def sin_polynomial(x: float) -> float:
        """Range-reduced minimax/Taylor polynomial for sin(x) reduced to [0, pi/4]."""
        x = x % (2.0 * math.pi)
        if x < 0:
            x += 2.0 * math.pi
        sign = 1.0
        if x > math.pi:
            x -= math.pi
            sign = -1.0
        if x > math.pi / 2.0:
            x = math.pi - x

        if x > math.pi / 4.0:
            # cos(pi/2 - x)
            y = math.pi / 2.0 - x
            y2 = y * y
            # 1 - y^2/2 + y^4/24
            cos_val = 1.0 - y2 * (0.5 - y2 * (1.0 / 24.0))
            return sign * cos_val

        # 5th order polynomial on [0, pi/4]: x - x^3/6 + x^5/120
        x2 = x * x
        return sign * (x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0))))

    # 3. CORDIC shift-and-add (16 iterations)
    @staticmethod
    def cordic_sin_cos(angle_rad: float, iterations: int = 16) -> tuple[float, float]:
        """CORDIC algorithm computing (sin, cos) using only additions and binary shifts."""
        # Precomputed arctan table
        atan_lut = [math.atan(2.0 ** (-i)) for i in range(iterations)]
        # Gain factor K = prod(1/sqrt(1 + 2^(-2i)))
        K = 0.6072529350088812561694

        # Range reduction to [-pi/2, pi/2]
        theta = angle_rad % (2.0 * math.pi)
        if theta > math.pi:
            theta -= 2.0 * math.pi
        negate_res = False
        if theta > math.pi / 2.0:
            theta -= math.pi
            negate_res = True
        elif theta < -math.pi / 2.0:
            theta += math.pi
            negate_res = True

        x = K
        y = 0.0
        z = theta

        for i in range(iterations):
            d = 1.0 if z >= 0.0 else -1.0
            x_new = x - d * (y * (2.0 ** (-i)))
            y_new = y + d * (x * (2.0 ** (-i)))
            z_new = z - d * atan_lut[i]
            x, y, z = x_new, y_new, z_new

        cos_val = -x if negate_res else x
        sin_val = -y if negate_res else y
        return (sin_val, cos_val)


class CombinatoricsAndProbability:
    """Exact bounded combinatorics and fixed-point probabilities."""

    @staticmethod
    def ncr_naive_factorial(n: int, r: int, bound: int = CALC_INT24_MAX) -> int:
        """Naive n! / (r! * (n-r)!) checking intermediates against bounds."""
        if r < 0 or r > n:
            return 0
        if r == 0 or r == n:
            return 1
        
        # Calculate n!
        n_fact = 1
        for i in range(2, n + 1):
            n_fact *= i
            if n_fact > bound:
                raise OverflowError(f"Factorial intermediate {n_fact} exceeded bound {bound}")
        
        r_fact = math.factorial(r)
        nr_fact = math.factorial(n - r)
        return n_fact // (r_fact * nr_fact)

    @staticmethod
    def ncr_cancellation(n: int, r: int, bound: int = CALC_INT24_MAX) -> int:
        """Cancellation-based nCr: prod_{i=1}^r (n - r + i) / i with step GCD reduction.
        
        Guarantees intermediate never overflows as long as the final nCr fits in bound.
        """
        if r < 0 or r > n:
            return 0
        if r == 0 or r == n:
            return 1
        if r > n // 2:
            r = n - r

        result = 1
        for i in range(1, r + 1):
            num = n - r + i
            den = i
            g = math.gcd(num, den)
            num //= g
            den //= g

            # Cancel den with current result
            g_res = math.gcd(result, den)
            result //= g_res
            den //= g_res

            result *= num
            if den > 1:
                result //= den
            if result > bound:
                raise OverflowError(f"Result {result} exceeded bound {bound}")

        return result

    @staticmethod
    def normal_cdf_rational(z: float) -> float:
        """Hastings rational approximation for the standard normal CDF Phi(z).
        
        Absolute error < 7.5e-8. Returns 0.0 or 1.0 on extreme tails to prevent underflow.
        """
        if z < -7.0:
            return 0.0  # tail underflow
        if z > 7.0:
            return 1.0

        is_neg = z < 0.0
        x = abs(z)

        # Rational approximation
        p = 0.2316419
        b1 = 0.319381530
        b2 = -0.356563782
        b3 = 1.781477937
        b4 = -1.821255978
        b5 = 1.330274429

        t = 1.0 / (1.0 + p * x)
        phi_prime = (1.0 / math.sqrt(2.0 * math.pi)) * math.exp(-0.5 * x * x)
        poly = t * (b1 + t * (b2 + t * (b3 + t * (b4 + t * b5))))
        cdf = 1.0 - phi_prime * poly

        return 1.0 - cdf if is_neg else cdf
