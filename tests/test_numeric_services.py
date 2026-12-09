"""[host-int] Unit tests for Lane I Numeric Services (T046-T051)."""
import math

import pytest

from reference.numeric.approx_functions_probabilities import (
    CombinatoricsAndProbability,
    TranscendentalApproximator,
)
from reference.numeric.decimal_fixed_point import (
    BinaryFixedQ16,
    DecimalFixed,
    TIOSRealBCD,
)
from reference.numeric.intervals_stoichiometry import (
    Interval,
    IntervalSingularityError,
    Stoichiometry,
    UnbalanceableReactionError,
)
from reference.numeric.rational_arithmetic import (
    CALC_INT24_MAX,
    Rational,
    RationalOps,
    RationalOverflowError,
)
from reference.numeric.small_systems_roots import (
    RootFinder,
    SmallSystemsSolver,
)
from reference.numeric.unit_conversions import (
    IncompatibleDimensionsError,
    ReciprocalZeroDivisionError,
    UnitConverter,
)


# --- T046: Unit Conversions ---
def test_unit_conversions_dimensions_and_temperatures():
    # Affine temperatures including negative values
    assert pytest.approx(UnitConverter.convert_typed(-40.0, "C", "F")) == -40.0
    assert pytest.approx(UnitConverter.convert_typed(0.0, "C", "F")) == 32.0
    assert pytest.approx(UnitConverter.convert_typed(100.0, "C", "F")) == 212.0
    assert pytest.approx(UnitConverter.convert_typed(-273.15, "C", "K")) == 0.0
    assert pytest.approx(UnitConverter.convert_typed(32.0, "F", "C")) == 0.0

    # Incompatible dimensions must raise
    with pytest.raises(IncompatibleDimensionsError):
        UnitConverter.convert_typed(10.0, "m", "kg")
    with pytest.raises(IncompatibleDimensionsError):
        UnitConverter.convert_typed(100.0, "C", "s")

    # Compound units
    assert pytest.approx(UnitConverter.convert_typed(60.0, "mph", "km/h"), rel=1e-3) == 96.5606
    assert pytest.approx(UnitConverter.convert_typed(1.0, "m^3", "L")) == 1000.0

    # Reciprocal fuel economy
    assert pytest.approx(UnitConverter.convert_typed(30.0, "mpg", "L/100km"), rel=1e-3) == 7.840
    with pytest.raises(ReciprocalZeroDivisionError):
        UnitConverter.convert_typed(0.0, "mpg", "L/100km")

    # Failure of naive heuristic on temperature
    naive_f = UnitConverter.convert_naive_heuristic(0.0, "C", "F")
    assert naive_f == 0.0  # Naive heuristic produces 0.0 instead of 32.0!


# --- T047: Rational Arithmetic ---
def test_rational_arithmetic_cross_cancellation():
    r1 = Rational(3000000, 7)
    r2 = Rational(7, 3000000)

    # Naive multiplication intermediate overflows 24-bit (3000000 * 7 = 21,000,000 > 8,388,607)
    with pytest.raises(RationalOverflowError):
        RationalOps.mul_naive_int24(r1, r2)

    # Cross-cancellation simplifies beforehand and succeeds without overflow!
    res_cc = RationalOps.mul_cross_cancel_int24(r1, r2)
    assert res_cc.num == 1 and res_cc.den == 1

    # Selective fallback handles cases exceeding 24-bit bounds
    r3 = Rational(5000000, 3)
    r4 = Rational(5, 7)
    res_fb, arm = RationalOps.mul_selective_fallback(r3, r4)
    assert arm == "fallback_wider"
    assert res_fb.num == 25000000 and res_fb.den == 21


# --- T048: Decimal Fixed Point ---
def test_decimal_fixed_point_rounding_and_binary_error():
    # Exact decimal representation avoids 0.1 floating error
    d1 = DecimalFixed.from_string("0.1")
    d2 = DecimalFixed.from_string("0.2")
    d3 = d1.add(d2)
    assert d3.mantissa == 3 and d3.exponent == -1
    assert pytest.approx(d3.to_float()) == 0.3

    # Half-even (Bankers) rounding vs Half-up
    v1 = DecimalFixed(125, -2)  # 1.25 -> round to 1 decimal (-1): half-even gives 1.2 (even)
    assert v1.round_to_scale(-1, mode="half_even").mantissa == 12
    assert v1.round_to_scale(-1, mode="half_up").mantissa == 13

    v2 = DecimalFixed(135, -2)  # 1.35 -> round to 1 decimal (-1): half-even gives 1.4 (even)
    assert v2.round_to_scale(-1, mode="half_even").mantissa == 14
    assert v2.round_to_scale(-1, mode="half_up").mantissa == 14

    # Binary fixed point has representation error
    b1 = BinaryFixedQ16.from_float(0.1)
    # 0.1 in Q16 is 6554 / 65536 = 0.1000061035...
    assert b1.to_float() != 0.1
    assert abs(b1.to_float() - 0.1) > 1e-6

    # TIOS Real BCD packing
    tios = TIOSRealBCD.from_float(-12.345)
    assert tios.is_negative is True
    packed = tios.pack_bytes()
    assert len(packed) == 9
    assert packed[0] == 0x80  # negative flag


# --- T049: Small Systems and Roots ---
def test_small_systems_and_bracketed_roots():
    # 2x2 linear system: 2x + y = 5, x - y = 1 => x = 2, y = 1
    res2 = SmallSystemsSolver.solve_2x2_cramer(2, 1, 1, -1, 5, 1)
    assert res2.status == "EXACT_UNIQUE"
    assert res2.solution[0].as_tuple() == (2, 1)
    assert res2.solution[1].as_tuple() == (1, 1)

    # 2x2 singular system: 2x + 4y = 6, x + 2y = 3
    res_sing = SmallSystemsSolver.solve_2x2_cramer(2, 4, 1, 2, 6, 3)
    assert res_sing.status == "SINGULAR"

    # 3x3 Bareiss fraction-free
    # x + y + z = 6
    # 2y + 5z = -4
    # 2x + 5y - z = 27
    # Sol: x = 5, y = 3, z = -2
    A = [[1, 1, 1], [0, 2, 5], [2, 5, -1]]
    b = [6, -4, 27]
    res3 = SmallSystemsSolver.solve_3x3_bareiss(A, b)
    assert res3.status == "EXACT_UNIQUE"
    assert res3.solution[0].as_tuple() == (5, 1)
    assert res3.solution[1].as_tuple() == (3, 1)
    assert res3.solution[2].as_tuple() == (-2, 1)

    # Bracketed root finding: f(x) = x^2 - 2 on [1, 2] -> sqrt(2)
    f = lambda x: x * x - 2.0
    res_bis = RootFinder.bounded_bisection(f, 1.0, 2.0, tol=1e-5)
    assert res_bis.status == "CONVERGED"
    assert pytest.approx(res_bis.root, abs=1e-4) == math.sqrt(2.0)

    # Missing bracket detection
    res_no_brk = RootFinder.bounded_bisection(f, 2.0, 3.0)
    assert res_no_brk.status == "NO_SIGN_BRACKET"

    # Step discontinuity detection: f(x) = 1 if x > 0 else -1
    f_step = lambda x: 1.0 if x >= 0.0 else -1.0
    res_disc = RootFinder.bounded_bisection(f_step, -1.0, 1.0, tol=1e-6)
    assert res_disc.status == "DISCONTINUITY"


# --- T050: Approximate Functions and Probabilities ---
def test_approx_functions_and_probabilities():
    # Sin LUT vs Polynomial vs CORDIC accuracy against ground truth
    angles = [0.0, math.pi / 6.0, math.pi / 4.0, math.pi / 3.0, math.pi / 2.0, 3.0 * math.pi / 4.0]
    for theta in angles:
        exact = math.sin(theta)
        lut_val = TranscendentalApproximator.sin_lut_interp(theta)
        poly_val = TranscendentalApproximator.sin_polynomial(theta)
        cordic_s, _ = TranscendentalApproximator.cordic_sin_cos(theta)

        assert abs(lut_val - exact) < 1e-3
        assert abs(poly_val - exact) < 5e-4
        assert abs(cordic_s - exact) < 1e-3

    # Combinatorics: nCr naive overflow vs cancellation
    # 20 choose 10 = 184,756.
    # 20! = 2,432,902,008,176,640,000, which overflows 24-bit (8.38M) completely!
    with pytest.raises(OverflowError):
        CombinatoricsAndProbability.ncr_naive_factorial(20, 10, bound=CALC_INT24_MAX)

    # Cancellation computes it exactly without overflow:
    res_ncr = CombinatoricsAndProbability.ncr_cancellation(20, 10, bound=CALC_INT24_MAX)
    assert res_ncr == 184756

    # Normal CDF rational approximation
    assert pytest.approx(CombinatoricsAndProbability.normal_cdf_rational(0.0)) == 0.5
    assert pytest.approx(CombinatoricsAndProbability.normal_cdf_rational(1.96), abs=1e-4) == 0.975
    assert CombinatoricsAndProbability.normal_cdf_rational(-8.0) == 0.0  # tail underflow


# --- T051: Intervals and Stoichiometry ---
def test_intervals_and_chemical_stoichiometry():
    # Interval arithmetic
    i1 = Interval(1.0, 2.0)
    i2 = Interval(3.0, 4.0)
    assert i1.add(i2) == Interval(4.0, 6.0)
    assert i1.mul(i2) == Interval(3.0, 8.0)

    # Division by interval containing zero MUST raise IntervalSingularityError
    i_zero = Interval(-1.0, 1.0)
    with pytest.raises(IntervalSingularityError):
        i1.div(i_zero)

    # Chemical formula parsing
    counts = Stoichiometry.parse_formula("Ca(OH)2")
    assert counts == {"Ca": 1, "O": 2, "H": 2}
    counts_glu = Stoichiometry.parse_formula("C6H12O6")
    assert counts_glu == {"C": 6, "H": 12, "O": 6}

    # Molar mass of water
    mm_water = Stoichiometry.molar_mass("H2O")
    assert pytest.approx(mm_water, abs=1e-3) == 18.015

    # Reaction balancing: H2 + O2 -> H2O => 2 H2 + 1 O2 -> 2 H2O
    r_coeff, p_coeff = Stoichiometry.balance_reaction(["H2", "O2"], ["H2O"])
    assert r_coeff == [2, 1]
    assert p_coeff == [2]

    # Reaction balancing: C6H12O6 + O2 -> CO2 + H2O => 1 C6H12O6 + 6 O2 -> 6 CO2 + 6 H2O
    r_c, p_c = Stoichiometry.balance_reaction(["C6H12O6", "O2"], ["CO2", "H2O"])
    assert r_c == [1, 6]
    assert p_c == [6, 6]

    # Unbalanceable reaction detection (atoms on one side only)
    with pytest.raises(UnbalanceableReactionError):
        Stoichiometry.balance_reaction(["H2", "O2"], ["NaCl"])
