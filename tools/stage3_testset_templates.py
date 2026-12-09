"""Templates for the locked Stage 3 tool test set (test_v1). Part 1: word problems.

Every template builds a problem backward from a chosen answer, so the expected value never comes from the tools
under test. Prompts use plain ASCII (no dollar signs). A template marked held_out is reserved for the test set:
the training generator must never use its wording.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

from tools.stage3_testset_oracle import fnum, show

NAMES = ["mia", "sam", "ava", "leo", "nora", "omar", "zoe", "kai", "ruth", "ben", "lena", "raj", "tess", "uma", "jon"]
ITEMS = ["pens", "apples", "stickers", "marbles", "cards", "cookies", "books", "pencils", "coins", "shells", "stamps",
         "beads", "tickets", "shirts"]
Case = dict


@dataclass(frozen=True)
class Template:
    id: str
    category: str
    subcategory: str
    held_out: bool
    count: int
    build: Callable[[random.Random], Case]


REGISTRY: list[Template] = []


def register(id: str, category: str, subcategory: str, count: int, held_out: bool = False):
    def wrap(fn: Callable[[random.Random], Case]):
        REGISTRY.append(Template(id, category, subcategory, held_out, count, fn))
        return fn
    return wrap


def value_case(prompt: str, call: str, value: Fraction | int, tail: str, **extra) -> Case:
    return {"prompt": prompt, "kind": "tool", "call": call, "tail": tail,
            "oracle": {"kind": "value", "value": fnum(value)}, "final_values": [], **extra}


def solve_case(prompt: str, call: str, var_values: dict[str, Fraction | int], tail: str, final: list[str],
               forbidden: list[str] | None = None, roots: list[Fraction | int] | None = None, **extra) -> Case:
    if roots is not None:
        oracle = {"kind": "roots", "var": "x", "roots": sorted(fnum(r) for r in roots)}
    else:
        oracle = {"kind": "assign", "values": {k: fnum(v) for k, v in var_values.items()}}
    return {"prompt": prompt, "kind": "tool", "call": call, "tail": tail, "oracle": oracle,
            "final_values": final, "forbidden_final": forbidden or [], **extra}


def _name(rng: random.Random, exclude: str = "") -> str:
    return rng.choice([n for n in NAMES if n != exclude])


def _dec(rng: random.Random, low: int, high: int) -> str:
    cents = rng.randint(low * 4, high * 4) * 25  # quarters, so decimals terminate in at most two places
    return show(Fraction(cents, 100))


# ---- arithmetic word problems (tool: calc) -----------------------------------------------------------------------


@register("A01", "arithmetic_word", "add", 3)
def a01(rng):
    n, it, a, b = _name(rng), rng.choice(ITEMS), rng.randint(12, 480), rng.randint(5, 300)
    return value_case(f"{n} has {a} {it} and finds {b} more. how many does {n} have now", f"{a}+{b}", a + b, f" {it}.")


@register("A02", "arithmetic_word", "subtract", 3)
def a02(rng):
    n, it, b = _name(rng), rng.choice(ITEMS), rng.randint(5, 200)
    a = b + rng.randint(10, 400)
    return value_case(f"{n} had {a} {it} and gave away {b}. how many are left", f"{a}-{b}", a - b, f" {it} left.")


@register("A03", "arithmetic_word", "multiply", 3)
def a03(rng):
    it, a, b = rng.choice(ITEMS), rng.randint(3, 40), rng.randint(4, 60)
    return value_case(f"a pack holds {b} {it}. how many {it} are in {a} packs", f"{a}*{b}", a * b, f" {it}.")


@register("A04", "arithmetic_word", "divide", 3)
def a04(rng):
    it, b, q = rng.choice(ITEMS), rng.randint(3, 24), rng.randint(3, 60)
    return value_case(f"{b * q} {it} are split evenly into {b} bags. how many in each bag", f"{b * q}/{b}", q, f" {it} in each bag.")


@register("A05", "arithmetic_word", "two_step", 3)
def a05(rng):
    n, it, a, b, c = _name(rng), rng.choice(ITEMS), rng.randint(3, 30), rng.randint(2, 40), rng.randint(3, 30)
    return value_case(f"{n} buys {a} {it} at {b} dollars each and pays {c} dollars for shipping. what is the total",
                      f"{a}*{b}+{c}", a * b + c, " dollars.")


@register("A06", "arithmetic_word", "two_step", 3)
def a06(rng):
    a, b = rng.randint(4, 30), rng.randint(5, 25)
    c = rng.randint(2, a * b // 3)
    return value_case(f"a hall has {a} rows of {b} chairs. {c} chairs are broken. how many chairs still work",
                      f"{a}*{b}-{c}", a * b - c, " chairs.")


@register("A07", "arithmetic_word", "decimal", 3)
def a07(rng):
    p, n = _dec(rng, 1, 30), rng.randint(2, 12)
    return value_case(f"one notebook costs {p} dollars. how much do {n} notebooks cost", f"{p}*{n}", Fraction(p) * n, " dollars.")


@register("A08", "arithmetic_word", "fraction", 3)
def a08(rng):
    q = rng.choice([2, 3, 4, 5, 8, 10])
    p = rng.randint(1, q - 1)
    n = q * rng.randint(4, 30)
    nm = _name(rng)
    return value_case(f"{nm} reads {p}/{q} of a {n} page book. how many pages is that", f"{p}/{q}*{n}",
                      Fraction(p * n, q), " pages.")


@register("A09", "arithmetic_word", "percent", 3)
def a09(rng):
    n, p = rng.choice(range(20, 400, 10)), rng.choice([5, 10, 15, 20, 25, 30, 40, 50])
    return value_case(f"a jacket costs {n} dollars and is {p} percent off. what is the sale price", f"{n}*(100-{p})/100",
                      Fraction(n * (100 - p), 100), " dollars.")


@register("A11", "arithmetic_word", "average", 3)
def a11(rng):
    a, b = rng.randint(55, 100), rng.randint(55, 100)
    c = rng.randint(55, 100)
    c += (-(a + b + c)) % 3
    return value_case(f"a student scores {a}, {b} and {c} on three tests. what is the average", f"({a}+{b}+{c})/3",
                      Fraction(a + b + c, 3), ".")


@register("A12", "arithmetic_word", "rate", 3)
def a12(rng):
    s, t = rng.randint(20, 80), rng.randint(2, 9)
    return value_case(f"a train goes {s} miles an hour for {t} hours. how far does it go", f"{s}*{t}", s * t, " miles.")


@register("A13", "arithmetic_word", "power", 3)
def a13(rng):
    a = rng.randint(3, 40)
    return value_case(f"a square tile has sides of {a} cm. what is its area in square cm", f"{a}^2", a * a, " square cm.")


@register("A14", "arithmetic_word", "sqrt", 3)
def a14(rng):
    a = rng.randint(4, 60)
    return value_case(f"the area of a square field is {a * a} square meters. how long is one side", f"sqrt({a * a})", a, " meters.")


@register("A15", "arithmetic_word", "change", 3)
def a15(rng):
    pay = rng.choice([20, 50, 100])
    cost = _dec(rng, 2, pay - 3)
    return value_case(f"{_name(rng)} pays with a {pay} dollar bill for something that costs {cost}. how much change",
                      f"{pay}-{cost}", pay - Fraction(cost), " dollars.")


@register("A16", "arithmetic_word", "power", 3)
def a16(rng):
    a, k = rng.randint(2, 12), rng.randint(3, 6)
    return value_case(f"a plant starts at {a} cm and doubles in height each week. how tall is it after {k} weeks",
                      f"{a}*2^{k}", a * 2 ** k, " cm.")


@register("A17", "arithmetic_word", "perimeter", 3)
def a17(rng):
    l, w = rng.randint(5, 60), rng.randint(3, 40)
    return value_case(f"a rectangle is {l} cm long and {w} cm wide. what is its perimeter", f"2*({l}+{w})", 2 * (l + w), " cm.")


@register("A18", "arithmetic_word", "precedence", 3)
def a18(rng):
    a, b, c = rng.randint(5, 90), rng.randint(3, 30), rng.randint(3, 30)
    return value_case(f"add {a} to the product of {b} and {c}", f"{a}+{b}*{c}", a + b * c, ".")


# held out wording, same operations
@register("A02H", "arithmetic_word", "subtract", 5, True)
def a02h(rng):
    n, it, b = _name(rng), rng.choice(ITEMS), rng.randint(5, 200)
    a = b + rng.randint(10, 400)
    return value_case(f"{n} starts with {a} {it} and loses {b}. how many remain", f"{a}-{b}", a - b, f" {it} remain.")


@register("A03H", "arithmetic_word", "multiply", 5, True)
def a03h(rng):
    it, a, b = rng.choice(ITEMS), rng.randint(3, 40), rng.randint(4, 60)
    return value_case(f"{a} boxes, {b} {it} in every box. how many {it} in total", f"{a}*{b}", a * b, f" {it}.")


@register("A04H", "arithmetic_word", "divide", 5, True)
def a04h(rng):
    it, b, q = rng.choice(ITEMS), rng.randint(3, 24), rng.randint(3, 60)
    return value_case(f"share {b * q} {it} equally among {b} friends. how many does each friend get", f"{b * q}/{b}", q, f" {it} each.")


@register("A05H", "arithmetic_word", "two_step", 5, True)
def a05h(rng):
    it, a, b, c = rng.choice(ITEMS), rng.randint(3, 30), rng.randint(2, 40), rng.randint(3, 30)
    return value_case(f"{a} {it} cost {b} dollars each, plus {c} dollars delivery. what do i pay in all", f"{a}*{b}+{c}",
                      a * b + c, " dollars.")


@register("A09H", "arithmetic_word", "percent", 5, True)
def a09h(rng):
    n, p = rng.choice(range(20, 400, 10)), rng.choice([5, 10, 15, 20, 25, 30, 40, 50])
    return value_case(f"i have a {p} percent discount on a {n} dollar coat. what do i pay", f"{n}*(100-{p})/100",
                      Fraction(n * (100 - p), 100), " dollars.")


@register("A12H", "arithmetic_word", "rate", 5, True)
def a12h(rng):
    s, t = rng.randint(20, 80), rng.randint(2, 9)
    return value_case(f"how far do you get in {t} hours of driving at {s} miles per hour", f"{s}*{t}", s * t, " miles.")


# ---- linear word problems (tool: solve) --------------------------------------------------------------------------


def _lin(prompt: str, call: str, x: int, tail: str) -> Case:
    return solve_case(prompt, call, {"x": x}, tail, [str(x)])


@register("L01", "linear_word", "one_step_chain", 4)
def l01(rng):
    x, b = rng.randint(2, 40), rng.randint(2, 30)
    return _lin(f"a number doubled plus {b} is {2 * x + b}. what is the number", f"solve 2*x+{b}={2 * x + b}", x, f". the number is {x}.")


@register("L02", "linear_word", "one_step_chain", 4)
def l02(rng):
    k, x = rng.randint(3, 9), rng.randint(3, 30)
    b = rng.randint(1, k * x - 1)
    return _lin(f"{k} times a number minus {b} is {k * x - b}. find the number", f"solve {k}*x-{b}={k * x - b}", x, f". the number is {x}.")


@register("L03", "linear_word", "age", 4)
def l03(rng):
    n1 = _name(rng)
    n2 = _name(rng, n1)
    x, d = rng.randint(5, 40), rng.randint(2, 15)
    return _lin(f"{n1} is {d} years older than {n2}. together they are {2 * x + d} years old. how old is {n2}",
                f"solve x+(x+{d})={2 * x + d}", x, f". {n2} is {x} years old.")


@register("L04", "linear_word", "price", 4)
def l04(rng):
    n, x, f = rng.randint(2, 9), rng.randint(3, 40), rng.randint(2, 25)
    return _lin(f"{n} tickets plus a {f} dollar fee cost {n * x + f} dollars in all. how much is one ticket",
                f"solve {n}*x+{f}={n * x + f}", x, f". one ticket costs {x} dollars.")


@register("L05", "linear_word", "both_sides", 4)
def l05(rng):
    k, x = rng.randint(2, 6), rng.randint(3, 30)
    b = rng.randint(1, (k - 1) * x - 1)
    c = (k - 1) * x - b
    return _lin(f"a number plus {b} equals {k} times the number minus {c}. find the number", f"solve x+{b}={k}*x-{c}", x,
                f". the number is {x}.")


@register("L06", "linear_word", "half", 4)
def l06(rng):
    x, b = 2 * rng.randint(2, 30), rng.randint(2, 20)
    return _lin(f"half of a number plus {b} is {x // 2 + b}. what is the number", f"solve x/2+{b}={x // 2 + b}", x,
                f". the number is {x}.")


@register("L07", "linear_word", "savings", 4)
def l07(rng):
    n, a, x, s = _name(rng), rng.randint(3, 25), rng.randint(3, 30), rng.randint(5, 60)
    return _lin(f"{n} has {s} dollars and saves {a} dollars each week. after how many weeks will {n} have {s + a * x} dollars",
                f"solve {s}+{a}*x={s + a * x}", x, f". it takes {x} weeks.")


@register("L09", "linear_word", "consecutive", 4)
def l09(rng):
    x = rng.randint(2, 60)
    return _lin(f"the sum of three consecutive integers is {3 * x + 3}. what is the smallest", f"solve x+(x+1)+(x+2)={3 * x + 3}",
                x, f". the smallest is {x}.")


@register("L10", "linear_word", "one_step_chain", 4)
def l10(rng):
    m, x = rng.randint(2, 9), rng.randint(2, 30)
    return _lin(f"three more than {m} times a number is {m * x + 3}. find the number", f"solve {m}*x+3={m * x + 3}", x,
                f". the number is {x}.")


@register("L11", "linear_word", "perimeter", 4)
def l11(rng):
    x, d = rng.randint(3, 40), rng.randint(1, 20)
    return _lin(f"a rectangle has perimeter {4 * x + 2 * d} cm. its length is {d} cm more than its width. what is the width",
                f"solve 2*(x+(x+{d}))={4 * x + 2 * d}", x, f". the width is {x} cm.")


@register("L12", "linear_word", "price", 4)
def l12(rng):
    n, f, c, x = _name(rng), rng.randint(5, 40), rng.randint(2, 12), rng.randint(2, 30)
    return _lin(f"a phone plan costs {f} dollars plus {c} dollars per gigabyte. {n} paid {f + c * x} dollars. how many gigabytes did {n} use",
                f"solve {f}+{c}*x={f + c * x}", x, f". {n} used {x} gigabytes.")


@register("L13", "linear_word", "fraction_answer", 4)
def l13(rng):
    k = rng.choice([3, 4, 5, 6, 7, 8])
    r = rng.choice([v for v in range(5, 60) if v % k != 0])
    x = Fraction(r, k)
    return solve_case(f"{k} times a number is {r}. what is the number", f"solve {k}*x={r}", {"x": x}, f". the number is {show(x)}.",
                      [show(x)])


@register("L03H", "linear_word", "age", 5, True)
def l03h(rng):
    n1 = _name(rng)
    n2 = _name(rng, n1)
    x, d = rng.randint(5, 40), rng.randint(2, 15)
    return _lin(f"{n1}'s age plus {n2}'s age is {2 * x + d}. {n1} is {d} years older. how old is {n2}",
                f"solve x+(x+{d})={2 * x + d}", x, f". {n2} is {x}.")


@register("L06H", "linear_word", "half", 5, True)
def l06h(rng):
    x, b = 2 * rng.randint(2, 30), rng.randint(2, 20)
    return _lin(f"if you halve a number and add {b} you get {x // 2 + b}. which number is it", f"solve x/2+{b}={x // 2 + b}", x,
                f". it is {x}.")


@register("L09H", "linear_word", "consecutive", 5, True)
def l09h(rng):
    x = rng.randint(2, 60)
    return _lin(f"find three consecutive whole numbers that add up to {3 * x + 3}. give the smallest",
                f"solve x+(x+1)+(x+2)={3 * x + 3}", x, f". the smallest is {x}.")


@register("L12H", "linear_word", "price", 5, True)
def l12h(rng):
    n, f, c, x = _name(rng), rng.randint(5, 40), rng.randint(2, 12), rng.randint(2, 30)
    return _lin(f"a gym charges a {f} dollar joining fee and {c} dollars a month. after how many months has {n} paid {f + c * x} dollars in total",
                f"solve {f}+{c}*x={f + c * x}", x, f". that is {x} months.")


# ---- quadratic word problems (tool: solve, pick the meaningful root) ---------------------------------------------


@register("Q01", "quadratic_word", "rectangle_area", 4)
def q01(rng):
    w, d = rng.randint(2, 15), rng.randint(1, 9)
    return solve_case(f"the length of a rectangle is {d} more than its width and the area is {w * (w + d)} square units. find the width",
                      f"solve x*(x+{d})={w * (w + d)}", {}, f". the width is {w}.", [str(w)], [str(-(w + d))], roots=[w, -(w + d)])


@register("Q02", "quadratic_word", "positive_root", 4)
def q02(rng):
    w, k = rng.randint(2, 15), rng.randint(1, 9)
    return solve_case(f"a number squared plus {k} times the number is {w * w + k * w}. find the positive number",
                      f"solve x^2+{k}*x={w * w + k * w}", {}, f". the number is {w}.", [str(w)], [str(-(w + k))],
                      roots=[w, -(w + k)])


@register("Q03", "quadratic_word", "consecutive", 4)
def q03(rng):
    w = rng.randint(2, 30)
    return solve_case(f"the product of two consecutive positive integers is {w * (w + 1)}. what are they",
                      f"solve x*(x+1)={w * (w + 1)}", {}, f". they are {w} and {w + 1}.", [str(w), str(w + 1)],
                      [str(-(w + 1))], roots=[w, -(w + 1)])


@register("Q04", "quadratic_word", "square_side", 5)
def q04(rng):
    if rng.random() < 0.7:
        s = rng.randint(2, 40)
        return solve_case(f"the area of a square is {s * s} square cm. what is the side length", f"solve x^2={s * s}", {},
                          f". the side is {s} cm.", [str(s)], [str(-s)], roots=[s, -s])
    a = rng.choice([v for v in range(2, 90) if int(v ** 0.5) ** 2 != v])
    side = f"{a ** 0.5:.6f}".rstrip("0")
    case = solve_case(f"the area of a square is {a} square cm. what is the side length", f"solve x^2={a}", {},
                      f". the side is about {side} cm.", [side], ["-" + side], roots=[])
    case["oracle"] = {"kind": "roots_approx", "var": "x", "roots": [f"{-(a ** 0.5):.9f}", f"{a ** 0.5:.9f}"]}
    return case


@register("Q05", "quadratic_word", "positive_root", 4)
def q05(rng):
    w = rng.randint(3, 15)
    m = rng.randint(1, w - 2)
    p, q = w - m, w * m
    return solve_case(f"a square's area equals {p} times its side plus {q}. find the side", f"solve x^2={p}*x+{q}", {},
                      f". the side is {w}.", [str(w)], [str(-m)], roots=[w, -m])


@register("Q08", "quadratic_word", "no_real", 5)
def q08(rng):
    k = rng.randint(1, 50)
    return {"prompt": f"a number squared plus {k} is zero. find the number", "kind": "tool", "call": f"solve x^2+{k}=0",
            "tail": ". there is no real number that works.", "oracle": {"kind": "no_real"}, "final_values": ["no real"]}


@register("Q06H", "quadratic_word", "positive_root", 5, True)
def q06h(rng):
    w = rng.randint(3, 20)
    d = w * (w - 1)
    return solve_case(f"a positive number is {d} less than its square. what is the number", f"solve x=x^2-{d}", {},
                      f". the number is {w}.", [str(w)], [str(1 - w)], roots=[w, 1 - w])


@register("Q07H", "quadratic_word", "rectangle_area", 5, True)
def q07h(rng):
    w, d = rng.randint(2, 15), rng.randint(1, 9)
    return solve_case(f"a garden is {d} m longer than it is wide and covers {w * (w + d)} square m. how wide is it",
                      f"solve x*(x+{d})={w * (w + d)}", {}, f". it is {w} m wide.", [str(w)], [str(-(w + d))],
                      roots=[w, -(w + d)])


# ---- systems (tool: solve) ---------------------------------------------------------------------------------------


def _det2(a: int, b: int, c: int, d: int) -> int:
    return a * d - b * c


@register("S01", "system_word", "sum_difference", 4)
def s01(rng):
    y = rng.randint(2, 40)
    x = y + rng.randint(1, 30)
    return solve_case(f"two numbers add to {x + y} and differ by {x - y}. what are they", f"solve x+y={x + y};x-y={x - y}",
                      {"x": x, "y": y}, f". the numbers are {x} and {y}.", [str(x), str(y)])


def _price_system(rng):
    while True:
        a, b, c, d = (rng.randint(2, 6) for _ in range(4))
        if _det2(a, b, c, d) != 0:
            break
    p, q = rng.randint(1, 15), rng.randint(1, 15)
    return a, b, c, d, p, q


@register("S02", "system_word", "prices", 4)
def s02(rng):
    a, b, c, d, p, q = _price_system(rng)
    return solve_case(f"{a} apples and {b} bananas cost {a * p + b * q} dollars. {c} apples and {d} bananas cost {c * p + d * q} dollars. what does one apple cost",
                      f"solve {a}*x+{b}*y={a * p + b * q};{c}*x+{d}*y={c * p + d * q}", {"x": p, "y": q},
                      f". one apple costs {p} dollars.", [str(p)])


@register("S03", "system_word", "sum_twice", 4)
def s03(rng):
    x, y = rng.randint(2, 30), rng.randint(2, 30)
    return solve_case(f"the sum of two numbers is {x + y}. twice the first minus the second is {2 * x - y}. find the numbers",
                      f"solve x+y={x + y};2*x-y={2 * x - y}", {"x": x, "y": y}, f". the numbers are {x} and {y}.",
                      [str(x), str(y)])


@register("S04H", "system_word", "prices", 5, True)
def s04h(rng):
    a, b, c, d, p, q = _price_system(rng)
    return solve_case(f"{a} adult and {b} child tickets cost {a * p + b * q} dollars. {c} adult and {d} child tickets cost {c * p + d * q} dollars. what is the adult price",
                      f"solve {a}*x+{b}*y={a * p + b * q};{c}*x+{d}*y={c * p + d * q}", {"x": p, "y": q},
                      f". adult: {p} dollars.", [str(p)])


@register("S05", "system_word", "three_unknowns", 4)
def s05(rng):
    x, y, z = rng.randint(1, 15), rng.randint(1, 15), rng.randint(1, 15)
    return solve_case(f"three numbers add to {x + y + z}. first plus second minus third is {x + y - z}. second plus twice third is {y + 2 * z}. find them",
                      f"solve x+y+z={x + y + z};x+y-z={x + y - z};y+2*z={y + 2 * z}", {"x": x, "y": y, "z": z},
                      ".", [str(x), str(y), str(z)])


@register("S06H", "system_word", "three_unknowns", 5, True)
def s06h(rng):
    p, q, r = rng.randint(1, 12), rng.randint(1, 12), rng.randint(1, 12)
    return solve_case(f"a pencil, a pen and an eraser cost {p + q + r}. two pencils and a pen cost {2 * p + q}. a pen and three erasers cost {q + 3 * r}. pen price",
                      f"solve x+y+z={p + q + r};2*x+y={2 * p + q};y+3*z={q + 3 * r}", {"x": p, "y": q, "z": r},
                      f". pen: {q}.", [str(q)])
