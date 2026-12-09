"""Training-only templates for Stage 3 (not part of the locked test set).

These fill the gaps found by `tools/audit_stage3_tool_train_coverage.py`: every unit pair, `ans` after every tool, calc
functions (gcd, lcm, round, abs, pi), cubic and quartic solve/expand/factor, integer factoring, singular systems, true
and false statements, integrals of degree 0 and 4, and the failure tags the model must learn to word. They register into
the same REGISTRY as the test templates, so `build_stage3_tool_train.py` draws them like any other template, and every
row still passes the same checks (reference tool, independent oracle, decode constraint, token budget, locked hashes).

Importing this module from the test-set builder would change the locked set. Only the training builder imports it.
"""

from __future__ import annotations

import random
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

from reference.stage3_tools import run_tool_span
from tools.stage3_testset_oracle import UNIT_KIND, convert_value, definite_integral, fnum, poly_text
from tools.stage3_testset_templates import ITEMS, register, value_case
from tools.stage3_testset_templates2 import _star, poly_from_roots
from tools.stage3_testset_templates3 import REFUSAL_AFTER_TAG, _refuse  # noqa: F401

# ---- units ---------------------------------------------------------------------------------------------------------------------

UNIT_WORDS = {
    "mm": ("millimeter", "millimeters"), "cm": ("centimeter", "centimeters"), "m": ("meter", "meters"), "km": ("kilometer", "kilometers"),
    "in": ("inch", "inches"), "ft": ("foot", "feet"), "yd": ("yard", "yards"), "mi": ("mile", "miles"),
    "mg": ("milligram", "milligrams"), "g": ("gram", "grams"), "kg": ("kilogram", "kilograms"), "lb": ("pound", "pounds"),
    "oz": ("ounce", "ounces"), "s": ("second", "seconds"), "min": ("minute", "minutes"), "hr": ("hour", "hours"),
    "day": ("day", "days"), "wk": ("week", "weeks"), "yr": ("year", "years"), "ml": ("milliliter", "milliliters"),
    "l": ("liter", "liters"), "cup": ("cup", "cups"), "qt": ("quart", "quarts"), "gal": ("gallon", "gallons"),
    "mph": ("mph", "mph"), "kph": ("kph", "kph"), "c": ("celsius", "celsius"), "f": ("fahrenheit", "fahrenheit"), "k": ("kelvin", "kelvin"),
}
KIND_UNITS: dict[str, list[str]] = {}
for _unit, _kind in UNIT_KIND.items():
    KIND_UNITS.setdefault(_kind, []).append(_unit)
KIND_WEIGHT = {"length": 5, "mass": 4, "time": 5, "volume": 4, "speed": 2, "temperature": 3}
KIND_FRAME = {
    "length": ["a {noun} is {n} {s} long. how many {d} is that", "the road is {n} {s} long. what is that in {d}", "i walked {n} {s}. how many {d} is that"],
    "mass": ["the bag weighs {n} {s}. how many {d} is that", "a package is {n} {s}. what is that in {d}", "the fish weighs {n} {s}. how many {d} is that"],
    "time": ["the movie lasts {n} {s}. how many {d} is that", "the trip takes {n} {s}. what is that in {d}", "i slept for {n} {s}. how many {d} is that"],
    "volume": ["the jug holds {n} {s}. how many {d} is that", "i drank {n} {s} of water. what is that in {d}", "the tank holds {n} {s}. how many {d} is that"],
    "speed": ["a car goes {n} {s}. what is that in {d}", "the wind blows at {n} {s}. how many {d} is that"],
    "temperature": ["it is {n} degrees {s} outside. what is that in {d}", "the oven is at {n} {s}. what is that in {d}", "water is at {n} {s}. what is that in {d}"],
}
def _c(a: int) -> str:
    """Coefficient as written in a prompt: 1 is omitted."""
    return "" if a == 1 else str(a)


NOUNS = ["board", "rope", "ribbon", "road", "pipe", "wire", "path", "fence", "table", "hallway", "garden", "track"]


def _word(unit: str, n) -> str:
    return UNIT_WORDS[unit][0 if str(n) in ("1", "-1") else 1]


def _pick_pair(rng: random.Random, kind: str | None = None) -> tuple[str, str, str]:
    if kind is None:
        kinds, weights = zip(*KIND_WEIGHT.items())
        kind = rng.choices(kinds, weights)[0]
    source, target = rng.sample(KIND_UNITS[kind], 2)
    return kind, source, target


def _pick_value(rng: random.Random, kind: str, source: str, style: str):
    """A value to convert. Returns (text, Fraction)."""
    if kind == "temperature":
        n = rng.randint(-30, 120) if source != "k" else rng.randint(230, 400)
        return str(n), Fraction(n)
    if style == "decimal":
        n = Fraction(rng.randint(11, 399), 10)
        return f"{float(n):g}", n
    if style == "quarters":
        n = Fraction(rng.randint(1, 39), 4)
        return f"{float(n):g}", n
    n = rng.choice([rng.randint(2, 20), rng.randint(2, 120), rng.randint(2, 900)])
    return str(n), Fraction(n)


def _convert_row(rng: random.Random, template: str, style: str = "int", kind: str | None = None, abbreviations: bool = False,
                 path: str = "model", row_kind: str = "tool") -> dict:
    for _ in range(60):
        unit_kind, source, target = _pick_pair(rng, kind)
        text, value = _pick_value(rng, unit_kind, source, style)
        result = run_tool_span(f"conv {text} {source} {target}")
        if result.code != "OK":
            continue
        shown_result = result.detail.get("value")
        if shown_result is None or abs(shown_result) > 10 ** 7 or (shown_result != 0 and abs(shown_result) < Fraction(1, 10 ** 4)):
            continue
        s = source if abbreviations else _word(source, text)
        d = target if abbreviations else UNIT_WORDS[target][1]
        frames = KIND_FRAME[unit_kind]
        prompt_template = rng.choice(frames) if template == "frame" else template
        prompt = prompt_template.format(n=text, s=s, d=d, noun=rng.choice(NOUNS))
        exact = convert_value(value, source, target)
        case = {"prompt": prompt, "kind": row_kind, "call": f"conv {text} {source} {target}", "tail": ".",
                "oracle": {"kind": "value_unit", "value": fnum(exact), "unit": target}, "final_values": []}
        if row_kind == "typed":
            case["path"] = "front_end"
        return case
    raise RuntimeError("no convertible pair")


@register("RV01", "typed_convert", "all_pairs_words", 8)
def rv01(rng):
    return _convert_row(rng, rng.choice(["convert {n} {s} to {d}", "convert {n} {s} into {d}"]), row_kind="typed")


@register("RV02", "typed_convert", "all_pairs_abbreviations", 6)
def rv02(rng):
    return _convert_row(rng, rng.choice(["{n} {s} to {d}", "{n} {s} in {d}", "convert {n} {s} to {d}"]), abbreviations=True, row_kind="typed")


@register("RV03", "typed_convert", "all_pairs_how_many", 6)
def rv03(rng):
    return _convert_row(rng, rng.choice(["how many {d} are in {n} {s}", "how many {d} is {n} {s}", "what is {n} {s} in {d}"]), row_kind="typed")


@register("RV04", "convert_word", "all_kinds_word", 10)
def rv04(rng):
    return _convert_row(rng, "frame")


@register("RV05", "convert_word", "decimal_value", 5)
def rv05(rng):
    return _convert_row(rng, "frame", style="decimal")


@register("RV06", "convert_word", "quarter_values", 4)
def rv06(rng):
    return _convert_row(rng, "frame", style="quarters", kind=rng.choice(["length", "mass", "time", "volume"]))


@register("RV07", "convert_word", "temperature", 5)
def rv07(rng):
    return _convert_row(rng, "frame", kind="temperature")


@register("RV08", "convert_word", "speed", 3)
def rv08(rng):
    return _convert_row(rng, "frame", kind="speed")


# ---- follow-ups that use ans after every tool ----------------------------------------------------------------------------


def _prior_calc(rng):
    a, b = rng.randint(3, 400), rng.randint(3, 60)
    it = rng.choice(ITEMS)
    frame = rng.choice(["a pack holds {b} {it}. how many {it} are in {a} packs", "there are {b} {it} in every box. how many {it} are in {a} boxes",
                        "each bag has {b} {it}. how many {it} do {a} bags have", "{a} kids get {b} {it} each. how many {it} is that"])
    return (frame.format(a=a, b=b, it=it), f"<calc>{a}*{b}</calc>{a * b} {it}.", a * b, None)


def _prior_square(rng):
    m = rng.randint(3, 60)
    frame = rng.choice(["what is {m}*{m}", "what is {m} times {m}", "multiply {m} by itself", "what is {m} squared", "a square has side {m}. what is its area",
                        "calculate {m}*{m}"])
    return (frame.format(m=m), f"<calc>{m}*{m}</calc>{m * m}.", m * m, m)


def _prior_solve(rng):
    x, b = rng.randint(2, 300), rng.randint(2, 90)
    frame = rng.choice(["a number plus {b} is {c}. what is the number", "i add {b} to a number and get {c}. what is the number",
                        "when {b} is added to a number the total is {c}. find the number", "a number increased by {b} equals {c}. what is it"])
    return (frame.format(b=b, c=x + b), f"<calc>solve x+{b}={x + b}</calc>x={x}. the number is {x}.", x, None)


def _prior_convert(rng):
    feet = rng.randint(2, 300)
    frame = rng.choice(["convert {i} inches to feet", "how many feet are in {i} inches", "{i} inches is how many feet", "what is {i} inches in feet"])
    return (frame.format(i=feet * 12), f"<calc>conv {feet * 12} in ft</calc>{feet} ft.", feet, "ft")


def _prior_integral(rng):
    k, b = rng.randint(2, 40), rng.randint(2, 12)
    value = definite_integral([Fraction(0), Fraction(k)], Fraction(0), Fraction(b))
    if value.denominator != 1:
        return _prior_solve(rng)
    frame = rng.choice(["integrate {k}x from 0 to {b}", "find the area under y={k}x from 0 to {b}", "what is the integral of {k}x from 0 to {b}"])
    return (frame.format(k=k, b=b), f"<calc>int {k}x,0,{b}</calc>{int(value)}.", int(value), None)


def _prior_evaluate(rng):
    a, x = rng.randint(2, 30), rng.randint(2, 60)
    return (rng.choice([f"evaluate {a}x+1 when x={x}", f"what is {a}x+1 if x={x}", f"find {a}x+1 when x is {x}"]), f"<calc>at {a}x+1,x={x}</calc>{a * x + 1}.", a * x + 1, None)


PRIORS = [_prior_calc, _prior_solve, _prior_convert, _prior_integral, _prior_evaluate]


def _follow(rng, prompt: str, call: str, oracle: dict, kind_name: str, prior, tail: str = "."):
    user0, bot0, r, _ = prior
    case = {"prompt": prompt, "kind": "followup", "call": call, "tail": tail, "oracle": oracle, "final_values": [],
            "history": [(user0, bot0)], "followup_kind": kind_name, "previous_result": r}
    return case


def _a_prior(rng, small: bool = False):
    while True:
        prior = rng.choice(PRIORS)(rng)
        if prior[2] < (60 if small else 10 ** 6):
            return prior


@register("RF01", "followup", "ans_arithmetic_any_prior", 12)
def rf01(rng):
    prior = _a_prior(rng)
    r = prior[2]
    k = rng.randint(2, 9)
    op, call, value = rng.choice([
        (f"now multiply that by {k}", f"ans*{k}", r * k), (f"add {k} to that", f"ans+{k}", r + k), ("double that", "ans*2", r * 2),
        ("what is that squared", "ans^2", r * r), (f"take {k} away from it", f"ans-{k}", r - k), (f"and times {k}?", f"ans*{k}", r * k),
        ("triple it", "ans*3", r * 3), (f"how much is that plus {k}", f"ans+{k}", r + k)])
    return _follow(rng, op, call, {"kind": "value", "value": fnum(value)}, "arithmetic", prior)


@register("RF02", "followup", "ans_into_convert", 5)
def rf02(rng):
    prior = _prior_convert(rng)
    feet = prior[2]
    target = rng.choice(["in", "yd", "m", "cm"])
    value = convert_value(feet, "ft", target)
    word = UNIT_WORDS[target][1]
    prompt = rng.choice([f"and in {word}?", f"now convert that to {word}", f"how many {word} is that"])
    return _follow(rng, prompt, f"conv ans ft {target}", {"kind": "value_unit", "value": fnum(value), "unit": target}, "convert_that", prior)


@register("RF03", "followup", "ans_into_solve", 5)
def rf03(rng):
    prior = _a_prior(rng)
    r = prior[2]
    for _ in range(40):
        k, b = rng.randint(2, 9), rng.randint(1, 20)
        if r > b and (r - b) % k == 0:
            x = (r - b) // k
            prompt = rng.choice([f"now solve {k}x+{b}=that", f"solve {k}x+{b} equals that", f"what x makes {k}x+{b} equal to that"])
            return _follow(rng, prompt, f"solve {k}*x+{b}=ans", {"kind": "assign", "values": {"x": fnum(x)}}, "solve_for_that", prior,
                           f". x is {x}.")
    return rf01(rng)


@register("RF04", "followup", "ans_into_evaluate", 4)
def rf04(rng):
    prior = _a_prior(rng, small=True)
    r = prior[2]
    a, b = rng.randint(2, 5), rng.randint(1, 9)
    prompt = rng.choice([f"evaluate {a}x+{b} when x is that", f"what is {a}x+{b} if x is that number", f"plug that into {a}x+{b}"])
    return _follow(rng, prompt, f"at {a}*x+{b},x=ans", {"kind": "value", "value": fnum(a * r + b)}, "evaluate_at_that", prior)


@register("RF05", "followup", "ans_into_integral", 4)
def rf05(rng):
    prior = _a_prior(rng, small=True)
    r = prior[2]
    k = rng.randint(1, 4)
    value = definite_integral([Fraction(0), Fraction(0), Fraction(k)], Fraction(0), Fraction(r))
    prompt = rng.choice([f"integrate {k}x^2 from 0 to that", f"now find the area under y={k}x^2 from 0 to that"])
    case = _follow(rng, prompt, f"integrate {k}*x^2,0,ans", {"kind": "value", "value": fnum(value)}, "integrate_to_that", prior)
    return case


@register("RF06", "followup", "ans_into_expand", 4)
def rf06(rng):
    prior = _a_prior(rng, small=True)
    r = prior[2]
    prompt = rng.choice(["expand (x+that)^2", "now expand (x+that)(x+that)", "multiply out (x+that)^2"])
    return _follow(rng, prompt, "expand (x+ans)^2", {"kind": "poly", "coeffs": [fnum(r * r), fnum(2 * r), 1]}, "expand_with_that", prior)


@register("RF07", "followup", "ans_into_factor", 4)
def rf07(rng):
    prior = _prior_square(rng)
    m = prior[3]
    prompt = rng.choice(["factor x^2 minus that", "now factor x^2-that", "factor x squared minus that number"])
    oracle = {"kind": "factored", "coeffs": [fnum(-m * m), 0, 1], "factor_count": 2}
    return _follow(rng, prompt, "factor x^2-ans", oracle, "factor_with_that", prior)


@register("RF08", "followup", "ans_after_non_number", 6)
def rf08(rng):
    """The earlier answer was an expression or several roots, so `ans` is an error and the model words a refusal."""
    a, b = rng.randint(1, 40), rng.randint(1, 40)
    if rng.random() < 0.5:
        prior = (rng.choice([f"expand (x+{a})(x+{b})", f"multiply out (x+{a})(x+{b})"]),
                 f"<calc>expand (x+{a})(x+{b})</calc>{poly_text([a * b, a + b, 1])}.", 0, None)
    else:
        if a == b:
            return rf08(rng)
        prior = (rng.choice([f"solve x^2-{a + b}x+{a * b}=0", f"find the roots of x^2-{a + b}x+{a * b}"]),
                 f"<calc>solve x^2-{a + b}x+{a * b}=0</calc>x={min(a, b)} or x={max(a, b)}.", 0, None)
    prompt = rng.choice(["double that", "now multiply that by 3", "add 5 to that", "what is that squared", "and half of it?"])
    call = {"double that": "ans*2", "now multiply that by 3": "ans*3", "add 5 to that": "ans+5", "what is that squared": "ans^2", "and half of it?": "ans/2"}[prompt]
    case = _refuse(prompt, "NOTOOL", "ans_not_a_number", probe_call=call)
    case["history"] = [(prior[0], prior[1])]
    return case


# ---- calc functions and forms --------------------------------------------------------------------------------------------------


@register("RC01", "arithmetic_word", "gcd", 6)
def rc01(rng):
    g, u, v = rng.randint(2, 15), rng.randint(2, 12), rng.randint(2, 12)
    a, b = g * u, g * v
    value = int(run_tool_span(f"gcd({a},{b})").injected_text)
    prompt = rng.choice([f"what is the gcd of {a} and {b}", f"greatest common divisor of {a} and {b}", f"find the greatest common factor of {a} and {b}",
                         f"gcd of {a} and {b}", f"what is the biggest number that divides both {a} and {b}"])
    return value_case(prompt, f"gcd({a},{b})", value, ".")


@register("RC02", "arithmetic_word", "lcm", 6)
def rc02(rng):
    a, b = rng.randint(2, 24), rng.randint(2, 24)
    value = int(run_tool_span(f"lcm({a},{b})").injected_text)
    prompt = rng.choice([f"what is the lcm of {a} and {b}", f"least common multiple of {a} and {b}", f"find the lowest common multiple of {a} and {b}",
                         f"lcm of {a} and {b}", f"two buses leave together and then every {a} and {b} minutes. when do they leave together next"])
    return value_case(prompt, f"lcm({a},{b})", value, ".")


def _round_half_up(text: str, places: int) -> Fraction:
    return Fraction(Decimal(text).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


@register("RC03", "arithmetic_word", "round", 6)
def rc03(rng):
    places = rng.randint(0, 3)
    whole = rng.randint(1, 500)
    decimals = rng.randint(10 ** 3, 10 ** 4 - 1)
    text = f"{whole}.{decimals}"
    value = _round_half_up(text, places)
    if places == 0:
        prompt = rng.choice([f"round {text} to the nearest whole number", f"round {text} to a whole number"])
        call = f"round({text})"
    else:
        word = {1: "one decimal place", 2: "two decimal places", 3: "three decimal places"}[places]
        prompt = rng.choice([f"round {text} to {word}", f"what is {text} rounded to {word}", f"round {text} to {places} decimal places"])
        call = f"round({text},{places})"
    return value_case(prompt, call, value, ".")


@register("RC04", "arithmetic_word", "abs", 5)
def rc04(rng):
    a, b = rng.randint(3, 90), rng.randint(2, 60)
    if rng.random() < 0.5:
        return value_case(rng.choice([f"what is the absolute value of -{a}", f"absolute value of -{a}", f"find |-{a}|"]), f"abs(-{a})", a, ".")
    prompt = rng.choice([f"how far apart are -{a} and {b} on the number line", f"what is the distance between -{a} and {b}"])
    return value_case(prompt, f"abs(-{a}-{b})", a + b, ".")


@register("RC05", "arithmetic_word", "nested_brackets", 6)
def rc05(rng):
    a, b, c, d = rng.randint(2, 30), rng.randint(2, 30), rng.randint(10, 40), rng.randint(2, 9)
    form = rng.choice(["(a+b)*(c-d)", "(a+b)*c-d", "a*(b+c)-d", "(a-b)*(c+d)"])
    calls = {"(a+b)*(c-d)": (f"({a}+{b})*({c}-{d})", (a + b) * (c - d)), "(a+b)*c-d": (f"({a}+{b})*{c}-{d}", (a + b) * c - d),
             "a*(b+c)-d": (f"{a}*({b}+{c})-{d}", a * (b + c) - d), "(a-b)*(c+d)": (f"({a}-{b})*({c}+{d})", (a - b) * (c + d))}
    call, value = calls[form]
    prompt = rng.choice([f"what is {call}", f"calculate {call}", f"{call}"])
    case = value_case(prompt, call, value, ".")
    case["kind"], case["path"] = "typed", "front_end"
    return case


@register("RC06", "arithmetic_word", "pi", 6)
def rc06(rng):
    r = rng.randint(2, 300)
    pi = Fraction(314159265, 10 ** 8)
    if rng.random() < 0.5:
        prompt = rng.choice([f"a circle has radius {r}. what is its circumference, using pi", f"find the circumference of a circle with radius {r}"])
        return value_case(prompt, f"2*pi*{r}", 2 * pi * r, ".")
    prompt = rng.choice([f"a circle has radius {r}. what is its area, using pi", f"find the area of a circle with radius {r}"])
    return value_case(prompt, f"pi*{r}^2", pi * r * r, ".")


@register("RC07", "arithmetic_word", "rounded_division", 6)
def rc07(rng):
    a, b = rng.randint(2, 99), rng.choice([3, 6, 7, 9, 11, 12, 13])
    if a % b == 0:
        return rc07(rng)
    prompt = rng.choice([f"what is {a} divided by {b}", f"split {a} evenly into {b} parts. how much is each part", f"{a} shared among {b} people is how much each"])
    return value_case(prompt, f"{a}/{b}", Fraction(a, b), ".")


# ---- solve, expand, factor and integrate gaps ---------------------------------------------------------------------------------


def _roots_poly(roots):
    return [fnum(c) for c in poly_from_roots(roots, 1)]


@register("RS01", "linear_word", "cubic_typed", 5)
def rs01(rng):
    roots = sorted(rng.sample([-4, -3, -2, -1, 1, 2, 3, 4, 5], 3))
    shown = poly_text([int(c) for c in poly_from_roots(roots, 1)])
    prompt = rng.choice([f"solve {shown}=0", f"find the roots of {shown}", f"solve {shown}"])
    return {"prompt": prompt, "kind": "typed", "path": "front_end", "call": f"solve {_star(shown)}=0", "tail": ".",
            "oracle": {"kind": "roots", "var": "x", "roots": [fnum(r) for r in roots]}, "final_values": []}


@register("RS02", "linear_word", "quartic_typed", 5)
def rs02(rng):
    """Quartics whose call and answer fit the 45-token reply cap: even answers, or four small roots of a biquadratic."""
    kind = rng.choice(["four_small", "plus_minus", "two_real"])
    if kind == "four_small":
        p, q = rng.sample([1, 2, 3], 2)
        roots = sorted([-p, p, -q, q])
    elif kind == "plus_minus":
        p = rng.randint(2, 6)
        roots = [-p, p]
    else:
        p, q = rng.randint(1, 5), rng.randint(2, 7)
        roots = [-p, p]
    if kind == "four_small":
        poly = poly_from_roots(roots, 1)
    elif kind == "plus_minus":
        poly = [Fraction(-(p ** 4)), 0, 0, 0, Fraction(1)]
    else:
        poly = [Fraction(-(p * p) * q), 0, Fraction(q - p * p), 0, Fraction(1)]  # (x^2-p^2)(x^2+q)
    shown = poly_text([int(c) for c in poly])
    prompt = rng.choice([f"solve {shown}=0", f"find the roots of {shown}", f"solve {shown}=0 for x"])
    return {"prompt": prompt, "kind": "typed", "path": "front_end", "call": f"solve {_star(shown)}=0", "tail": ".",
            "oracle": {"kind": "roots", "var": "x", "roots": [fnum(r) for r in roots]}, "final_values": []}


@register("RS03", "linear_word", "cubic_one_real_root", 4)
def rs03(rng):
    r, b, c = rng.randint(-4, 5), rng.randint(0, 3), rng.randint(3, 8)
    coefficients = [-r * c, c - r * b, b - r, 1]
    if b * b - 4 * c >= 0:
        return rs03(rng)
    shown = poly_text(coefficients)
    return {"prompt": f"solve {shown}=0", "kind": "typed", "path": "front_end", "call": f"solve {_star(shown)}=0", "tail": ".",
            "oracle": {"kind": "roots", "var": "x", "roots": [fnum(r)]}, "final_values": []}


@register("RS04", "system_word", "singular_systems", 6)
def rs04(rng):
    a, b = rng.randint(1, 12), rng.randint(2, 60)
    k = rng.randint(2, 6)
    if rng.random() < 0.5:
        prompt = rng.choice([f"solve {_c(a)}x+y={b} and {k * a}x+{k}y={k * b}", f"x and y satisfy {_c(a)}x+y={b} and {k * a}x+{k}y={k * b}. find them"])
        return {"prompt": prompt, "kind": "tool", "call": f"solve {a}*x+y={b};{k * a}*x+{k}*y={k * b}", "tail": ". many answers.",
                "oracle": {"kind": "none"}, "final_values": []}
    prompt = rng.choice([f"solve {_c(a)}x+y={b} and {_c(a)}x+y={b + k}", f"x and y satisfy {_c(a)}x+y={b} and {_c(a)}x+y={b + k}. find them"])
    return {"prompt": prompt, "kind": "tool", "call": f"solve {a}*x+y={b};{a}*x+y={b + k}", "tail": ". no answer.",
            "oracle": {"kind": "none"}, "final_values": []}


@register("RS05", "system_word", "true_false", 5)
def rs05(rng):
    a, b = rng.randint(2, 60), rng.randint(2, 60)
    true = rng.random() < 0.5
    c = a * b if true else a * b + rng.randint(1, 9)
    prompt = rng.choice([f"is {a}*{b}={c}", f"check whether {a}*{b}={c}", f"is it true that {a}*{b} equals {c}"])
    return {"prompt": prompt, "kind": "tool", "call": f"solve {a}*{b}={c}", "tail": ". yes." if true else ". no.",
            "oracle": {"kind": "none"}, "final_values": []}


@register("RS10", "system_word", "sum_difference_word", 12)
def rs10(rng):
    y = rng.randint(2, 35)
    x = y + rng.randint(1, 25)
    s, d = x + y, x - y
    prompt = rng.choice([
        f"two numbers add to {s} and differ by {d}. what are they",
        f"Two numbers add to {s} and differ by {d}. what are they.",
        f"the sum of two numbers is {s} and their difference is {d}. find them",
        f"two values add up to {s} and have a difference of {d}. find both numbers",
    ])
    return {
        "prompt": prompt,
        "kind": "tool",
        "call": f"solve x+y={s};x-y={d}",
        "tail": f". {x} and {y}.",
        "oracle": {"kind": "assign", "values": {"x": str(x), "y": str(y)}},
        "final_values": [str(x), str(y)],
    }


@register("RS11", "system_word", "sum_twice_word", 10)
def rs11(rng):
    x, y = rng.randint(2, 25), rng.randint(2, 25)
    s = x + y
    diff = 2 * x - y
    prompt = rng.choice([
        f"the sum of two numbers is {s}. twice the first minus the second is {diff}. find the numbers",
        f"two numbers sum to {s}. twice the first minus the second is {diff}. what are they",
        f"the sum of x and y is {s}, and 2x - y = {diff}. find the numbers",
    ])
    return {
        "prompt": prompt,
        "kind": "tool",
        "call": f"solve x+y={s};2*x-y={diff}",
        "tail": f". {x} and {y}.",
        "oracle": {"kind": "assign", "values": {"x": str(x), "y": str(y)}},
        "final_values": [str(x), str(y)],
    }


@register("RS12", "system_word", "prices_2x2_word", 12)
def rs12(rng):
    while True:
        a, b, c, d = (rng.randint(2, 5) for _ in range(4))
        if a * d - b * c != 0:
            break
    p, q = rng.randint(2, 12), rng.randint(2, 12)
    tot1 = a * p + b * q
    tot2 = c * p + d * q
    item1 = rng.choice(["apple", "ticket", "pen", "shirt", "book", "muffin"])
    item2 = rng.choice(["banana", "pass", "pencil", "hat", "pen", "juice"])
    if item1 == item2:
        item2 = "snack"
    prompt = rng.choice([
        f"{a} {item1}s and {b} {item2}s cost {tot1}. {c} {item1}s and {d} {item2}s cost {tot2}. what does one {item1} cost",
        f"{a} {item1}s and {b} {item2}s cost {tot1}. {c} {item1}s and {d} {item2}s cost {tot2}. price of {item1}",
    ])
    return {
        "prompt": prompt,
        "kind": "tool",
        "call": f"solve {a}x+{b}y={tot1};{c}x+{d}y={tot2}",
        "tail": f". {p}.",
        "oracle": {"kind": "assign", "values": {"x": str(p), "y": str(q)}},
        "final_values": [str(p)],
    }


@register("RS13", "system_word", "three_unknowns_word", 10)
def rs13(rng):
    x, y, z = rng.randint(1, 10), rng.randint(1, 10), rng.randint(1, 10)
    s1 = x + y + z
    s2 = x + y - z
    s3 = y + 2 * z
    prompt = rng.choice([
        f"three numbers add to {s1}. first plus second minus third is {s2}. second plus twice third is {s3}. find them",
        f"three numbers sum to {s1}. first plus second minus third is {s2}. second plus 2 third is {s3}. find them",
    ])
    return {
        "prompt": prompt,
        "kind": "tool",
        "call": f"solve x+y+z={s1};x+y-z={s2};y+2z={s3}",
        "tail": f". {x}, {y}, {z}.",
        "oracle": {"kind": "assign", "values": {"x": str(x), "y": str(y), "z": str(z)}},
        "final_values": [str(x), str(y), str(z)],
    }


@register("RE01", "typed_expand", "cubic_product", 5)
def re01(rng):
    r = [rng.choice([x for x in range(-9, 10) if x]) for _ in range(3)]
    shown = "".join(f"(x{'+' if v > 0 else '-'}{abs(v)})" for v in r)
    poly = poly_from_roots([-v for v in r], 1)
    prompt = rng.choice([f"expand {shown}", f"multiply out {shown}", shown])
    return {"prompt": prompt, "kind": "typed", "path": "front_end", "call": f"expand {_star(shown)}", "tail": ".",
            "oracle": {"kind": "poly", "coeffs": [fnum(c) for c in poly]}, "final_values": []}


@register("RE02", "typed_expand", "quartic_forms", 5)
def re02(rng):
    a = rng.randint(1, 9)
    b = rng.choice([-9, -8, -7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    if rng.random() < 0.5:
        shown = f"(x{'+' if b > 0 else '-'}{abs(b)})^4"
        poly = poly_from_roots([-b] * 4, 1)
    else:
        shown = f"(x^2+{a})(x^2{'+' if b > 0 else '-'}{abs(b)})"
        poly = [Fraction(a * b), 0, Fraction(a + b), 0, Fraction(1)]
    return {"prompt": rng.choice([f"expand {shown}", shown]), "kind": "typed", "path": "front_end", "call": f"expand {_star(shown)}", "tail": ".",
            "oracle": {"kind": "poly", "coeffs": [fnum(c) for c in poly]}, "final_values": []}


@register("RE03", "typed_expand", "two_variables", 5)
def re03(rng):
    a, b = rng.randint(2, 12), rng.randint(2, 12)
    shown = rng.choice(["(x+y)^2", f"(x+{a}y)(x-y)", "(x-y)^3", f"({a}x+y)(x+{b}y)", "(x+y)(x-y)", f"(x+{a}y)^2", f"({a}x-{b}y)(x+y)", f"(x-{a}y)(x-{b}y)",
                        "(x+y)^3", f"({a}x+{b}y)^2"])
    return {"prompt": rng.choice([f"expand {shown}", f"multiply out {shown}"]), "kind": "typed", "path": "front_end",
            "call": f"expand {_star(shown)}", "tail": ".", "oracle": {"kind": "none"}, "final_values": []}


@register("RG01", "typed_factor", "cubic_roots", 5)
def rg01(rng):
    roots = rng.sample([-4, -3, -2, -1, 1, 2, 3, 4], 3)
    poly = poly_from_roots(roots, rng.choice([1, 1, 2]))
    shown = poly_text([int(c) for c in poly])
    return {"prompt": rng.choice([f"factor {shown}", f"factorise {shown}"]), "kind": "typed", "path": "front_end", "call": f"factor {_star(shown)}",
            "tail": ".", "oracle": {"kind": "factored", "coeffs": [fnum(c) for c in poly], "factor_count": 3}, "final_values": []}


@register("RG02", "typed_factor", "quartic", 4)
def rg02(rng):
    kind = rng.choice(["four_small", "difference", "square_pair", "two_real_one_quadratic"])
    if kind == "two_real_one_quadratic":
        p, q, k = rng.randint(1, 5), rng.randint(1, 5), rng.randint(1, 5)
        base = poly_from_roots([p, -q], 1)  # (x-p)(x+q)
        poly = [base[0] * k, base[1] * k, base[2] * k + base[0], base[1], base[2]]  # times (x^2+k)
        poly = [Fraction(v) for v in poly]
        poly = [poly[0], poly[1], poly[2] + 0, poly[3] + 0, poly[4]]
    elif kind == "four_small":
        p, q = rng.sample([1, 2, 3], 2)
        poly = poly_from_roots([-p, p, -q, q], 1)
    elif kind == "difference":
        a = rng.randint(2, 9)
        poly = [Fraction(-a ** 4), 0, 0, 0, Fraction(1)]
    else:
        p = rng.randint(1, 4)
        poly = poly_from_roots([-p, -p, p, p], 1)
    shown = poly_text([int(c) for c in poly])
    return {"prompt": rng.choice([f"factor {shown}", f"factorise {shown}", f"factor {shown} completely"]), "kind": "typed", "path": "front_end",
            "call": f"factor {_star(shown)}", "tail": ".", "oracle": {"kind": "factored", "coeffs": [fnum(c) for c in poly]}, "final_values": []}


@register("RG03", "typed_factor", "integer", 6)
def rg03(rng):
    n = rng.choice([rng.randint(12, 99), rng.randint(100, 999), rng.randint(1000, 9999)])
    prompt = rng.choice([f"factor {n}", f"prime factorization of {n}", f"what are the prime factors of {n}", f"factorise {n}"])
    return {"prompt": prompt, "kind": "typed", "path": "front_end", "call": f"factor {n}", "tail": ".", "oracle": {"kind": "none"}, "final_values": []}


@register("RG04", "typed_factor", "irreducible", 4)
def rg04(rng):
    b, c = rng.randint(0, 9), rng.randint(5, 60)
    if b * b - 4 * c >= 0:
        return rg04(rng)
    poly = [Fraction(c), Fraction(b), Fraction(1)]
    shown = poly_text([int(x) for x in poly])
    return {"prompt": f"factor {shown}", "kind": "typed", "path": "front_end", "call": f"factor {_star(shown)}", "tail": ". it does not factor.",
            "oracle": {"kind": "poly", "coeffs": [fnum(x) for x in poly]}, "final_values": []}


@register("RG05", "typed_factor", "repeated", 4)
def rg05(rng):
    a = rng.choice([x for x in range(-12, 13) if x])
    power = rng.choice([2, 2, 3])
    poly = poly_from_roots([-a] * power, 1)
    shown = poly_text([int(c) for c in poly])
    return {"prompt": f"factor {shown}", "kind": "typed", "path": "front_end", "call": f"factor {_star(shown)}", "tail": ".",
            "oracle": {"kind": "factored", "coeffs": [fnum(c) for c in poly]}, "final_values": []}


def _integral_case(rng, coefficients, definite: bool, prompt_fmt: str) -> dict:
    shown = poly_text(coefficients)
    if definite:
        low = rng.randint(-2, 3)
        high = low + rng.randint(1, 4)
        value = definite_integral([Fraction(c) for c in coefficients], Fraction(low), Fraction(high))
        return {"prompt": prompt_fmt.format(p=shown, a=low, b=high), "kind": "typed", "path": "front_end",
                "call": f"integrate {_star(shown)},{low},{high}", "tail": ".", "oracle": {"kind": "value", "value": fnum(value)}, "final_values": []}
    return {"prompt": prompt_fmt.format(p=shown), "kind": "typed", "path": "front_end", "call": f"integrate {_star(shown)}", "tail": ".",
            "oracle": {"kind": "antiderivative", "integrand": [fnum(c) for c in coefficients]}, "final_values": []}


@register("RI01", "typed_integral", "constant_integrand", 5)
def ri01(rng):
    k = rng.choice([v for v in range(-60, 100) if v not in (0, 1)])
    if rng.random() < 0.5:
        return _integral_case(rng, [k], False, rng.choice(["integrate {p}", "what is the integral of {p}"]))
    return _integral_case(rng, [k], True, rng.choice(["integrate {p} from {a} to {b}", "find the area under y={p} from {a} to {b}"]))


@register("RI02", "typed_integral", "degree_four", 5)
def ri02(rng):
    """Degree four with one to three terms and small coefficients, so the call and the decimal answer fit the reply cap."""
    terms = rng.sample([0, 1, 2, 3], rng.randint(0, 2))
    coefficients = [0, 0, 0, 0, rng.randint(1, 6)]
    for power in terms:
        coefficients[power] = rng.choice([-3, -2, -1, 1, 2, 3, 4])
    definite = rng.random() < 0.4
    return _integral_case(rng, coefficients, definite, "integrate {p} from {a} to {b}" if definite else rng.choice(["integrate {p}", "antiderivative of {p}", "find the integral of {p}"]))


@register("RS06", "linear_word", "irrational_roots", 5)
def rs06(rng):
    """Roots that are not whole numbers: the tool rounds them to six places (flagged approximate), and the reply must still fit."""
    n = rng.choice([v for v in range(2, 60) if int(v ** 0.5) ** 2 != v])
    shown = rng.choice([f"x^2={n}", f"x^2-{n}=0"])
    root = Fraction(round(n ** 0.5 * 10 ** 6), 10 ** 6)
    return {"prompt": rng.choice([f"solve {shown}", f"find x if {shown}", f"what is x when {shown}"]), "kind": "typed", "path": "front_end", "call": f"solve {shown}",
            "tail": ".", "oracle": {"kind": "roots_approx", "var": "x", "roots": [fnum(-root), fnum(root)]}, "final_values": []}


# ---- failures the model must word (try, read the tag, refuse) --------------------------------------------------------------


@register("RX01", "tool_error", "whole_number_needed", 4)
def rx01(rng):
    a, b = rng.randint(2, 99), rng.randint(2, 99)
    fn = rng.choice(["gcd", "lcm"])
    prompt = rng.choice([f"what is the {fn} of {a}.5 and {b}", f"{fn} of {a}.5 and {b}", f"find the {fn} of {b} and {a}.5"])
    if "find the" in prompt:
        return _refuse(prompt, "NOTOOL", "needs_whole_numbers", probe_call=f"{fn}({b},{a}.5)")
    return _refuse(prompt, "NOTOOL", "needs_whole_numbers", probe_call=f"{fn}({a}.5,{b})")


@register("RX02", "tool_error", "factor_decimal", 4)
def rx02(rng):
    a = rng.randint(2, 999)
    d = rng.choice(["5", "25", "75", "2", "4"])
    return _refuse(rng.choice([f"factor {a}.{d}", f"prime factorization of {a}.{d}", f"factorise {a}.{d}"]), "NOTOOL", "factor_decimal",
                   probe_call=f"factor {a}.{d}")


@register("RX03", "tool_error", "unknown_unit", 5)
def rx03(rng):
    n = rng.randint(2, 90)
    unit = rng.choice(["parsecs", "furlongs", "cubits", "leagues", "stones", "acres", "hertz", "bytes"])
    target = rng.choice(["feet", "meters", "pounds", "inches"])
    code = {"parsecs": "pc", "furlongs": "fur", "cubits": "cu", "leagues": "lg", "stones": "st", "acres": "ac", "hertz": "hz", "bytes": "b"}[unit]
    tcode = {"feet": "ft", "meters": "m", "pounds": "lb", "inches": "in"}[target]
    return _refuse(f"convert {n} {unit} to {target}", "NOTOOL", "unknown_unit", probe_call=f"conv {n} {code} {tcode}")


@register("RX04", "tool_error", "units_do_not_match", 5)
def rx04(rng):
    n = rng.randint(2, 90)
    (k1, k2) = rng.sample(["length", "mass", "time", "volume"], 2)
    s, d = rng.choice(KIND_UNITS[k1]), rng.choice(KIND_UNITS[k2])
    return _refuse(rng.choice([f"convert {n} {UNIT_WORDS[s][1]} to {UNIT_WORDS[d][1]}", f"how many {UNIT_WORDS[d][1]} are in {n} {UNIT_WORDS[s][1]}"]),
                   "NOTOOL", "units_do_not_match", probe_call=f"conv {n} {s} {d}")


@register("RX05", "tool_error", "missing_variable_value", 4)
def rx05(rng):
    a, b, x = rng.randint(2, 30), rng.randint(2, 30), rng.randint(2, 60)
    return _refuse(rng.choice([f"evaluate {a}x+{b}y when x={x}", f"what is {a}x+{b}y if x={x}", f"find {a}x+{b}y when x is {x}"]), "NOTOOL", "missing_variable_value",
                   probe_call=f"at {a}*x+{b}*y,x={x}")


@register("RX06", "tool_error", "one_equation_two_unknowns", 5)
def rx06(rng):
    a, b, c = rng.randint(1, 30), rng.randint(2, 30), rng.randint(5, 99)
    return _refuse(rng.choice([f"solve {_c(a)}x+{b}y={c}", f"find x and y if {_c(a)}x+{b}y={c}", f"x plus {b}y gives {c}. find x and y"]),
                   "NOTOOL", "needs_second_equation", probe_call=f"solve {a}*x+{b}*y={c}")


@register("RX07", "tool_error", "too_many_unknowns", 4)
def rx07(rng):
    a = rng.randint(2, 9)
    return _refuse(f"solve w+x+y+z={a} and w-x={a} and y-z=1 and w+y={a}", "NOTOOL", "more_than_three_unknowns",
                   probe_call=f"solve w+x+y+z={a};w-x={a};y-z=1;w+y={a}")


@register("RX08", "tool_error", "log_exponent_trig", 8)
def rx08(rng):
    a = rng.randint(2, 40)
    prompt, probe = rng.choice([
        (f"what is log base 10 of {a * 10}", f"log({a * 10})"), (f"what is ln({a})", f"ln({a})"), (f"solve {a}^x={a ** 3}", f"solve {a}^x={a ** 3}"),
        (f"solve 2^x={2 ** a}", f"solve 2^x={2 ** a}"), (f"what is sin({a * 10})", f"sin({a * 10})"), (f"what is cos({a * 5})", f"cos({a * 5})"),
        (f"what is tan({a * 5})", f"tan({a * 5})"), (f"solve sin(x)=0.{a}", f"solve sin(x)=0.{a}"), (f"what is log of {a}", f"log({a})"), (f"what is the sine of {a} degrees", f"sin({a})"),
        (f"solve {a}^x={a * 2}", f"solve {a}^x={a * 2}"), (f"find x if {a}^x={a * a}", f"solve {a}^x={a * a}")])
    return _refuse(prompt, "NOTOOL", "unsupported_function", probe_call=probe)


@register("RX09", "tool_error", "variable_denominator_radical_abs", 6)
def rx09(rng):
    a, b = rng.randint(2, 40), rng.randint(2, 40)
    prompt, probe = rng.choice([
        (f"solve {a}/x={b}", f"solve {a}/x={b}"), (f"solve 1/x+1/{a}={b}", f"solve 1/x+1/{a}={b}"),
        (f"solve sqrt(x+{a})={b}", f"solve sqrt(x+{a})={b}"), (f"solve abs(x-{a})={b}", f"solve abs(x-{a})={b}"),
        (f"solve |x+{a}|={b}", f"solve abs(x+{a})={b}")])
    return _refuse(prompt, "NOTOOL", "unsupported_form", probe_call=probe)


@register("RX10", "tool_error", "polynomial_too_high", 5)
def rx10(rng):
    a, b = rng.randint(2, 40), rng.randint(2, 40)
    prompt, probe = rng.choice([
        (f"solve x^5+{a}x={b}", f"solve x^5+{a}*x={b}"), (f"factor x^6-{a}", f"factor x^6-{a}"), (f"expand (x+{a})^7", f"expand (x+{a})^7"),
        (f"integrate x^{a + 5}", f"integrate x^{a + 5}"), (f"solve x^3-x-{a}=0", f"solve x^3-x-{a}=0"),
        (f"factor x^{a % 5 + 5}-{b}", f"factor x^{a % 5 + 5}-{b}"), (f"solve x^6={b}", f"solve x^6={b}"), (f"integrate x^{b % 7 + 5}+{a}", f"integrate x^{b % 7 + 5}+{a}")])
    return _refuse(prompt, "NOTOOL", "degree_or_irrational", probe_call=probe)


@register("RX11", "tool_error", "range_zero_root", 8)
def rx11(rng):
    a = rng.randint(2, 999)
    prompt, probe = rng.choice([
        (f"what is {a} divided by 0", f"{a}/0"), (f"what is the square root of -{a}", f"sqrt(-{a})"), (f"what is {a} to the 40th power", f"{a}^40"),
        (f"what is {a}0000000 times {a}0000000", f"{a}0000000*{a}0000000"), (f"what is 0 to the power -{a % 5 + 1}", f"0^(-{a % 5 + 1})"),
        (f"what is 1 divided by {a - a}", "1/0")])
    return _refuse(prompt, "NOTOOL", "arithmetic_error", probe_call=probe)


# ---- evaluate with two or three variables ----------------------------------------------------------------------------------


def _multi_case(rng, names: str) -> dict:
    values = {n: rng.randint(-5, 12) for n in names}
    coefficients = {n: rng.randint(1, 9) for n in names}
    forms = [lambda: "+".join(f"{coefficients[n]}{n}" for n in names) + f"+{rng.randint(1, 20)}",
             lambda: "*".join(names) + f"+{rng.randint(1, 20)}",
             lambda: "+".join(f"{coefficients[n]}{n}" for n in names),
             lambda: f"{coefficients[names[0]]}{names[0]}*{names[1]}-{rng.randint(1, 9)}" + (f"+{names[2]}" if len(names) > 2 else "")]
    expression = rng.choice(forms)()
    assignment = ",".join(f"{n}={values[n]}" for n in names)
    shown = expression.replace("*", "")
    words = " and ".join(f"{n}={values[n]}" for n in names)
    from reference.stage3_tools import run_tool_span
    call = f"at {shown},{assignment}"
    value = run_tool_span(call).injected_text
    prompt = rng.choice([f"evaluate {shown} when {words}", f"what is {shown} if {words}", f"find {shown} when {words}", f"{shown} when {words}"])
    return {"prompt": prompt, "kind": "typed", "path": "front_end", "call": call, "tail": ".", "oracle": {"kind": "value", "value": fnum(Fraction(value))},
            "final_values": []}


@register("RA01", "typed_evaluate", "two_variables", 5)
def ra01(rng):
    return _multi_case(rng, rng.choice(["xy", "xz", "yz"]))


@register("RA02", "typed_evaluate", "three_variables", 5)
def ra02(rng):
    return _multi_case(rng, "xyz")


@register("RE04", "typed_expand", "constant_times_linear", 5)
def re04(rng):
    k = rng.choice([v for v in range(-12, 31) if v not in (0, 1)])
    b = rng.choice([v for v in range(-30, 31) if v])
    a = rng.choice([1, 1, 2, 3, 4, 5, 6, 7])
    inner = f"{'' if a == 1 else a}x{'+' if b > 0 else '-'}{abs(b)}"
    shown = f"{k}({inner})" if k > 0 else f"-{abs(k)}({inner})"
    poly = [Fraction(k * b), Fraction(k * a)]
    return {"prompt": rng.choice([f"expand {shown}", f"distribute {shown}", f"multiply out {shown}"]), "kind": "typed", "path": "front_end",
            "call": f"expand {_star(shown)}", "tail": ".", "oracle": {"kind": "poly", "coeffs": [fnum(c) for c in poly]}, "final_values": []}
