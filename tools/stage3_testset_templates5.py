"""Templates for the locked Stage 3 tool test set (test_v4). Part 5: unit conversion (`conv`), evaluation (`at`), follow-ups
that use `ans`, and tool errors the model must word as a refusal (try then refuse)."""

from __future__ import annotations

from fractions import Fraction

from tools.stage3_testset_oracle import convert_value, fnum, poly_text
from tools.stage3_testset_templates import register
from tools.stage3_testset_templates3 import _refuse

# unit -> (singular, plural)
WORDS = {
    "in": ("inch", "inches"), "ft": ("foot", "feet"), "yd": ("yard", "yards"), "mi": ("mile", "miles"),
    "mm": ("millimeter", "millimeters"), "cm": ("centimeter", "centimeters"), "m": ("meter", "meters"),
    "km": ("kilometer", "kilometers"), "g": ("gram", "grams"), "kg": ("kilogram", "kilograms"), "lb": ("pound", "pounds"),
    "oz": ("ounce", "ounces"), "s": ("second", "seconds"), "min": ("minute", "minutes"), "hr": ("hour", "hours"),
    "day": ("day", "days"), "wk": ("week", "weeks"), "ml": ("milliliter", "milliliters"), "l": ("liter", "liters"),
    "cup": ("cup", "cups"), "qt": ("quart", "quarts"), "gal": ("gallon", "gallons"), "c": ("celsius", "celsius"),
    "f": ("fahrenheit", "fahrenheit"), "mph": ("mph", "mph"), "kph": ("kph", "kph"),
}
PAIRS = [("in", "ft"), ("ft", "in"), ("yd", "ft"), ("ft", "yd"), ("mi", "km"), ("km", "mi"), ("cm", "m"), ("m", "cm"),
         ("mm", "cm"), ("km", "m"), ("kg", "g"), ("lb", "oz"), ("oz", "lb"), ("kg", "lb"), ("hr", "min"), ("min", "s"),
         ("day", "hr"), ("wk", "day"), ("l", "ml"), ("gal", "qt"), ("qt", "cup"), ("c", "f"), ("f", "c"), ("mph", "kph")]
LENGTH_WORD_PAIRS = [("in", "ft"), ("ft", "in"), ("yd", "ft"), ("cm", "m"), ("m", "cm"), ("km", "m"), ("mi", "km")]
OTHER_WORD_PAIRS = [("kg", "g"), ("lb", "oz"), ("hr", "min"), ("day", "hr"), ("wk", "day"), ("l", "ml"), ("gal", "qt"), ("min", "s")]
FEMININE_NOUNS = ["board", "rope", "ribbon", "road", "pipe", "wire", "path", "fence"]


def _word(unit: str, n: int) -> str:
    return WORDS[unit][0 if n == 1 else 1]


def _convert_case(prompt_fmt: str, rng, kind: str = "typed", pairs=PAIRS, abbreviations: bool = False, **extra) -> dict:
    source, target = rng.choice(pairs)
    n = rng.randint(2, 99) if source not in ("c", "f") else rng.randint(-20, 110)
    sw = source if abbreviations else _word(source, n)
    dw = target if abbreviations else WORDS[target][1]
    value = convert_value(n, source, target)
    case = {"prompt": prompt_fmt.format(n=n, s=sw, d=dw, noun=rng.choice(FEMININE_NOUNS)), "kind": kind,
            "call": f"conv {n} {source} {target}", "tail": ".",
            "oracle": {"kind": "value_unit", "value": fnum(value), "unit": target}, "final_values": [], **extra}
    if kind == "typed":
        case["path"] = "front_end"
    return case


@register("TV01", "typed_convert", "convert_words", 4)
def tv01(rng):
    return _convert_case("convert {n} {s} to {d}", rng)


@register("TV02", "typed_convert", "abbreviations", 3)
def tv02(rng):
    return _convert_case("{n} {s} to {d}", rng, abbreviations=True)


@register("TV03", "typed_convert", "how_many", 3)
def tv03(rng):
    return _convert_case("how many {d} are in {n} {s}", rng)


@register("TV04H", "typed_convert", "polite_into", 3, True)
def tv04h(rng):
    return _convert_case("can you convert {n} {s} into {d}", rng)


@register("TV05H", "typed_convert", "what_is_in", 3, True)
def tv05h(rng):
    return _convert_case("what is {n} {s} in {d}", rng)


@register("TW01", "convert_word", "length_word", 4)
def tw01(rng):
    return _convert_case("a {noun} is {n} {s} long. how many {d} is that", rng, kind="tool", pairs=LENGTH_WORD_PAIRS)


@register("TW02", "convert_word", "other_word", 4)
def tw02(rng):
    return _convert_case("the box weighs or holds {n} {s}. how many {d} is that", rng, kind="tool", pairs=OTHER_WORD_PAIRS)


@register("TW03H", "convert_word", "held_out_phrasing", 3, True)
def tw03h(rng):
    return _convert_case("my trip is {n} {s}. what is that in {d}", rng, kind="tool", pairs=LENGTH_WORD_PAIRS + OTHER_WORD_PAIRS)


# ---- evaluate -----------------------------------------------------------------------------------------------------


def _poly(rng, max_degree: int = 3) -> list[int]:
    degree = rng.randint(1, max_degree)
    return [rng.randint(-6, 7) for _ in range(degree)] + [rng.randint(1, 5)]


def _at(coefficients: list[int], x: int) -> int:
    return sum(c * x ** k for k, c in enumerate(coefficients))


def _evaluate_case(prompt_fmt: str, rng, kind: str = "typed", max_degree: int = 3) -> dict:
    coefficients = _poly(rng, max_degree)
    x = rng.randint(-4, 9)
    shown = poly_text(coefficients)
    case = {"prompt": prompt_fmt.format(p=shown, v=x), "kind": kind, "call": f"at {shown},x={x}", "tail": ".",
            "oracle": {"kind": "value", "value": fnum(_at(coefficients, x))}, "final_values": []}
    if kind == "typed":
        case["path"] = "front_end"
    return case


@register("TX01", "typed_evaluate", "evaluate_when", 4)
def tx01(rng):
    return _evaluate_case("evaluate {p} when x={v}", rng)


@register("TX02", "typed_evaluate", "bare_when", 3)
def tx02(rng):
    return _evaluate_case("{p} when x={v}", rng)


@register("TX03", "typed_evaluate", "if_x", 3)
def tx03(rng):
    return _evaluate_case("if x={v} what is {p}", rng)


@register("TX04", "typed_evaluate", "function_notation", 3)
def tx04(rng):
    return _evaluate_case("f(x)={p}, find f({v})", rng)


@register("TX05H", "typed_evaluate", "what_is_if", 3, True)
def tx05h(rng):
    return _evaluate_case("what is {p} if x={v}", rng)


@register("TX06H", "typed_evaluate", "find_f_if", 3, True)
def tx06h(rng):
    return _evaluate_case("find f({v}) if f(x)={p}", rng)


@register("TY01", "evaluate_word", "rule_word", 4)
def ty01(rng):
    a, b, x = rng.randint(2, 9), rng.randint(1, 20), rng.randint(2, 40)
    return {"prompt": rng.choice([f"y={a}x+{b}. what is y when x={x}", f"if y={a}x+{b} what is y for x={x}"]), "kind": "tool",
            "call": f"at {a}x+{b},x={x}", "tail": ".", "oracle": {"kind": "value", "value": fnum(a * x + b)}, "final_values": []}


@register("TY02H", "evaluate_word", "held_out_phrasing", 3, True)
def ty02h(rng):
    a, b, x = rng.randint(2, 9), rng.randint(1, 20), rng.randint(2, 40)
    return {"prompt": f"a machine makes y={a}x-{b} parts from x hours. how many parts from {x} hours", "kind": "tool",
            "call": f"at {a}x-{b},x={x}", "tail": ".", "oracle": {"kind": "value", "value": fnum(a * x - b)}, "final_values": []}


# ---- follow-ups that use ans ----------------------------------------------------------------------------------------


def _convert_followup(prompt: str, rng, multiple: int, call_fn, target: str) -> dict:
    k = rng.randint(2, 9)
    inches = 12 * multiple * k
    feet = Fraction(inches, 12)
    value = convert_value(feet, "ft", target)
    return {"prompt": prompt, "kind": "followup", "call": call_fn(), "tail": ".",
            "oracle": {"kind": "value_unit", "value": fnum(value), "unit": target}, "final_values": [],
            "history": [(f"convert {inches} inches to feet", f"<calc>conv {inches} in ft</calc>{feet} ft.")],
            "followup_kind": "convert_that", "previous_result": int(feet)}


@register("F07", "followup", "that_in_inches", 4)
def f07(rng):
    return _convert_followup(rng.choice(["how many inches is that", "and in inches?"]), rng, 1, lambda: "conv ans ft in", "in")


@register("F08", "followup", "that_in_yards", 4)
def f08(rng):
    return _convert_followup(rng.choice(["and in yards?", "what is that in yards"]), rng, 3, lambda: "conv ans ft yd", "yd")


# ---- tool errors and refusals the tool explains (try then refuse) -----------------------------------------------------


@register("E01", "tool_error", "divide_by_zero", 4)
def e01(rng):
    a = rng.randint(2, 999)
    return _refuse(rng.choice([f"what is {a} divided by 0", f"{a}/0", f"what is {a} over zero"]), "NOTOOL", "divide_by_zero",
                   probe_call=f"{a}/0")


@register("E02", "tool_error", "negative_root", 3)
def e02(rng):
    a = rng.randint(2, 99)
    return _refuse(rng.choice([f"what is the square root of -{a}", f"sqrt(-{a})"]), "NOTOOL", "negative_root", probe_call=f"sqrt(-{a})")


@register("E03", "tool_error", "too_big", 4)
def e03(rng):
    a, b = rng.randint(100000, 999999), rng.randint(100000, 999999)
    return _refuse(rng.choice([f"what is {a} times {b}", f"{a}*{b}"]), "NOTOOL", "too_big", probe_call=f"{a}*{b}")


@register("E04", "tool_error", "huge_power", 3)
def e04(rng):
    k = rng.randint(70, 99)
    return _refuse(rng.choice([f"what is 2 to the power of {k}", f"2^{k}"]), "NOTOOL", "huge_power", probe_call=f"2^{k}")


@register("E05", "tool_error", "unit_mismatch", 4)
def e05(rng):
    n = rng.randint(2, 99)
    a, b = rng.choice([("kg", "feet"), ("lb", "miles"), ("hr", "grams"), ("cm", "liters")])
    word = {"kg": "kilograms", "lb": "pounds", "hr": "hours", "cm": "centimeters"}[a]
    target = {"feet": "ft", "miles": "mi", "grams": "g", "liters": "l"}[b]
    return _refuse(f"convert {n} {word} to {b}", "NOTOOL", "unit_mismatch", probe_call=f"conv {n} {a} {target}")


@register("E06", "tool_error", "unknown_unit", 3)
def e06(rng):
    n = rng.randint(2, 99)
    unit = rng.choice(["furlongs", "fathoms", "cubits", "leagues", "parsecs"])
    return _refuse(f"convert {n} {unit} to feet", "NOTOOL", "unknown_unit", probe_call=f"conv {n} {unit} ft")
