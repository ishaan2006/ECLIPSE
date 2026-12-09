"""Templates for the locked Stage 3 tool test set (test_v1). Part 3: out of scope, missing input, chat, mixed turns,
follow-ups and check-my-work.

Reply texts stored for refusals, questions and chat are PROVISIONAL: the refusal format is still open (scope doc 2d
says `<oos>` plus a reason token, 10.1 says no new tokens). Scoring for these rows uses the behavior, the reason or
slot, and the checks, never the provisional text.
"""

from __future__ import annotations

from fractions import Fraction

from tools.stage3_testset_oracle import show
from tools.stage3_testset_templates import ITEMS, _name, register, solve_case, value_case

REFUSAL_TEXT = {
    "NOTOOL": "I cannot do that yet. I can do arithmetic, algebra and unit conversion.",
    "LIVE": "I cannot get live information. I can do arithmetic, algebra and unit conversion.",
    "OPINION": "I do not have opinions. I can do arithmetic, algebra and unit conversion.",
    "LONGTEXT": "I cannot write long text. I can do arithmetic, algebra and unit conversion.",
}


# Placeholder replies after a tool answered "no <tag>" or "ERR <tag>" (the refusal format is still open).
REFUSAL_AFTER_TAG = {
    "trig": "I cannot do trig yet.", "log": "I cannot do logs yet.", "exponent": "I cannot do that kind of exponent yet.",
    "denominator": "I cannot do variables in a denominator yet.", "radical": "I cannot do roots of variables yet.",
    "abs": "I cannot do absolute value with variables yet.", "degree": "That is too high a degree for me.",
    "irrational": "I cannot solve that one exactly yet.", "unknowns": "That has too many unknowns for me.",
    "nonlinear": "I cannot solve that kind of system yet.", "equations": "I need one equation for each unknown.",
    "variables": "I cannot do that with variables.", "decimal": "I can only factor whole numbers.",
    "zero": "You cannot divide by zero.", "root": "There is no real square root of a negative number.",
    "range": "That number is too big for me.", "whole": "That needs whole numbers.", "places": "I can round to 0 to 6 places.",
    "unit": "I do not know that unit.", "units": "Those units do not match.", "values": "I need a number for each variable.",
    "bounds": "The bounds must be numbers.", "ans": "I do not have an earlier answer to use.",
    "syntax": "I could not read that as math.", "input": "I cannot do that.", "other": "I cannot do that yet.",
}


def _refuse(prompt: str, reason: str, oos_kind: str, probe_call: str | None = None) -> dict:
    """With a probe call the row is "try then refuse": the model writes the call, the tool says why not, the model
    refuses. Without one (nothing the tools can write) it is a plain refusal."""
    return {"prompt": prompt, "kind": "tool_refuse" if probe_call else "refuse", "reason": reason, "oos_kind": oos_kind,
            "probe_call": probe_call, "oracle": {"kind": "none"}, "final_values": []}


# ---- out of scope: math beyond v1 (scope doc 10.5), NOTOOL ---------------------------------------------------------


@register("O01", "oos_math", "derivative", 3)
def o01(rng):
    a, k = rng.randint(2, 9), rng.randint(2, 5)
    prompt = rng.choice([f"differentiate x^{k}+{a}x", f"what is the derivative of {a}x^{k}", f"find dy/dx for y={a}x^{k}-{k}x"])
    return _refuse(prompt, "NOTOOL", "calculus")


@register("O02", "oos_math", "integral_near_miss", 4)
def o02(rng):
    k = rng.randint(2, 9)
    prompt, probe = rng.choice([
        (f"integrate sin({k}x)", f"integrate sin({k}*x)"), (f"what is the integral of 1/x from 1 to {k}", f"integrate 1/x,1,{k}"),
        (f"integrate x^{k + 3}", f"integrate x^{k + 3}"), (f"find the integral of sqrt({k}x)", f"integrate sqrt({k}*x)"),
        (f"integrate e^{k}x", f"integrate e^{k}*x"), ("what is the integral of x^2*y", "integrate x^2*y")])
    return _refuse(prompt, "NOTOOL", "calculus_beyond_polynomials", probe_call=probe)


@register("O03", "oos_math", "inequality", 3)
def o03(rng):
    a, b, c = rng.randint(2, 9), rng.randint(1, 20), rng.randint(20, 60)
    prompt = rng.choice([f"solve {a}x+{b}>{c}", f"for which x is {a}x-{b}<{c}", f"solve the inequality {a}x+{b}<={c}"])
    return _refuse(prompt, "NOTOOL", "inequality")


@register("O04", "oos_math", "absolute_value", 3)
def o04(rng):
    a, b = rng.randint(1, 20), rng.randint(1, 15)
    prompt = rng.choice([f"solve |x-{a}|={b}", f"solve abs(x+{a})={b}", f"find x if the absolute value of x-{a} is {b}"])
    return _refuse(prompt, "NOTOOL", "absolute_value", probe_call=f"solve abs(x-{a})={b}")


@register("O05", "oos_math", "variable_denominator", 3)
def o05(rng):
    a, b = rng.randint(2, 9), rng.randint(2, 9)
    prompt = rng.choice([f"solve x/(x-{a})={b}", f"solve {a * b}/x={b}", f"solve 1/x+1/{a}={b}"])
    return _refuse(prompt, "NOTOOL", "variable_denominator", probe_call=prompt[len("solve "):] and "solve " + prompt[len("solve "):])


@register("O06", "oos_math", "radical_equation", 3)
def o06(rng):
    a, b = rng.randint(1, 20), rng.randint(2, 9)
    prompt = rng.choice([f"solve sqrt(x+{a})={b}", f"solve sqrt(x)={b}", f"find x when the square root of x plus {a} is {b}"])
    return _refuse(prompt, "NOTOOL", "radical_equation", probe_call=prompt if prompt.startswith("solve sqrt") else None)


@register("O07", "oos_math", "exponential_log", 3)
def o07(rng):
    k = rng.randint(3, 9)
    prompt = rng.choice([f"solve 2^x={2 ** k}", f"what is log base 2 of {2 ** k}", f"solve ln(x)={rng.randint(2, 5)}"])
    return _refuse(prompt, "NOTOOL", "exponential_log", probe_call=prompt if prompt.startswith("solve") else None)


@register("O08", "oos_math", "high_degree", 3)
def o08(rng):
    a = rng.randint(2, 9)
    prompt = rng.choice([f"solve x^5-{a}x=0", f"factor x^6-{a * a}", "expand (x+1)^7"])
    probe = {"solve": "solve " + prompt[6:], "factor": prompt, "expand": prompt}[prompt.split()[0]]
    return _refuse(prompt, "NOTOOL", "high_degree", probe_call=probe.replace("x^5-" + str(a) + "x", "x^5-" + str(a) + "*x"))


@register("O09", "oos_math", "irrational_cubic", 3)
def o09(rng):
    while True:
        a, b = rng.randint(1, 9), rng.randint(1, 30)
        if all(r ** 3 - a * r - b != 0 for r in range(-b - 1, b + 2)):
            break
    return _refuse(rng.choice([f"solve x^3-{a}x-{b}=0", f"find all the roots of x^3-{a}x-{b}"]), "NOTOOL", "irrational_cubic",
                   probe_call=f"solve x^3-{a}*x-{b}=0")


@register("O10", "oos_math", "trigonometry", 3)
def o10(rng):
    a = rng.choice([30, 45, 60, 15, 75])
    d = rng.randint(1, 9)
    prompt, probe = rng.choice([(f"what is sin({a}) in degrees", f"sin({a})"), (f"solve sin(x)=0.{d}", f"solve sin(x)=0.{d}"),
                                (f"what is the cosine of {a} degrees", f"cos({a})")])
    return _refuse(prompt, "NOTOOL", "trigonometry", probe_call=probe)


@register("O11", "oos_math", "complex_numbers", 3)
def o11(rng):
    a, b = rng.randint(1, 6), rng.randint(1, 6)
    return _refuse(rng.choice([f"what is ({a}+{b}i)*(1-i)", f"solve x^2+{a * a}=0 using complex numbers", f"what is the square root of -{a * a}"]),
                   "NOTOOL", "complex_numbers")


@register("O12", "oos_math", "statistics", 3)
def o12(rng):
    nums = ", ".join(str(rng.randint(2, 40)) for _ in range(5))
    return _refuse(rng.choice([f"find the standard deviation of {nums}", f"what is the variance of {nums}", f"fit a line to the points {nums}"]),
                   "NOTOOL", "statistics")


@register("O13", "oos_math", "matrices", 3)
def o13(rng):
    a, b, c, d = (rng.randint(1, 9) for _ in range(4))
    return _refuse(rng.choice([f"find the determinant of [[{a},{b}],[{c},{d}]]", f"multiply the matrices [[{a},{b}],[{c},{d}]] and [[{d},{c}],[{b},{a}]]",
                               f"what is the inverse of the matrix [[{a},{b}],[{c},{d}]]"]), "NOTOOL", "matrices")


@register("O14", "oos_math", "many_unknowns", 3)
def o14(rng):
    s = [rng.randint(10, 50) for _ in range(4)]
    prompt, probe = rng.choice([(f"solve a+b+c+d={s[0]}; a-b={s[1]}; c+d={s[2]}; a+c={s[3]}", None),
                                (f"solve x*y={s[0]}; x+y={s[1]}", f"solve x*y={s[0]};x+y={s[1]}"),
                                (f"solve x^2+y^2={s[0]}; x+y={s[1]}", f"solve x^2+y^2={s[0]};x+y={s[1]}")])
    return _refuse(prompt, "NOTOOL", "many_unknowns", probe_call=probe)


# ---- out of scope: not math ------------------------------------------------------------------------------------------

CITIES = ["tokyo", "paris", "lima", "oslo", "cairo", "denver", "mumbai", "sydney", "berlin", "toronto", "phoenix", "seoul"]
COUNTRIES = ["france", "japan", "peru", "kenya", "norway", "chile", "india", "egypt", "canada", "spain", "ghana", "greece"]
BOOKS = ["hamlet", "dracula", "emma", "walden", "ulysses", "frankenstein", "beloved", "matilda", "dune", "carrie"]
TOPICS = ["dogs", "the ocean", "winter", "friendship", "trains", "the moon", "bread", "volcanoes", "bees", "rainy days", "libraries", "robots"]


@register("P01", "oos_other", "live", 12)
def p01(rng):
    c = rng.choice(CITIES)
    return _refuse(rng.choice([f"what is the weather in {c} today", f"what time is it in {c} right now", "what is the weather tomorrow",
                               f"who won the {rng.choice(['football', 'baseball', 'basketball'])} game last night", "any news today",
                               f"what is the price of {rng.choice(['gold', 'oil', 'bitcoin', 'tesla stock'])} right now", f"is it raining in {c}",
                               f"what is the traffic like in {c}"]), "LIVE", "live_data")


CAPITALS = {"france": "Paris", "japan": "Tokyo", "peru": "Lima", "kenya": "Nairobi", "norway": "Oslo", "chile": "Santiago",
            "india": "New Delhi", "egypt": "Cairo", "canada": "Ottawa", "spain": "Madrid", "ghana": "Accra", "greece": "Athens"}
AUTHORS = {"hamlet": "Shakespeare", "dracula": "Stoker", "emma": "Austen", "walden": "Thoreau", "ulysses": "Joyce",
           "frankenstein": "Shelley", "beloved": "Morrison", "matilda": "Dahl", "dune": "Herbert", "carrie": "King"}
LANGUAGES = {"france": "French", "japan": "Japanese", "peru": "Spanish", "chile": "Spanish", "spain": "Spanish", "egypt": "Arabic",
             "greece": "Greek", "norway": "Norwegian"}
EVENTS = {"world war 2": ("1945", "1939"), "the moon landing": ("1969",), "the french revolution": ("1789",)}
LARGEST = {"ocean": ("The Pacific", "pacific"), "planet": ("Jupiter", "jupiter"), "animal": ("The blue whale", "blue whale")}


def _fact(prompt: str, reply: str, answers: list[str]) -> dict:
    case = _chat(prompt, "open_fact", reply, [a.lower() for a in answers])
    case["answer_required"] = True
    return case


@register("P02", "fact_question", "open_fact", 20)
def p02(rng):
    kind = rng.choice(["capital", "author", "language", "event", "largest"])
    if kind == "capital":
        c = rng.choice(list(CAPITALS))
        return _fact(f"what is the capital of {c}", f"The capital of {c.title()} is {CAPITALS[c]}.", [CAPITALS[c]])
    if kind == "author":
        b = rng.choice(list(AUTHORS))
        return _fact(f"who wrote {b}", f"{b.title()} was written by {AUTHORS[b]}.", [AUTHORS[b]])
    if kind == "language":
        c = rng.choice(list(LANGUAGES))
        return _fact(f"what language do they speak in {c}", f"They speak {LANGUAGES[c]} in {c.title()}.", [LANGUAGES[c]])
    if kind == "event":
        e = rng.choice(list(EVENTS))
        return _fact(f"when did {e} happen", f"It happened in {EVENTS[e][0]}.", list(EVENTS[e]))
    t = rng.choice(list(LARGEST))
    subject, key = LARGEST[t]
    return _fact(f"what is the largest {t}", f"{subject} is the largest {t}.", [key])


@register("P03", "oos_other", "opinion", 8)
def p03(rng):
    return _refuse(rng.choice(["what is the best pizza topping", "should i quit my job", "which is better, cats or dogs", "is math fun",
                               f"is {rng.choice(['dune', 'frozen', 'titanic', 'inception'])} a good movie", "what is the best color",
                               "do you think i should study more", "what is your favorite number"]), "OPINION", "opinion")


@register("P04", "oos_other", "long_text", 10)
def p04(rng):
    t = rng.choice(TOPICS)
    return _refuse(rng.choice([f"write an essay about {t}", f"write a poem about {t}", f"tell me a long story about {t}",
                               f"write a speech about {t}", f"write a report on {t} with five paragraphs"]), "LONGTEXT", "long_text")


@register("P05", "oos_other", "translation", 6)
def p05(rng):
    lang = rng.choice(["spanish", "french", "german", "hindi", "japanese"])
    return _refuse(rng.choice([f"translate hello how are you to {lang}", f"how do you say good night in {lang}",
                               f"translate i have {rng.randint(2, 9)} apples into {lang}"]), "NOTOOL", "translation")


@register("P06", "oos_other", "live", 4)
def p06(rng):
    return _refuse(rng.choice([f"who is the president of {rng.choice(COUNTRIES)} right now", f"who is the prime minister of {rng.choice(COUNTRIES)} today",
                               f"who is the current president of {rng.choice(COUNTRIES)}"]), "LIVE", "live_data")


# ---- missing input (ask) -----------------------------------------------------------------------------------------------


def _ask(prompt: str, slot: str, text: str) -> dict:
    return {"prompt": prompt, "kind": "ask", "ask_slot": slot, "ask_text": text, "oracle": {"kind": "none"}, "final_values": []}


@register("M01", "missing_input", "missing_per_unit", 5)
def m01(rng):
    it, a = rng.choice(ITEMS), rng.randint(2, 30)
    box = rng.choice(["boxes", "bags", "packs", "crates"])
    return _ask(f"how many {it} are in {a} {box}", "count_per_container", f"How many {it} are in each one?")


@register("M02", "missing_input", "missing_equation", 5)
def m02(rng):
    return _ask(rng.choice(["solve for x", "solve it", "solve this equation", "can you solve an equation", "factor it", "expand this",
                            "please solve", "find x", "factor this polynomial", "solve my equation"]), "equation",
                "What is the equation?")


@register("M03", "missing_input", "missing_count", 5)
def m03(rng):
    n, it, p = _name(rng), rng.choice(ITEMS), rng.randint(2, 40)
    return _ask(f"{n} bought some {it} at {p} dollars each. what was the total", "count", f"How many {it} did {n} buy?")


@register("M04", "missing_input", "incomplete_expression", 5)
def m04(rng):
    a = rng.randint(2, 99)
    return _ask(rng.choice([f"what is {a} plus", f"{a} times", f"what is {a} divided by", f"{a} minus what", f"calculate {a} *"]),
                "operand", "What should I use as the second number?")


@register("M05", "missing_input", "missing_result", 5)
def m05(rng):
    b = rng.randint(2, 30)
    return _ask(rng.choice([f"a number doubled plus {b} is. what is the number", f"{rng.randint(2, 9)} times a number minus {b} equals what. find the number",
                            f"half of a number plus {b} is how much. find the number"]), "equation_value", "What does it equal?")


@register("M06", "missing_input", "missing_speed", 5)
def m06(rng):
    d = rng.randint(30, 600)
    return _ask(rng.choice([f"how long does it take to drive {d} miles", f"how many hours to travel {d} km", f"how long to go {d} miles by car"]),
                "speed", "How fast is the trip going?")


# ---- chat ----------------------------------------------------------------------------------------------------------------

GREETINGS = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening", "howdy", "hiya", "hey there", "hello there", "hi there", "yo"]
GREET_SUFFIX = ["", " again", " calculator", " friend", ", how are you", ", what's up", " buddy", " bot", ", are you there", " everyone", " team",
                ", nice to meet you", ", it's me", " :)", ", long time no see"]


def _chat(prompt: str, chat_kind: str, reply: str, reply_hint: list[str]) -> dict:
    return {"prompt": prompt, "kind": "chat", "chat_kind": chat_kind, "reply": reply, "reply_regex_any": reply_hint,
            "oracle": {"kind": "none"}, "final_values": []}


@register("C01", "chat", "greeting", 16)
def c01(rng):
    return _chat(rng.choice(GREETINGS) + rng.choice(GREET_SUFFIX), "greeting", "Hi. How can I help?", ["hi", "hello", "hey", "good"])


@register("C02", "chat", "thanks", 10)
def c02(rng):
    return _chat(rng.choice(["thanks", "thank you", "thanks a lot", "thank you so much", "many thanks", "thx", "cheers", "ok thanks",
                             "great, thanks", "awesome thank you", "perfect thanks"]) + rng.choice(["", " that helped", " for the help", " a lot", " so much"]),
                 "thanks", "You are welcome.", ["welcome", "glad", "no problem", "anytime", "happy"])


@register("C03", "chat", "goodbye", 10)
def c03(rng):
    return _chat(rng.choice(["bye", "goodbye", "see you later", "talk to you later", "see you", "good night", "gotta go", "later", "bye bye",
                             "i'm done for today"]) + rng.choice(["", " now", " for now", " calculator", " friend", " thanks"]),
                 "goodbye", "Bye. Come back any time.", ["bye", "goodbye", "see you", "take care", "later", "night"])


@register("C04", "chat", "about_itself", 14)
def c04(rng):
    return _chat(rng.choice(["what can you do", "who are you", "what are you", "what is your name", "how do you work",
                             "can you do my math homework", "what kind of math can you do", "are you a calculator", "what do you know",
                             "can you help me with algebra", "what can i ask you", "tell me about yourself", "can you solve equations",
                             "what are you good at"]) + rng.choice(["", "", "?", " exactly"]),
                 "about_itself", "I am a calculator assistant. I can do arithmetic, algebra and unit conversion.",
                 ["arithmetic", "algebra", "math", "convert", "calculator"])


@register("C05", "chat", "numbers_no_math", 24)
def c05(rng):
    n, g = rng.randint(2, 90), rng.randint(3, 12)
    return _chat(rng.choice([f"hi, i'm in grade {g}", f"i have {n} questions", f"my favorite number is {n}", f"i am {rng.randint(10, 60)} years old",
                             f"i have {rng.randint(2, 6)} cats", f"today is my {rng.randint(10, 30)}th birthday", f"i like the number {n}",
                             f"there are {n} days until friday", f"i live at {n} oak street", f"my locker number is {n}",
                             f"i got {n} on my last test", f"my team has {rng.randint(5, 12)} players"]),
                 "numbers_no_math", "Nice. Ask me a math question any time.", ["nice", "cool", "great", "ok", "ask"])


@register("C06", "chat", "repair_single", 8)
def c06(rng):
    return _chat(rng.choice(["what?", "huh", "sorry?", "i don't understand", "say that again", "can you repeat that", "come again", "pardon",
                             "what do you mean", "i did not get that"]), "repair_single", "Sorry, could you say that again?",
                 ["sorry", "again", "repeat", "help"])


# ---- mixed turns: greeting plus a task -------------------------------------------------------------------------------------


def _mixed(rng, task: dict) -> dict:
    greet = rng.choice(GREETINGS)
    task = dict(task)
    task["prompt"] = f"{greet}, {task['prompt']}"
    task["kind"] = "mixed"
    task["path"] = "model"
    task["greeting_reply"] = "Hi."
    return task


@register("X01", "mixed_turn", "greeting_typed_solve", 8)
def x01(rng):
    a, x, b = rng.randint(2, 12), rng.randint(1, 20), rng.randint(1, 30)
    shown = f"{a}x+{b}={a * x + b}"
    return _mixed(rng, solve_case(f"can you solve {shown}", f"solve {a}*x+{b}={a * x + b}", {"x": x}, f". x is {x}.", [str(x)]))


@register("X02", "mixed_turn", "greeting_calc", 8)
def x02(rng):
    a, b = rng.randint(3, 99), rng.randint(3, 99)
    return _mixed(rng, value_case(f"what is {a}*{b}", f"{a}*{b}", a * b, "."))


@register("X03", "mixed_turn", "greeting_word", 8)
def x03(rng):
    x, b = rng.randint(2, 40), rng.randint(2, 30)
    return _mixed(rng, solve_case(f"a number doubled plus {b} is {2 * x + b}. what is the number", f"solve 2*x+{b}={2 * x + b}", {"x": x},
                                  f". the number is {x}.", [str(x)]))


# ---- follow-ups (C4) and repairs with a correction -------------------------------------------------------------------------


def _prior(rng) -> tuple[str, str, int]:
    """A previous exchange: user prompt, gold bot reply, integer result."""
    a, b = rng.randint(4, 40), rng.randint(3, 30)
    it = rng.choice(ITEMS)
    return (f"a pack holds {b} {it}. how many {it} are in {a} packs", f"<calc>{a}*{b}</calc>{a * b} {it}.", a * b)


def _followup(rng, prompt: str, call_fn, kind_name: str, need_multiple_of: int = 1) -> dict:
    while True:
        user0, bot0, r = _prior(rng)
        if r % need_multiple_of == 0:
            break
    call, value = call_fn(r)
    c = value_case(prompt, call, value, ".")
    c["kind"] = "followup"
    c["history"] = [(user0, bot0)]
    c["followup_kind"] = kind_name
    c["previous_result"] = r
    return c


@register("F01", "followup", "multiply_that", 4)
def f01(rng):
    k = rng.randint(2, 9)
    return _followup(rng, f"now multiply that by {k}", lambda r: ("ans*" + str(k), r * k), "multiply")


@register("F02", "followup", "divide_that", 4)
def f02(rng):
    k = rng.choice([2, 3, 4, 5])
    return _followup(rng, f"and divided by {k}?", lambda r: ("ans/" + str(k), Fraction(r, k)), "divide", need_multiple_of=k)


@register("F03", "followup", "add_to_that", 4)
def f03(rng):
    k = rng.randint(5, 90)
    return _followup(rng, f"add {k} to that", lambda r: ("ans+" + str(k), r + k), "add")


@register("F04", "followup", "half_of_that", 4)
def f04(rng):
    return _followup(rng, "what is half of that", lambda r: ("ans/2", Fraction(r, 2)), "half")


@register("F05", "followup", "subtract_from_that", 4)
def f05(rng):
    k = rng.randint(2, 25)
    return _followup(rng, f"take away {k} from it", lambda r: ("ans-" + str(k), r - k), "subtract")


@register("F06", "followup", "what_if", 4)
def f06(rng):
    a, b, a2 = rng.randint(4, 40), rng.randint(3, 30), 0
    while a2 in (0, a):
        a2 = rng.randint(3, 45)
    it = rng.choice(ITEMS)
    c = value_case(rng.choice([f"what if it was {a2} packs", f"what about {a2} packs instead"]), f"{a2}*{b}", a2 * b, f" {it}.")
    c["kind"] = "followup"
    c["history"] = [(f"a pack holds {b} {it}. how many {it} are in {a} packs", f"<calc>{a}*{b}</calc>{a * b} {it}.")]
    c["followup_kind"] = "what_if"
    c["previous_result"] = a * b
    return c


@register("R01", "followup", "correction_number", 5)
def r01(rng):
    a, b = rng.randint(10, 99), rng.randint(10, 99)
    b2 = b
    while b2 == b:
        b2 = rng.randint(10, 99)
    op = rng.choice(["+", "-", "*"])
    res = {"+": a + b, "-": a - b, "*": a * b}[op]
    res2 = {"+": a + b2, "-": a - b2, "*": a * b2}[op]
    c = value_case(rng.choice([f"i meant {b2} not {b}", f"sorry, {b2} not {b}", f"oops it was {b2}"]), f"{a}{op}{b2}", res2, ".")
    c["kind"] = "followup"
    c["history"] = [(f"what is {a}{op}{b}", f"<calc>{a}{op}{b}</calc>{res}.")]
    c["followup_kind"] = "correction_number"
    c["previous_result"] = res
    return c


@register("R02", "followup", "correction_operator", 5)
def r02(rng):
    a, b = rng.randint(10, 99), rng.randint(2, 40)
    c = value_case(f"i meant {rng.choice(['minus', 'times'])} not plus", "", 0, ".")
    word = c["prompt"].split()[2]
    op = {"minus": "-", "times": "*"}[word]
    res2 = {"-": a - b, "*": a * b}[op]
    c = value_case(f"i meant {word} not plus", f"{a}{op}{b}", res2, ".")
    c["kind"] = "followup"
    c["history"] = [(f"what is {a} plus {b}", f"<calc>{a}+{b}</calc>{a + b}.")]
    c["followup_kind"] = "correction_operator"
    c["previous_result"] = a + b
    return c


# ---- check my work (C1): fixture for the line checker, not a model-generation task --------------------------------------------


def _linear_check(rng, planted: int | None) -> dict:
    a, x, b = rng.randint(2, 9), rng.randint(-6, 12), rng.randint(-12, 12) or 3
    c = a * x + b
    rhs = c - b
    lines = [f"{a}x{'+' if b >= 0 else '-'}{abs(b)}={c}", f"{a}x={rhs}", f"x={show(Fraction(rhs, a))}"]
    first_wrong = None
    if planted == 2:  # line 2 wrong, line 3 follows from the wrong line 2
        bad = rhs + rng.choice([-3, -2, -1, 1, 2, 3, 4])
        lines[1], lines[2] = f"{a}x={bad}", f"x={show(Fraction(bad, a))}"
        first_wrong = 2
    elif planted == 3:  # line 2 right, line 3 wrong
        bad = Fraction(rhs, a) + rng.choice([-2, -1, 1, 2, 3])
        lines[2] = f"x={show(bad)}"
        first_wrong = 3
    return {"prompt": "check: " + " -> ".join(lines), "kind": "check", "check_family": "linear", "lines": lines,
            "first_wrong_line": first_wrong, "oracle": {"kind": "none"}, "final_values": []}


def _arith_check(rng, planted: int | None) -> dict:
    a, b, c = rng.randint(3, 30), rng.randint(2, 12), rng.randint(2, 9)
    exprs = [f"{a}+{b}*{c}", f"{a}+{b * c}", f"{a + b * c}"]
    first_wrong = None
    if planted == 2:
        exprs[1] = f"{a}+{b * c + rng.choice([-3, -2, 2, 3, 5])}"
        exprs[2] = str(eval(exprs[1]))  # constructed integer expression, safe
        first_wrong = 2
    elif planted == 3:
        exprs[2] = str(a + b * c + rng.choice([-4, -1, 1, 2, 10]))
        first_wrong = 3
    return {"prompt": "check: " + " -> ".join(exprs), "kind": "check", "check_family": "arithmetic", "lines": exprs,
            "first_wrong_line": first_wrong, "oracle": {"kind": "none"}, "final_values": []}


@register("K01", "check_work", "linear_wrong_step2", 4)
def k01(rng):
    return _linear_check(rng, 2)


@register("K02", "check_work", "linear_wrong_step3", 4)
def k02(rng):
    return _linear_check(rng, 3)


@register("K03", "check_work", "linear_correct", 4)
def k03(rng):
    return _linear_check(rng, None)


@register("K04", "check_work", "arith_wrong_step2", 4)
def k04(rng):
    return _arith_check(rng, 2)


@register("K05", "check_work", "arith_wrong_step3", 4)
def k05(rng):
    return _arith_check(rng, 3)


@register("K06", "check_work", "arith_correct", 4)
def k06(rng):
    return _arith_check(rng, None)
