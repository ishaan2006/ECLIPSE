"""Training-only chat, fact and conversation-memory templates for Stage 3 (not part of the locked test set).

The tool templates give the model its math. These keep it a conversational model as well: greetings in many wordings,
thanks, goodbyes, small talk, remarks after a math answer, remembering a name or a number from earlier in the chat,
short factual answers, and greeting plus task turns for every tool. Facts avoid the entities in the locked test set
(`P02`: 12 capitals, 10 books, 8 languages, 3 events, 3 "largest" questions), so the test still measures facts the
training data did not repeat. Every fact below is a settled, uncontroversial one.

Replies are short fixed texts, like the test set's placeholders; the refusal and chat wording is still an open decision
(docs/STAGE3_SCOPE_TOOL_USE.md section 12).
"""

from __future__ import annotations

from fractions import Fraction

from tools.stage3_testset_oracle import definite_integral, fnum, poly_text
from tools.stage3_testset_templates import ITEMS, register, value_case
from tools.stage3_testset_templates2 import _star, poly_from_roots
from tools.stage3_testset_templates3 import _chat, _fact
from tools.stage3_train_templates import PRIORS, _convert_row

# ---- greetings, thanks, goodbyes, small talk ---------------------------------------------------------------------------------

GREETING_WORDS = ["hi", "hello", "hey", "hiya", "howdy", "yo", "greetings", "good morning", "good afternoon", "good evening", "hey there", "hello there",
                  "hi there", "heya", "sup", "morning", "evening", "well hello", "oh hi", "hi hi", "hullo", "hey hey", "hello hello", "hey you", "ahoy"]
GREETING_TAILS = ["", "", "", " again", " calculator", " friend", ", how are you", ", what's up", " buddy", " bot", ", are you there", " everyone",
                  ", nice to meet you", ", it's me", " :)", ", long time no see", " there", ", anyone home", ", are you awake", ", ready to work",
                  ", it is me again", " my friend", ", good to see you", ", hope you are well", ", i am back", " mate", " pal", ", let's get started",
                  ", i have some questions", ", i need some help", ", can you help me", ", got a minute", " and welcome", ", how is it going"]
GREETING_REPLIES = ["Hi. How can I help?", "Hello. What can I help you with?", "Hey. What would you like to work on?", "Hi there. Ask me a math question.",
                    "Hello. I can do math and unit conversion. What do you need?"]


@register("CH01", "chat", "greeting_wide", 22)
def ch01(rng):
    return _chat(rng.choice(GREETING_WORDS) + rng.choice(GREETING_TAILS), "greeting", rng.choice(GREETING_REPLIES), ["hi", "hello", "hey", "good", "help"])


SMALL_TALK = [
    ("how are you", "I am doing well. What can I help you with?"), ("how are you doing", "I am doing well. What can I help you with?"),
    ("how's it going", "It is going well. What can I help you with?"), ("what's up", "Not much. Ask me a math question."),
    ("how is your day", "It is going well. What can I help you with?"), ("are you ok", "Yes, I am fine. What can I help you with?"),
    ("how do you feel", "I am a calculator program, so I do not feel anything. I am ready to help."), ("are you happy", "I am a calculator program, so I do not feel happy or sad. I am ready to help."),
    ("are you real", "I am a program running on a calculator."), ("are you a person", "No. I am a program on a calculator."),
    ("are you a robot", "I am a program on a calculator."), ("are you alive", "No. I am a program on a calculator."),
    ("are you smart", "I can do arithmetic, algebra and unit conversion well. Try me."), ("are you there", "Yes, I am here. What do you need?"),
    ("can you hear me", "I can read what you type. What do you need?"), ("do you sleep", "No. I run when the calculator is on."),
    ("are you busy", "No. Ask me anything about math."), ("do you like math", "I am built for math. Give me a problem."),
    ("is this working", "Yes, it is working. Ask me a math question."), ("test", "I am here. Ask me a math question."),
    ("testing", "I am here. Ask me a math question."), ("hello is this thing on", "Yes, I am here. What do you need?"),
    ("are you ready", "Yes. What is the problem?"), ("can we talk", "Sure. I am best at math, but I can chat a little."),
    ("i am bored", "Let us do some math. Give me a problem or ask for practice."), ("i am tired", "Take a break if you need one. I will be here."),
    ("i am stuck", "Tell me the problem and I will try to help."), ("i need help", "Tell me the problem and I will try to help."),
    ("help", "Tell me the problem. I can do arithmetic, algebra, integrals and unit conversion."), ("can you help me", "Yes. What is the problem?"),
    ("i have a question", "Go ahead."), ("i have a problem", "Tell me the problem."), ("hmm", "Take your time. Ask me when you are ready."),
    ("ok", "Ok. What next?"), ("okay then", "Ok. What next?"), ("cool", "Ask me another one any time."), ("nice", "Thank you. Ask me another one any time."),
    ("interesting", "Ask me another one any time."), ("wow", "Ask me another one any time."), ("lol", "Ha. Ask me a math question any time."),
    ("good job", "Thank you."), ("you are great", "Thank you."), ("you are smart", "Thank you."), ("you are awesome", "Thank you."),
    ("well done", "Thank you."), ("nice work", "Thank you."), ("that was fast", "Thank you."), ("i love this calculator", "Thank you. I am glad it helps."),
    ("that is cool", "Thank you. Ask me another one any time."), ("you are funny", "Thank you."), ("you are helpful", "Thank you. I am glad to help."),
    ("that was wrong", "Sorry about that. Tell me the problem again and I will try again."), ("you made a mistake", "Sorry about that. Tell me the problem again and I will try again."),
    ("that is not right", "Sorry about that. Tell me the problem again and I will try again."), ("i think that is wrong", "Sorry about that. Tell me the problem again and I will try again."),
    ("you are wrong", "Sorry about that. Tell me the problem again and I will try again."), ("this is hard", "Take it one step at a time. Tell me the problem."),
    ("math is hard", "It gets easier one step at a time. Tell me the problem."), ("i hate math", "I understand. Let us take it one step at a time."),
    ("i love math", "Great. Give me a problem."), ("i do not understand this", "Tell me the problem and I will do it step by step."),
    ("sorry", "No problem."), ("my bad", "No problem."), ("never mind", "Ok. Ask me anything when you are ready."), ("forget it", "Ok. Ask me anything when you are ready."),
    ("what time is it", "I cannot get live information. I can do arithmetic, algebra and unit conversion."),
]
SMALL_TALK_PREFIX = ["", "", "", "so ", "um ", "hey, ", "well ", "ok ", "hi, ", "tell me, "]
SMALL_TALK_SUFFIX = ["", "", "", "?", " today", " right now", " please", " calculator", " bot", " buddy"]


@register("CH02", "chat", "small_talk", 22)
def ch02(rng):
    prompt, reply = rng.choice(SMALL_TALK)
    prompt = rng.choice(SMALL_TALK_PREFIX) + prompt + rng.choice(SMALL_TALK_SUFFIX)
    first = reply.split(".")[0].lower()
    return _chat(prompt, "small_talk", reply, [first.split()[0], first[:12]])


THANKS = ["thanks", "thank you", "thanks a lot", "thank you so much", "many thanks", "thx", "cheers", "ok thanks", "great thanks", "awesome thank you",
          "perfect thanks", "thanks buddy", "thank you very much", "ty", "thanks so much", "much appreciated", "i appreciate it", "that helps thanks",
          "got it thanks", "nice thanks", "cool thanks", "super thanks", "wonderful thank you", "okay great thank you", "alright thanks", "thanks again"]
THANKS_TAILS = ["", "", " that helped", " for the help", " a lot", " so much", " calculator", " bot", " friend", ", that was quick", ", that makes sense",
                ", very helpful", " for explaining", " for your time", " you are the best", "!", " :)", ", i get it now"]
THANKS_REPLIES = ["You are welcome.", "No problem.", "Anytime.", "Glad to help.", "Happy to help. Ask me another one."]


@register("CH03", "chat", "thanks_wide", 22)
def ch03(rng):
    return _chat(rng.choice(THANKS) + rng.choice(THANKS_TAILS), "thanks", rng.choice(THANKS_REPLIES), ["welcome", "glad", "no problem", "anytime", "happy"])


BYES = ["bye", "goodbye", "see you later", "talk to you later", "see you", "good night", "gotta go", "later", "bye bye", "i'm done for today", "see ya",
        "catch you later", "i have to go", "that is all for now", "i am leaving now", "time for bed", "heading out", "signing off", "farewell", "peace out",
        "have a good one", "take care", "off to class", "talk soon", "i will be back later", "that's all", "i am done", "good night now", "ttyl", "cya"]
BYE_TAILS = ["", "", " now", " for now", " calculator", " friend", " thanks", ", thanks for the help", " bot", " everyone", ", see you tomorrow", " :)", "!"]
BYE_REPLIES = ["Bye. Come back any time.", "Goodbye. Come back any time.", "See you later.", "Take care.", "Bye. Good luck with your homework."]


@register("CH04", "chat", "goodbye_wide", 22)
def ch04(rng):
    return _chat(rng.choice(BYES) + rng.choice(BYE_TAILS), "goodbye", rng.choice(BYE_REPLIES), ["bye", "goodbye", "see you", "take care", "later", "luck"])


ABOUT = [
    ("what can you do", "I can do arithmetic, algebra, integrals of polynomials and unit conversion.", ["arithmetic", "algebra", "math"]),
    ("what are you", "I am a calculator assistant. I can do arithmetic, algebra and unit conversion.", ["calculator", "arithmetic", "algebra"]),
    ("who are you", "I am a calculator assistant. I can do arithmetic, algebra and unit conversion.", ["calculator", "arithmetic", "algebra"]),
    ("what is your name", "I do not have a name. I am a calculator assistant.", ["name", "calculator", "assistant"]),
    ("do you have a name", "I do not have a name. I am a calculator assistant.", ["name", "calculator", "assistant"]),
    ("how do you work", "I read your question, use a math tool when I need one, and then explain the result.", ["tool", "math", "read"]),
    ("how do you do math", "I use exact math tools, so the numbers come out right. I write the call and explain the result.", ["tool", "exact", "math"]),
    ("can you solve equations", "Yes. I can solve linear and quadratic equations and small systems.", ["yes", "solve", "equation"]),
    ("can you do algebra", "Yes. I can solve, expand and factor.", ["yes", "solve", "factor", "algebra"]),
    ("can you factor", "Yes. I can factor polynomials up to degree 4 and whole numbers.", ["yes", "factor"]),
    ("can you do calculus", "A little. I can integrate polynomials, but I cannot differentiate yet.", ["integrate", "polynomial", "little"]),
    ("can you integrate", "Yes, polynomials. Give me one and the bounds if you have them.", ["yes", "polynomial", "integrate"]),
    ("can you differentiate", "Not yet. I can integrate polynomials.", ["not yet", "integrate", "polynomial"]),
    ("can you convert units", "Yes. I can convert length, mass, time, volume, speed and temperature.", ["yes", "length", "convert"]),
    ("can you do trig", "Not yet. I can do arithmetic, algebra, integrals and unit conversion.", ["not yet", "arithmetic"]),
    ("do you know trigonometry", "Not yet. I can do arithmetic, algebra, integrals and unit conversion.", ["not yet", "arithmetic"]),
    ("can you do fractions", "Yes. I can add, subtract, multiply and divide fractions.", ["yes", "fraction"]),
    ("can you do percentages", "Yes. Ask me something like 15 percent of 80.", ["yes", "percent"]),
    ("can you do my math homework", "I can help with arithmetic, algebra and unit conversion. Tell me the problem.", ["arithmetic", "algebra", "help"]),
    ("can you help me with homework", "I can help with arithmetic, algebra and unit conversion. Tell me the problem.", ["arithmetic", "algebra", "help"]),
    ("what kind of math can you do", "Arithmetic, algebra, integrals of polynomials and unit conversion.", ["arithmetic", "algebra"]),
    ("what do you know", "Arithmetic, algebra, integrals of polynomials, unit conversion and a few facts.", ["arithmetic", "algebra"]),
    ("what are you good at", "Arithmetic, algebra and unit conversion.", ["arithmetic", "algebra"]),
    ("what can i ask you", "You can ask me for arithmetic, equations, factoring, integrals and unit conversion.", ["arithmetic", "equation", "convert"]),
    ("tell me about yourself", "I am a calculator assistant. I do arithmetic, algebra and unit conversion.", ["calculator", "arithmetic"]),
    ("are you a calculator", "I run on a calculator. I can do arithmetic, algebra and unit conversion.", ["calculator", "arithmetic"]),
    ("what calculator are you on", "I run on a TI-84 Plus CE.", ["ti-84", "calculator"]),
    ("where do you run", "I run on a TI-84 Plus CE calculator.", ["ti-84", "calculator"]),
    ("are you connected to the internet", "No. I run on the calculator, so I cannot look things up online.", ["no", "internet", "calculator"]),
    ("can you use the internet", "No. I run on the calculator, so I cannot look things up online.", ["no", "internet", "calculator"]),
    ("how big are you", "I am a small model that fits in the calculator's memory.", ["small", "model", "memory"]),
    ("are you ai", "I am a small AI model running on a calculator.", ["ai", "model", "calculator"]),
    ("are you chatgpt", "No. I am a small model running on a calculator.", ["no", "small", "calculator"]),
    ("can you remember things", "I remember what we said in this chat, but not after it ends.", ["chat", "remember"]),
    ("do you remember me", "I only remember what we said in this chat.", ["chat", "remember"]),
    ("can you show your steps", "I can give the answer and a short explanation.", ["answer", "explanation", "short"]),
    ("how accurate are you", "The math tools are exact. I may make mistakes reading a question, so check it.", ["exact", "tools", "math"]),
    ("can you make mistakes", "The math tools are exact, but I can misread a question. Check my work if it matters.", ["exact", "misread", "check"]),
    ("what are your limits", "I cannot do trig, logs, derivatives or live information yet.", ["trig", "logs", "cannot"]),
    ("what can't you do", "I cannot do trig, logs, derivatives or live information yet.", ["trig", "logs", "cannot"]),
]
ABOUT_PREFIX = ["", "", "", "hey, ", "so ", "quick question: ", "just curious, ", "hi, ", "tell me, "]
ABOUT_SUFFIX = ["", "", "?", " exactly", " really", " calculator", " bot", " today"]


@register("CH05", "chat", "about_itself_wide", 22)
def ch05(rng):
    prompt, reply, hints = rng.choice(ABOUT)
    return _chat(rng.choice(ABOUT_PREFIX) + prompt + rng.choice(ABOUT_SUFFIX), "about_itself", reply, hints)


@register("CH06", "chat", "numbers_no_math_wide", 22)
def ch06(rng):
    n, g, a = rng.randint(2, 900), rng.randint(3, 12), rng.randint(10, 60)
    thing = rng.choice(ITEMS)
    prompt = rng.choice([
        f"hi, i'm in grade {g}", f"i have {n} questions", f"my favorite number is {n}", f"i am {a} years old", f"i have {rng.randint(2, 9)} cats",
        f"today is my {rng.randint(10, 30)}th birthday", f"i like the number {n}", f"there are {n} days until friday", f"i live at {n} oak street",
        f"my locker number is {n}", f"i got {n} on my last test", f"my team has {rng.randint(5, 12)} players", f"i have {n} {thing} in my bag",
        f"my phone number ends in {rng.randint(1000, 9999)}", f"i was born in {rng.randint(1960, 2015)}", f"my room number is {n}",
        f"i watched {rng.randint(2, 9)} movies this week", f"i have {rng.randint(2, 6)} brothers and sisters", f"my class has {rng.randint(15, 40)} students",
        f"i walked {rng.randint(2, 15)} miles today", f"my bus is number {rng.randint(2, 99)}", f"the test is on the {rng.randint(2, 28)}th",
        f"i ran {rng.randint(2, 9)} laps", f"my dog is {rng.randint(1, 15)} years old", f"i start school at {rng.randint(7, 9)}",
        f"we have {rng.randint(2, 6)} quizzes this month", f"my score was {rng.randint(60, 100)}", f"my house number is {n}"])
    reply = rng.choice(["Nice. Ask me a math question any time.", "Cool. Ask me a math question when you are ready.", "Ok. Tell me if you want to do some math."])
    return _chat(prompt, "numbers_no_math", reply, ["nice", "cool", "ok", "math"])


REPAIRS = ["what?", "huh", "sorry?", "i don't understand", "say that again", "can you repeat that", "come again", "pardon", "what do you mean",
           "i did not get that", "wait what", "hm?", "i am confused", "that does not make sense", "what was that", "could you say that differently",
           "can you explain", "explain that again", "i do not follow", "um what", "excuse me?", "uh", "can you say it simpler", "that is confusing",
           "slow down", "i missed that", "one more time", "what does that mean", "huh?", "eh?"]


@register("CH07", "chat", "repair_wide", 22)
def ch07(rng):
    return _chat(rng.choice(REPAIRS) + rng.choice(["", "", " please", " sorry", " again"]), "repair_single", rng.choice(["Sorry, could you say that again?",
                 "Sorry. Please ask the problem again.", "Could you rephrase that?"]), ["sorry", "again", "rephrase", "ask"])


# ---- remarks after a math answer --------------------------------------------------------------------------------------------

AFTER_MATH = [
    ("thanks", "You are welcome."), ("thank you", "You are welcome."), ("ok thanks", "No problem."), ("great", "Glad to help."), ("nice", "Glad to help."),
    ("cool", "Ask me another one any time."), ("got it", "Great. Ask me another one any time."), ("ok", "Ok. What next?"), ("makes sense", "Glad it does."),
    ("perfect", "Glad to help."), ("awesome thanks", "Anytime."), ("thanks that helped", "Glad to help."), ("i see", "Ask me another one any time."),
    ("wow that was fast", "Thank you. Ask me another one any time."), ("good job", "Thank you."), ("nice one", "Thank you."), ("alright", "Ok. What next?"),
    ("thanks a lot", "You are welcome."), ("cheers", "Anytime."), ("sweet", "Glad to help."), ("that is what i thought", "Good. Ask me another one any time."),
    ("bye", "Bye. Come back any time."), ("thanks bye", "Bye. Come back any time."), ("that is all", "Ok. Come back any time."),
]


@register("CH08", "chat", "after_math", 22)
def ch08(rng):
    user0, bot0, _, _ = rng.choice(PRIORS)(rng)
    remark, reply = rng.choice(AFTER_MATH)
    case = _chat(remark + rng.choice(["", "", "", " calculator", " bot", "!"]), "after_math", reply, [reply.split()[0].lower().strip(".")])
    case["history"] = [(user0, bot0)]
    return case


# ---- memory inside the chat (copy from earlier turns) --------------------------------------------------------------------------

FIRST_NAMES = ["sam", "mia", "leo", "ava", "noah", "emma", "liam", "zoe", "ben", "ruth", "omar", "lena", "raj", "tess", "uma", "jon", "kai", "nora", "eli", "ivy",
               "max", "amy", "dan", "eva", "jay", "kim", "lou", "meg", "ned", "pat", "rex", "sue", "tom", "val", "wes", "yan", "zed", "abe", "bea", "cal", "dee",
               "fay", "gus", "hal", "ira", "joy", "ken", "lia", "moe", "nia", "oli", "pia", "quinn", "rob", "sid", "tia", "ugo", "vic", "wyn", "xia", "yui", "zane"]
FOODS = ["pizza", "pasta", "tacos", "apples", "rice", "soup", "pancakes", "sushi", "cheese", "oranges", "bananas", "noodles", "salad", "popcorn", "waffles"]
ANIMALS = ["dogs", "cats", "horses", "owls", "frogs", "rabbits", "turtles", "dolphins", "penguins", "pandas", "ducks", "foxes"]
COLORS = ["red", "blue", "green", "purple", "orange", "yellow", "pink", "black", "white", "teal"]


@register("CH09", "chat", "recall_name", 22)
def ch09(rng):
    name = rng.choice(FIRST_NAMES)
    intro = rng.choice([f"my name is {name}", f"i am {name}", f"call me {name}", f"hi, my name is {name}", f"you can call me {name}", f"it is {name}"])
    ack = rng.choice([f"Nice to meet you, {name.title()}.", f"Hi {name.title()}. How can I help?", f"Hello, {name.title()}. What can I do for you?"])
    ask = rng.choice(["what is my name", "do you remember my name", "what did i say my name was", "who am i", "what do you call me", "say my name"])
    case = _chat(ask, "recall_name", f"Your name is {name.title()}.", [name])
    case["answer_required"] = True
    case["history"] = [(intro, ack)]
    return case


@register("CH10", "chat", "recall_favorite", 22)
def ch10(rng):
    kind = rng.choice(["food", "animal", "color", "number"])
    if kind == "food":
        v = rng.choice(FOODS)
        intro, ack, ask, reply = f"i like {v}", f"Nice. {v.title()} sound good.", rng.choice(["what food do i like", "what do i like to eat", "do you remember what i like"]), f"You like {v}."
    elif kind == "animal":
        v = rng.choice(ANIMALS)
        intro, ack, ask, reply = f"my favorite animal is {v[:-1]}", f"Nice. {v.title()} are great.", rng.choice(["what is my favorite animal", "which animal do i like"]), f"Your favorite animal is the {v[:-1]}."
    elif kind == "color":
        v = rng.choice(COLORS)
        intro, ack, ask, reply = f"my favorite color is {v}", f"Nice. {v.title()} is a good color.", rng.choice(["what is my favorite color", "which color do i like"]), f"Your favorite color is {v}."
    else:
        v = str(rng.randint(2, 99))
        intro, ack, ask, reply = f"my favorite number is {v}", "Nice number.", rng.choice(["what is my favorite number", "which number do i like", "do you remember my favorite number"]), f"Your favorite number is {v}."
    case = _chat(ask, "recall_favorite", reply, [v])
    case["answer_required"] = True
    case["history"] = [(intro, ack)]
    return case


# ---- facts (avoid the locked test set's entities) ----------------------------------------------------------------------------

CAPITALS = {"germany": "Berlin", "italy": "Rome", "brazil": "Brasilia", "argentina": "Buenos Aires", "mexico": "Mexico City", "china": "Beijing",
            "russia": "Moscow", "australia": "Canberra", "portugal": "Lisbon", "sweden": "Stockholm", "finland": "Helsinki", "poland": "Warsaw",
            "turkey": "Ankara", "thailand": "Bangkok", "vietnam": "Hanoi", "indonesia": "Jakarta", "pakistan": "Islamabad", "iran": "Tehran",
            "iraq": "Baghdad", "nigeria": "Abuja", "ethiopia": "Addis Ababa", "morocco": "Rabat", "colombia": "Bogota", "cuba": "Havana",
            "ireland": "Dublin", "austria": "Vienna", "switzerland": "Bern", "belgium": "Brussels", "netherlands": "Amsterdam", "denmark": "Copenhagen",
            "hungary": "Budapest", "ukraine": "Kyiv", "south korea": "Seoul", "new zealand": "Wellington", "philippines": "Manila",
            "saudi arabia": "Riyadh", "venezuela": "Caracas", "ecuador": "Quito", "uruguay": "Montevideo", "nepal": "Kathmandu", "bangladesh": "Dhaka",
            "afghanistan": "Kabul", "jordan": "Amman", "lebanon": "Beirut", "algeria": "Algiers", "tunisia": "Tunis", "senegal": "Dakar", "uganda": "Kampala",
            "zimbabwe": "Harare", "zambia": "Lusaka", "madagascar": "Antananarivo", "iceland": "Reykjavik", "romania": "Bucharest", "bulgaria": "Sofia",
            "serbia": "Belgrade", "croatia": "Zagreb", "jamaica": "Kingston", "panama": "Panama City", "costa rica": "San Jose", "guatemala": "Guatemala City",
            "mongolia": "Ulaanbaatar", "malaysia": "Kuala Lumpur", "singapore": "Singapore", "cambodia": "Phnom Penh", "laos": "Vientiane"}
CAPITAL_FRAMES = ["what is the capital of {c}", "capital of {c}", "which city is the capital of {c}", "name the capital of {c}", "what city is the capital of {c}",
                  "what is {c}'s capital", "tell me the capital of {c}", "do you know the capital of {c}"]


@register("CH11", "fact_question", "capitals_wide", 22)
def ch11(rng):
    country = rng.choice(list(CAPITALS))
    city = CAPITALS[country]
    return _fact(rng.choice(CAPITAL_FRAMES).format(c=country), f"The capital of {country.title()} is {city}.", [city])


# (question variants, reply, answer words). All uncontroversial.
FACTS = [
    (["how many days are in a week", "how many days in a week"], "There are 7 days in a week.", ["7"]),
    (["how many months are in a year", "how many months in a year"], "There are 12 months in a year.", ["12"]),
    (["how many days are in a year", "how many days in a normal year"], "There are 365 days in a year, and 366 in a leap year.", ["365"]),
    (["how many hours are in a day", "how many hours in a day"], "There are 24 hours in a day.", ["24"]),
    (["how many minutes are in an hour", "how many minutes in an hour"], "There are 60 minutes in an hour.", ["60"]),
    (["how many seconds are in a minute", "how many seconds in a minute"], "There are 60 seconds in a minute.", ["60"]),
    (["how many sides does a triangle have", "how many sides in a triangle"], "A triangle has 3 sides.", ["3"]),
    (["how many sides does a square have", "how many sides in a square"], "A square has 4 sides.", ["4"]),
    (["how many sides does a pentagon have", "how many sides in a pentagon"], "A pentagon has 5 sides.", ["5"]),
    (["how many sides does a hexagon have", "how many sides in a hexagon"], "A hexagon has 6 sides.", ["6"]),
    (["how many sides does an octagon have", "how many sides in an octagon"], "An octagon has 8 sides.", ["8"]),
    (["how many legs does a spider have", "how many legs on a spider"], "A spider has 8 legs.", ["8"]),
    (["how many legs does a dog have", "how many legs on a dog"], "A dog has 4 legs.", ["4"]),
    (["how many continents are there", "how many continents are on earth"], "There are 7 continents.", ["7"]),
    (["how many oceans are there", "how many oceans are on earth"], "There are 5 oceans.", ["5"]),
    (["how many planets are in the solar system", "how many planets does the solar system have"], "There are 8 planets in the solar system.", ["8"]),
    (["how many colors are in a rainbow", "how many colors does a rainbow have"], "A rainbow has 7 colors.", ["7"]),
    (["how many degrees are in a circle", "how many degrees in a circle"], "A circle has 360 degrees.", ["360"]),
    (["how many degrees are in a right angle", "how many degrees in a right angle"], "A right angle is 90 degrees.", ["90"]),
    (["how many degrees are in a triangle", "what do the angles of a triangle add up to"], "The angles of a triangle add up to 180 degrees.", ["180"]),
    (["how many letters are in the alphabet", "how many letters in the english alphabet"], "There are 26 letters in the alphabet.", ["26"]),
    (["what is the boiling point of water in celsius", "at what temperature does water boil in celsius"], "Water boils at 100 degrees Celsius.", ["100"]),
    (["what is the freezing point of water in celsius", "at what temperature does water freeze in celsius"], "Water freezes at 0 degrees Celsius.", ["0"]),
    (["what is the freezing point of water in fahrenheit", "at what temperature does water freeze in fahrenheit"], "Water freezes at 32 degrees Fahrenheit.", ["32"]),
    (["what is the boiling point of water in fahrenheit", "at what temperature does water boil in fahrenheit"], "Water boils at 212 degrees Fahrenheit.", ["212"]),
    (["which planet is closest to the sun", "what is the closest planet to the sun"], "Mercury is the closest planet to the sun.", ["mercury"]),
    (["which planet is known as the red planet", "what planet is the red planet"], "Mars is known as the red planet.", ["mars"]),
    (["what is the smallest planet", "which planet is the smallest"], "Mercury is the smallest planet.", ["mercury"]),
    (["what is the closest star to earth", "which star is closest to earth"], "The sun is the closest star to Earth.", ["sun"]),
    (["what gas do we breathe in to live", "which gas do humans need to breathe"], "We need oxygen to breathe.", ["oxygen"]),
    (["what gas do plants take in", "which gas do plants absorb"], "Plants take in carbon dioxide.", ["carbon dioxide"]),
    (["what is the chemical symbol for water", "what is the formula for water"], "The chemical formula for water is H2O.", ["h2o"]),
    (["what is the chemical symbol for gold", "what is gold's symbol on the periodic table"], "The chemical symbol for gold is Au.", ["au"]),
    (["what is the chemical symbol for silver", "what is silver's symbol on the periodic table"], "The chemical symbol for silver is Ag.", ["ag"]),
    (["what is the chemical symbol for iron", "what is iron's symbol on the periodic table"], "The chemical symbol for iron is Fe.", ["fe"]),
    (["what is the hardest natural substance", "what is the hardest natural material"], "Diamond is the hardest natural substance.", ["diamond"]),
    (["what is the tallest mountain on earth", "which mountain is the tallest"], "Mount Everest is the tallest mountain above sea level.", ["everest"]),
    (["what is the largest country by area", "which country has the most land area"], "Russia is the largest country by area.", ["russia"]),
    (["what is the largest continent", "which continent is the biggest"], "Asia is the largest continent.", ["asia"]),
    (["what color do you get mixing blue and yellow", "what do blue and yellow make"], "Blue and yellow make green.", ["green"]),
    (["what color do you get mixing red and white", "what do red and white make"], "Red and white make pink.", ["pink"]),
    (["what color do you get mixing red and blue", "what do red and blue make"], "Red and blue make purple.", ["purple"]),
    (["what shape has four equal sides", "which shape has four equal sides and four right angles"], "A square has four equal sides.", ["square"]),
    (["what is a baby dog called", "what do you call a baby dog"], "A baby dog is called a puppy.", ["puppy"]),
    (["what is a baby cat called", "what do you call a baby cat"], "A baby cat is called a kitten.", ["kitten"]),
    (["what is a baby cow called", "what do you call a baby cow"], "A baby cow is called a calf.", ["calf"]),
    (["what do bees make", "what do bees produce"], "Bees make honey.", ["honey"]),
    (["which animal is the tallest", "what is the tallest animal"], "The giraffe is the tallest animal.", ["giraffe"]),
    (["what is the fastest land animal", "which land animal is the fastest"], "The cheetah is the fastest land animal.", ["cheetah"]),
    (["what is the first month of the year", "which month starts the year"], "January is the first month of the year.", ["january"]),
    (["what is the last month of the year", "which month ends the year"], "December is the last month of the year.", ["december"]),
    (["what day comes after monday", "what day is after monday"], "Tuesday comes after Monday.", ["tuesday"]),
    (["what day comes before sunday", "what day is before sunday"], "Saturday comes before Sunday.", ["saturday"]),
    (["which season comes after winter", "what season follows winter"], "Spring comes after winter.", ["spring"]),
    (["what is the first letter of the alphabet", "which letter comes first in the alphabet"], "The first letter is A.", ["a"]),
    (["who was the first president of the united states", "who was the first us president"], "George Washington was the first president of the United States.", ["washington"]),
    (["who painted the mona lisa", "who made the mona lisa"], "Leonardo da Vinci painted the Mona Lisa.", ["leonardo", "da vinci"]),
    (["who wrote romeo and juliet", "who is the author of romeo and juliet"], "William Shakespeare wrote Romeo and Juliet.", ["shakespeare"]),
    (["who wrote pride and prejudice", "who is the author of pride and prejudice"], "Jane Austen wrote Pride and Prejudice.", ["austen"]),
    (["who wrote the harry potter books", "who is the author of harry potter"], "J. K. Rowling wrote the Harry Potter books.", ["rowling"]),
    (["who wrote the odyssey", "who is the author of the odyssey"], "Homer wrote the Odyssey.", ["homer"]),
    (["who was the first person to walk on the moon", "who was the first man on the moon"], "Neil Armstrong was the first person to walk on the moon.", ["armstrong"]),
    (["when did world war 1 start", "what year did world war 1 begin"], "World War 1 began in 1914.", ["1914"]),
    (["what year did the titanic sink", "when did the titanic sink"], "The Titanic sank in 1912.", ["1912"]),
    (["what year did columbus first sail to the americas", "when did columbus reach the americas"], "Columbus reached the Americas in 1492.", ["1492"]),
    (["what is the largest planet's moon called earth has", "what is the name of earth's moon"], "Earth's moon is called the Moon.", ["moon"]),
    (["what do cows drink", "what do cows give us"], "Cows give us milk.", ["milk"]),
    (["what is frozen water called", "what is water called when it is frozen"], "Frozen water is called ice.", ["ice"]),
    (["what is the opposite of hot", "what is the opposite of hot in temperature"], "The opposite of hot is cold.", ["cold"]),
    (["what is the opposite of up", "opposite of up"], "The opposite of up is down.", ["down"]),
    (["which ocean is the largest", "what is the biggest ocean"], "The Pacific is the largest ocean.", ["pacific"]),
]
FACT_PREFIX = ["", "", "", "hey, ", "quick question: ", "just wondering, ", "do you know ", "tell me ", "i forgot, "]
FACT_SUFFIX = ["", "", "", "?", " please"]


@register("CH12", "fact_question", "general_facts", 22)
def ch12(rng):
    questions, reply, answers = rng.choice(FACTS)
    question = rng.choice(questions)
    prefix = rng.choice(FACT_PREFIX)
    if prefix in ("do you know ", "tell me ", "i forgot, ") and not question.startswith(("what", "which", "who", "how", "when")):
        prefix = ""
    return _fact(prefix + question + rng.choice(FACT_SUFFIX), reply, answers)


# ---- greeting plus a task, for every tool --------------------------------------------------------------------------------------


def _greet(rng, case: dict) -> dict:
    case = dict(case)
    case["prompt"] = f"{rng.choice(GREETING_WORDS)}{rng.choice([',', ' so', ', can you tell me', ', quick one:', ', please'])} {case['prompt']}".replace("  ", " ")
    case["kind"] = "mixed"
    case["path"] = "model"
    case["greeting_reply"] = rng.choice(["Hi.", "Hello.", "Hey.", "Hi there."])
    return case


@register("CH13", "mixed_turn", "greeting_plus_convert", 8)
def ch13(rng):
    return _greet(rng, _convert_row(rng, "frame"))


@register("CH14", "mixed_turn", "greeting_plus_arithmetic", 8)
def ch14(rng):
    a, b = rng.randint(3, 999), rng.randint(3, 99)
    op = rng.choice([("times", "*", a * b), ("plus", "+", a + b), ("minus", "-", a - b)])
    return _greet(rng, value_case(f"what is {a} {op[0]} {b}", f"{a}{op[1]}{b}", op[2], "."))


@register("CH15", "mixed_turn", "greeting_plus_algebra", 8)
def ch15(rng):
    r1, r2 = rng.randint(-9, 9), rng.randint(-9, 9)
    poly = poly_from_roots([r1, r2], 1)
    shown = poly_text([int(c) for c in poly])
    if rng.random() < 0.5:
        return _greet(rng, {"prompt": f"factor {shown}", "kind": "typed", "call": f"factor {_star(shown)}", "tail": ".",
                            "oracle": {"kind": "factored", "coeffs": [fnum(c) for c in poly]}, "final_values": []})
    a, x, b = rng.randint(2, 30), rng.randint(1, 60), rng.randint(1, 90)
    return _greet(rng, {"prompt": f"solve {a}x+{b}={a * x + b}", "kind": "typed", "call": f"solve {a}*x+{b}={a * x + b}", "tail": f". x is {x}.",
                        "oracle": {"kind": "assign", "values": {"x": fnum(x)}}, "final_values": [str(x)]})


@register("CH16", "mixed_turn", "greeting_plus_integral", 6)
def ch16(rng):
    k, hi = rng.randint(2, 30), rng.randint(2, 9)
    value = definite_integral([Fraction(0), Fraction(k)], Fraction(0), Fraction(hi))
    return _greet(rng, {"prompt": f"integrate {k}x from 0 to {hi}", "kind": "typed", "call": f"integrate {k}*x,0,{hi}", "tail": ".",
                        "oracle": {"kind": "value", "value": fnum(value)}, "final_values": []})


# ---- generated facts and chat (many distinct prompts, all settled facts) -------------------------------------------------------

_LOCKED_COUNTRIES = {"france", "japan", "peru", "kenya", "norway", "chile", "india", "egypt", "canada", "spain", "ghana", "greece"}
_COUNTRY_LIST = [c for c in CAPITALS if c not in _LOCKED_COUNTRIES]


@register("CH17", "fact_question", "which_country_capital", 22)
def ch17(rng):
    country = rng.choice(_COUNTRY_LIST)
    city = CAPITALS[country]
    prompt = rng.choice([f"{city} is the capital of which country", f"which country has {city} as its capital", f"{city} is the capital of what country",
                         f"what country is {city} the capital of", f"in which country is {city} the capital"])
    return _fact(prompt, f"{city} is the capital of {country.title()}.", [country])


MONTHS = [("january", 31), ("february", 28), ("march", 31), ("april", 30), ("may", 31), ("june", 30), ("july", 31), ("august", 31),
          ("september", 30), ("october", 31), ("november", 30), ("december", 31)]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


@register("CH18", "fact_question", "calendar_facts", 22)
def ch18(rng):
    kind = rng.choice(["days", "month_number", "month_at", "after_day", "before_day", "after_month", "before_month"])
    if kind == "days":
        name, days = rng.choice(MONTHS)
        note = " (29 in a leap year)" if name == "february" else ""
        return _fact(rng.choice([f"how many days are in {name}", f"how many days does {name} have", f"how long is {name} in days"]),
                     f"{name.title()} has {days} days{note}.", [str(days)])
    if kind == "month_number":
        index = rng.randint(1, 12)
        return _fact(rng.choice([f"what is the {_ordinal(index)} month of the year", f"which month is number {index}", f"name the {_ordinal(index)} month"]),
                     f"The {_ordinal(index)} month is {MONTHS[index - 1][0].title()}.", [MONTHS[index - 1][0]])
    if kind == "month_at":
        index = rng.randint(1, 12)
        name = MONTHS[index - 1][0]
        return _fact(rng.choice([f"what number month is {name}", f"which month number is {name}", f"{name} is which month of the year"]),
                     f"{name.title()} is month number {index}.", [str(index), _ordinal(index)])
    if kind in ("after_day", "before_day"):
        i = rng.randrange(7)
        name = WEEKDAYS[i]
        if kind == "after_day":
            return _fact(rng.choice([f"what day comes after {name}", f"what is the day after {name}", f"which day follows {name}"]),
                         f"{WEEKDAYS[(i + 1) % 7].title()} comes after {name.title()}.", [WEEKDAYS[(i + 1) % 7]])
        return _fact(rng.choice([f"what day comes before {name}", f"what is the day before {name}", f"which day is right before {name}"]),
                     f"{WEEKDAYS[(i - 1) % 7].title()} comes before {name.title()}.", [WEEKDAYS[(i - 1) % 7]])
    i = rng.randrange(12)
    name = MONTHS[i][0]
    if kind == "after_month":
        return _fact(rng.choice([f"what month comes after {name}", f"which month follows {name}", f"what is the month after {name}"]),
                     f"{MONTHS[(i + 1) % 12][0].title()} comes after {name.title()}.", [MONTHS[(i + 1) % 12][0]])
    return _fact(rng.choice([f"what month comes before {name}", f"which month is right before {name}", f"what is the month before {name}"]),
                 f"{MONTHS[(i - 1) % 12][0].title()} comes before {name.title()}.", [MONTHS[(i - 1) % 12][0]])


def _ordinal(n: int) -> str:
    return {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
            11: "eleventh", 12: "twelfth"}[n]


POLYGONS = [("triangle", 3), ("quadrilateral", 4), ("square", 4), ("rectangle", 4), ("pentagon", 5), ("hexagon", 6), ("heptagon", 7), ("octagon", 8),
            ("nonagon", 9), ("decagon", 10), ("rhombus", 4), ("trapezoid", 4)]
ELEMENTS = {"hydrogen": "H", "helium": "He", "carbon": "C", "nitrogen": "N", "oxygen": "O", "sodium": "Na", "magnesium": "Mg", "aluminum": "Al",
            "silicon": "Si", "phosphorus": "P", "sulfur": "S", "chlorine": "Cl", "potassium": "K", "calcium": "Ca", "copper": "Cu", "zinc": "Zn",
            "lead": "Pb", "tin": "Sn", "neon": "Ne", "argon": "Ar", "lithium": "Li", "nickel": "Ni", "mercury": "Hg", "platinum": "Pt", "uranium": "U"}
PLANETS = ["mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune"]
YOUNG = {"dog": "puppy", "cat": "kitten", "cow": "calf", "horse": "foal", "sheep": "lamb", "goat": "kid", "duck": "duckling", "chicken": "chick",
         "pig": "piglet", "frog": "tadpole", "bear": "cub", "lion": "cub", "deer": "fawn", "kangaroo": "joey", "swan": "cygnet", "goose": "gosling"}
SOUNDS = {"dog": "bark", "cat": "meow", "cow": "moo", "duck": "quack", "sheep": "baa", "pig": "oink", "horse": "neigh", "owl": "hoot", "lion": "roar",
          "frog": "ribbit", "bee": "buzz", "snake": "hiss", "rooster": "crow", "mouse": "squeak"}
OPPOSITES = {"hot": "cold", "up": "down", "big": "small", "fast": "slow", "happy": "sad", "day": "night", "open": "closed", "full": "empty", "hard": "soft",
             "old": "new", "long": "short", "light": "dark", "wet": "dry", "early": "late", "in": "out", "left": "right", "tall": "short", "good": "bad",
             "heavy": "light", "near": "far", "yes": "no", "above": "below", "inside": "outside", "front": "back", "love": "hate", "win": "lose"}


@register("CH19", "fact_question", "science_and_nature", 22)
def ch19(rng):
    kind = rng.choice(["sides", "element", "element_back", "planet_n", "planet_after", "young", "sound", "opposite"])
    if kind == "sides":
        name, n = rng.choice(POLYGONS)
        art = "an" if name[0] in "aeiou" else "a"
        return _fact(rng.choice([f"how many sides does {art} {name} have", f"how many sides in {art} {name}", f"{name} has how many sides"]),
                     f"{art.title()} {name} has {n} sides.", [str(n)])
    if kind == "element":
        name, sym = rng.choice(list(ELEMENTS.items()))
        return _fact(rng.choice([f"what is the chemical symbol for {name}", f"what is the symbol for {name} on the periodic table", f"chemical symbol of {name}"]),
                     f"The chemical symbol for {name} is {sym}.", [sym.lower()])
    if kind == "element_back":
        name, sym = rng.choice(list(ELEMENTS.items()))
        return _fact(rng.choice([f"which element has the symbol {sym}", f"what element is {sym}", f"{sym} is the symbol for which element"]),
                     f"{sym} is the symbol for {name}.", [name])
    if kind == "planet_n":
        i = rng.randrange(8)
        return _fact(rng.choice([f"which planet is number {i + 1} from the sun", f"what is the {_ordinal(i + 1)} planet from the sun", f"name the {_ordinal(i + 1)} planet from the sun"]),
                     f"{PLANETS[i].title()} is the {_ordinal(i + 1)} planet from the sun.", [PLANETS[i]])
    if kind == "planet_after":
        i = rng.randrange(7)
        return _fact(rng.choice([f"which planet comes after {PLANETS[i]}", f"what planet is next after {PLANETS[i]} from the sun", f"what is the planet after {PLANETS[i]}"]),
                     f"{PLANETS[i + 1].title()} comes after {PLANETS[i].title()}.", [PLANETS[i + 1]])
    if kind == "young":
        animal, baby = rng.choice(list(YOUNG.items()))
        return _fact(rng.choice([f"what is a baby {animal} called", f"what do you call a baby {animal}", f"what is the name for a young {animal}"]),
                     f"A baby {animal} is called a {baby}.", [baby])
    if kind == "sound":
        animal, sound = rng.choice(list(SOUNDS.items()))
        return _fact(rng.choice([f"what sound does a {animal} make", f"what noise does a {animal} make", f"how does a {animal} sound"]),
                     f"A {animal} says {sound}.", [sound])
    word, opposite = rng.choice(list(OPPOSITES.items()))
    if rng.random() < 0.5:
        word, opposite = opposite, word
    return _fact(rng.choice([f"what is the opposite of {word}", f"opposite of {word}", f"what is the antonym of {word}"]), f"The opposite of {word} is {opposite}.", [opposite])


# open chat with a fixed reply set: opinions, jokes, advice requests that must be declined or deflected politely
CHAT_ASKS = [
    ("tell me a joke", "I am not very funny. I am better at math. Want a problem?", ["math", "problem"]),
    ("sing a song", "I cannot sing. I can do math, though.", ["cannot", "math"]),
    ("tell me a story", "I am not good at stories. I can do math and unit conversion.", ["math", "not good"]),
    ("write me a poem", "I am not good at poems. I can do math and unit conversion.", ["math", "not good"]),
    ("write my essay", "I cannot write essays. I can help with math problems.", ["cannot", "math"]),
    ("what is the meaning of life", "I do not know. I am better at math.", ["do not know", "math"]),
    ("do you have feelings", "I am a calculator program, so I do not have feelings.", ["program", "feelings"]),
    ("what is your favorite color", "I do not have one. What is yours?", ["do not have", "yours"]),
    ("what is your favorite number", "I like 7, but I am just a program. What is yours?", ["7", "program"]),
    ("what is your favorite food", "I do not eat. What is yours?", ["do not eat", "yours"]),
    ("where do you live", "I live on a TI-84 Plus CE calculator.", ["ti-84", "calculator"]),
    ("how old are you", "I am a new program, so I do not have an age.", ["program", "age"]),
    ("who made you", "I was built as a calculator project.", ["built", "project"]),
    ("who created you", "I was built as a calculator project.", ["built", "project"]),
    ("are you better than a normal calculator", "I can read word problems and explain answers, and my math tools are exact.", ["exact", "math"]),
    ("can you play a game", "I can quiz you with a math problem. Want one?", ["math", "quiz"]),
    ("give me a math problem", "Try this: what is 12 times 15?", ["12", "15"]),
    ("give me a hard problem", "Try this: factor x^2-5x+6.", ["factor"]),
    ("give me a practice problem", "Try this: solve 3x+4=19.", ["solve"]),
    ("quiz me", "Try this: what is 7 times 8?", ["7", "8"]),
    ("what should i ask you", "Try a word problem, an equation, or a unit conversion.", ["problem", "equation", "conversion"]),
    ("give me an example", "Try this: how many feet is 3 miles?", ["miles", "feet"]),
    ("show me what you can do", "Ask me something like: solve 2x+6=20, or convert 5 miles to kilometers.", ["solve", "convert"]),
    ("surprise me", "Try this: what is the integral of 2x from 0 to 5?", ["integral", "2x"]),
    ("i want to learn math", "Great. Tell me a topic like fractions, equations or integrals.", ["topic", "equation"]),
    ("teach me algebra", "I can solve and factor equations step by step. Give me one to start.", ["solve", "factor"]),
    ("how do i get better at math", "Practice a little every day and check each step. Give me a problem to try.", ["practice", "problem"]),
    ("is math useful", "Yes. It is used in science, money, building and computers.", ["yes", "science"]),
    ("why is math important", "It is used in science, money, building and computers.", ["science", "money"]),
    ("what is your purpose", "I help with math and unit conversion on a calculator.", ["math", "calculator"]),
    ("can you be my tutor", "I can help with math problems. Tell me where to start.", ["math", "problem"]),
    ("can you explain your answer", "Yes. Ask me a problem and I will give the answer and a short explanation.", ["answer", "explanation"]),
    ("why did you say that", "I try to give the answer and a short reason. Ask again if it is unclear.", ["answer", "reason"]),
    ("are you sure", "The math tools are exact. Check my reading of the question if it matters.", ["exact", "check"]),
    ("how do you know", "I use exact math tools for the numbers.", ["exact", "tools"]),
    ("can you do it again", "Yes. Tell me the problem again.", ["yes", "problem"]),
    ("try again", "Ok. Tell me the problem again.", ["problem"]),
    ("start over", "Ok. What is the new problem?", ["problem"]),
    ("new problem", "Ok. What is the new problem?", ["problem"]),
    ("next one", "Ok. What is the next problem?", ["problem"]),
    ("i have another one", "Go ahead.", ["go ahead"]),
    ("one more", "Go ahead.", ["go ahead"]),
    ("wait", "Ok. Take your time.", ["take your time"]),
    ("hold on", "Ok. Take your time.", ["take your time"]),
    ("give me a second", "Ok. Take your time.", ["take your time"]),
    ("are you still there", "Yes, I am here.", ["here"]),
    ("hello?", "Hi. I am here.", ["here"]),
]
CHAT_ASK_TAIL = ["", "", "", " please", " now", " calculator", " bot", " ok"]


@register("CH20", "chat", "open_chat", 22)
def ch20(rng):
    prompt, reply, hints = rng.choice(CHAT_ASKS)
    prefix = rng.choice(["", "", "", "hey, ", "ok ", "so ", "um ", "hi, ", "well "])
    return _chat(prefix + prompt + rng.choice(CHAT_ASK_TAIL), "open_chat", reply, hints)


@register("CH21", "chat", "greeting_with_name", 22)
def ch21(rng):
    name = rng.choice(FIRST_NAMES)
    prompt = rng.choice([f"hi i am {name}", f"hello my name is {name}", f"hey it's {name}", f"{name} here", f"hi, {name} here", f"this is {name}", f"hello, i'm {name}",
                         f"i am {name}, nice to meet you", f"my name is {name}, how are you", f"hey there, call me {name}"])
    return _chat(prompt, "greeting", f"Hi {name.title()}. How can I help?", [name, "hi", "help"])


@register("CH22", "chat", "chat_after_chat", 22)
def ch22(rng):
    first, reply1, _ = rng.choice(CHAT_ASKS)
    first = rng.choice(["", "hey, ", "ok ", "so ", "um ", "hi, ", "well ", "hey bot, ", "quick one: "]) + first + rng.choice(["", " please", " now", " bot", " today", " for me"])
    second_options = [("thanks", "You are welcome."), ("ok", "Ok. What next?"), ("cool", "Ask me another one any time."), ("bye", "Bye. Come back any time."),
                      ("thank you", "You are welcome."), ("nice", "Glad to help."), ("got it", "Great. Ask me another one any time."), ("lol", "Ha. Ask me a math question any time.")]
    remark, reply2 = rng.choice(second_options)
    case = _chat(remark + rng.choice(["", "", "!", " bot"]), "chat_after_chat", reply2, [reply2.split()[0].lower().strip(".")])
    case["history"] = [(first, reply1)]
    return case
