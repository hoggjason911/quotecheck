"""A stated figure, the ways to say it, and the ways to get it wrong.

Every training example starts as a Fact. Say it once as a quote and once as a claim and the quote
proves the claim. Change one thing before saying the claim and it doesn't.
"""
import random
import re
from dataclasses import dataclass, replace

SLOTS = ("pct", "amount", "now", "before", "period", "prior")


@dataclass(frozen=True)
class Fact:
    metric: str
    up: bool | None = None  # None: a level was given, with no direction
    pct: str | None = None
    amount: str | None = None  # the size of the change
    now: str | None = None
    before: str | None = None
    period: str | None = None
    prior: str | None = None
    forecast: bool = False

    def has(self, slots) -> bool:
        return all(getattr(self, s) for s in slots)


# ---------------------------------------------------------------- how a claim can say it
# {rose} is a verb, {up} is "up", {higher} is "higher", {rise} is "increase": all follow the direction.
CLAIMS = """
{metric} {rose} {pct}
{metric} {rose} by {pct} in {period}
{metric} {rose} {pct} to {now}
{metric} {rose} {pct} to {now} in {period}
{metric} {rose} by {amount}
{metric} {rose} {amount}, or {pct}
{metric} {rose} by {amount} to {now}
{metric} {rose} by {amount} in {period}
{metric} {rose} to {now} in {period}
{metric} {rose} to {now} from {before}
{metric} {rose} from {before} to {now}
{metric} {rose} from {before} in {prior} to {now} in {period}
{metric} {rose} in {period}
{metric} {rose} compared with {prior}
{metric} was {up} {pct}
{metric} was {up} {pct} on {prior}
{metric} was {up} {pct} at {now}
{metric} was {up} {amount} on the year before
{metric} was {pct} {higher} in {period}
{metric} was {pct} {higher} than in {prior}
{metric} was {amount} {higher} than in {prior}
{metric} was {higher} in {period} than in {prior}
{metric} was {now}, {up} {pct}
{metric} was {now}, {up} from {before}
{metric} was {now} in {period}, {up} from {before} in {prior}
{metric} came in at {now}, {up} {pct}
{metric} came in at {now}, {pct} {higher} than the previous year
{metric} for {period} was {now}, {up} {amount}
{metric} of {now} was {up} {pct} on the year before
{metric} of {now} was {pct} {higher} than in {prior}
in {period}, {metric} {rose} {pct}
in {period}, {metric} {rose} to {now}
in {period}, {metric} {rose} by {amount} to {now}
there was a {pct} {rise} in {metric}
there was {rise_a} of {amount} in {metric}
it reported a {pct} {rise} in {metric} for {period}
it reported {metric} of {now}, {up} {pct}
it reported {metric} of {now} for {period}, {up} from {before}
the {rise} in {metric} was {amount}
the {rise} in {metric} was {pct}, taking it to {now}
{metric} saw {rise_a} of {pct} in {period}
{metric} {rose} by {pct} between {prior} and {period}
compared with {prior}, {metric} {rose} {pct}
compared with {prior}, {metric} was {up} {amount}
{metric} was {now} in {period}
{metric} was {now} for {period}
{metric} was {before} in {prior}
{metric} came to {now} in {period}
{metric} reached {now}
{metric} stood at {now} at {period}
{metric} was {now}
{metric} was {now}, compared with {before}
{metric} was {now} in {period}, compared with {before} in {prior}
{metric} went from {before} in {prior} to {now} in {period}
{metric} went from {before} to {now}
it reported {metric} of {now}
it reported {metric} of {now} in {period}
it recorded {before} of {metric} in {prior}
in {period}, {metric} was {now}
in {prior}, {metric} was {before}
{metric} had been {before} in {prior}
{metric} changed by {pct}
{metric} changed by {amount} in {period}
""".strip().splitlines()

FORECASTS = """
{metric} is expected to {go_up} {pct}
{metric} is expected to {go_up} by {pct} in {period}
{metric} is expected to {go_up} to {now} in {period}
{metric} is forecast to be {now} in {period}
it expects {metric} to {go_up} by {amount}
it expects {metric} to {go_up} {pct} to {now}
it expects {metric} of {now} for {period}
{metric} is projected to reach {now} in {period}
{metric} should be {up} {pct} in {period}
its guidance is for {metric} of {now} in {period}
""".strip().splitlines()

# ---------------------------------------------------------------- how a report can say it
QUOTES = """
{metric} {rose} {pct} to {now} in {period} from {before} in {prior}.
{metric} {rose} {amount}, or {pct}, to {now} for {period}, compared to {before} for {prior}.
{metric} {rose} {amount}, or {pct}, in {period} compared to {prior}.
{metric} of {now} {rose} {pct} compared to {prior}.
{metric} of {now}, {up} {pct} year-on-year.
{metric} {up} {pct} to {now} ({prior}: {before}).
{metric} was {now} for {period}, {rise_a} of {pct} from {before} for {prior}.
{metric} for {period} totaled {now}, {rise_a} of {amount} from {prior}.
{metric}: {now} in {period} vs. {before} in {prior}, {up} {pct}.
{metric} was {up} {amount} on the prior corresponding period, at {now}.
{rise_a} of {pct} was recorded in {metric}, which finished {period} at {now}.
we delivered {metric} of {now}, {pct} {higher} than {prior}.
{period} {metric} came in at {now}, versus {before} in {prior}.
{metric} {rose} by {amount} during {period}.
{metric} was {pct} {higher} in {period} than in {prior}, {rise_a} of {amount}.
{metric} was {now} in {period}.
{metric} for {period} totaled {now}.
{metric} of {now} was recorded.
{metric} {rose} {amount}.
{metric} {rose} by {amount}, or {pct}.
{metric} {rose} by {pct} in {period}.
{metric} {rose} by {pct} to {now} for {period}.
{metric} {rose} {pct}, driven by demand in most regions, partially offset by currency movements.
""".strip().splitlines()

QUOTE_FORECASTS = """
we expect {metric} to {go_up} by {pct} in {period}.
we expect {metric} to {go_up} {pct} to approximately {now} in {period}.
for {period}, the company expects {metric} of {now}.
{metric} is anticipated to {go_up} by {amount}, or {pct}, in {period}.
the board is targeting {metric} of {now} for {period}, {rise_a} of {pct}.
guidance for {period}: {metric} of {now}, {up} {pct}.
management estimates that {metric} could {go_up} {pct} to {now} during {period}.
""".strip().splitlines()

WORDS = {
    True: {"rose": "rose increased grew climbed jumped advanced surged".split() + ["went up", "edged up"],
           "go_up": ["increase", "rise", "grow", "go up", "climb"], "up": ["up", "up by", "an increase of"],
           "higher": ["higher", "more", "above"], "rise": ["increase", "rise", "gain", "jump"]},
    False: {"rose": "fell decreased declined dropped slid slipped shrank eased".split() + ["went down", "came down"],
            "go_up": ["decrease", "fall", "decline", "go down", "drop"], "up": ["down", "down by", "a decrease of"],
            "higher": ["lower", "less", "below"], "rise": ["decrease", "fall", "decline", "drop"]},
}
DIRECTION = re.compile(r"\{(?:rose|go_up|up|higher|rise|rise_a)\}")


def slots_in(template: str) -> set[str]:
    return set(re.findall(r"\{(\w+)\}", template)) & set(SLOTS)


def shows_direction(template: str) -> bool:
    return bool(DIRECTION.search(template)) or "{verb}" in template


# Other names for the same line of the accounts. The model should not need the exact words.
ALIASES = [("net sales", ["sales", "revenue"]), ("revenues", ["revenue", "sales"]), ("net revenue", ["revenue", "net revenues"]), ("net income", ["net profit", "net earnings", "profit after tax"]),
           ("operating income", ["operating profit", "operating earnings"]), ("operating profit", ["operating income"]), ("income from operations", ["operating income"]),
           ("research and development expenses", ["r&d expenses", "r&d spending"]), ("selling, general and administrative expenses", ["sg&a", "overheads"]),
           ("general and administrative expenses", ["g&a expenses", "administrative costs"]), ("sales and marketing expenses", ["sales and marketing costs"]),
           ("capital expenditures", ["capex", "capital spending"]), ("cash provided by operating activities", ["operating cash flow", "cash from operations"]),
           ("net cash provided by operating activities", ["operating cash flow"]), ("diluted earnings per share", ["diluted eps"]), ("earnings per share", ["eps"]),
           ("cost of sales", ["cost of goods sold"]), ("cost of revenue", ["cost of sales"]), ("effective tax rate", ["tax rate"]), ("interest expense", ["interest costs", "interest cost"]),
           ("rent expense", ["rent", "rental costs"]), ("amortization expense", ["amortisation"]), ("depreciation and amortization", ["d&a"]), ("provision for income taxes", ["income tax expense", "tax expense"]),
           ("expenses", ["costs", "expense"]), ("costs", ["expenses"]), ("headcount", ["staff numbers"]), ("shipment volume", ["shipments"]), ("total ", [""])]


def alias(metric: str, rng: random.Random) -> str:
    for name, others in ALIASES:
        if re.search(rf"(?<!\w){name}(?!\w)" if name.strip() == name else rf"^{name}", metric):
            return metric.replace(name, rng.choice(others), 1)
    of = re.match(r"^(\w+) (?:of|from|in) (?:our |the )?([\w& ]{4,30})$", metric)
    return f"{of[2]} {of[1]}" if of else metric


def _agree(text: str, metric: str) -> str:
    """'sales was' -> 'sales were'."""
    if re.search(r"[^s]s$", metric):
        text = re.sub(rf"({re.escape(metric)}(?: for [^,]+?)?) was\b", r"\1 were", text, count=1)
    return text


def say(fact: Fact, template: str, rng: random.Random) -> str:
    """Fill a template. A template that shows a direction needs a fact that has one."""
    values = {s: getattr(fact, s) for s in SLOTS} | {"metric": fact.metric}
    if fact.up is not None:
        words = {k: rng.choice(v) for k, v in WORDS[fact.up].items()}
        if not re.search(r", \{up\} \{(?:pct|amount)\}", template):
            words["up"] = "up" if fact.up else "down"
        if "was {higher}" in template:
            words["higher"] = "higher" if fact.up else "lower"
        article = "an" if words["rise"][0] in "aeiou" else "a"
        words["rise_a"] = f"{article} {words['rise']}"
        words["verb"] = rng.choice(["increased", "rose", "grew"] if fact.up else ["decreased", "fell", "declined"])
        values |= words
    text = template.format(**values)
    text = _agree(text, fact.metric)
    return re.sub(r"\b(in|for|during|at|than|of|between|and|with|on) (in|for|during|at) ", r"\1 ", text)


# ---------------------------------------------------------------- how it can go wrong
_FLIPS = [("gross", "net"), ("operating", "net"), ("underlying", "statutory"), ("adjusted", "reported"), ("domestic", "international"),
          ("north america", "europe"), ("asia", "europe"), ("basic", "diluted"), ("short-term", "long-term"), ("interest income", "interest expense"),
          ("assets", "liabilities"), ("receivable", "payable"), ("current", "deferred"), ("revenue", "profit"), ("revenues", "costs"),
          ("sales", "expenses"), ("income", "expense"), ("profit", "revenue"), ("costs", "margins"), ("consumer", "commercial"),
          ("product", "service"), ("before tax", "after tax"), ("investing", "financing"), ("north american", "european"),
          ("marketing", "research"), ("wholesale", "retail"), ("pension", "lease"), ("loans", "deposits"), ("volume", "price")]
# Words that change which figure is meant when they come or go: revenue isn't cost of revenue.
_QUALIFIERS = ["cost of ", "adjusted ", "underlying ", "normalised ", "net ", "gross ", "total ", "comparable ", "organic ", "average ", "operating ", "other ", "non-"]


def other_metric(metric: str, pool: list[str], rng: random.Random) -> str:
    """Usually a near miss, such as net for gross. Otherwise a different line of the accounts."""
    near = [re.sub(rf"\b{a}\b", b, metric, count=1) for pair in _FLIPS for a, b in (pair, pair[::-1]) if re.search(rf"\b{a}\b", metric)]
    near += [metric.replace(q, "", 1) for q in _QUALIFIERS if metric.startswith(q) and len(metric) > len(q) + 4 and q != "total "]
    near += [q + metric for q in rng.sample(["cost of ", "underlying ", "adjusted ", "comparable ", "average "], 1) if q not in metric and rng.random() < 0.5]
    if near and rng.random() < 0.65:
        return rng.choice(near)
    while (other := rng.choice(pool)) in metric or metric in other:
        pass
    return other


def _shift_year(text: str, rng: random.Random) -> str:
    step = rng.choice([-2, -1, 1, 2])
    return re.sub(r"(?:19|20)\d\d", lambda m: str(int(m[0]) + step), text)


def _new_number(text: str, rng: random.Random) -> str:
    digits = [i for i, c in enumerate(text) if c.isdigit()]
    i = rng.choice(digits)
    return text[:i] + rng.choice([d for d in ("123456789" if i == digits[0] else "0123456789") if d != text[i]]) + text[i + 1:]


def edits(fact: Fact, shown: set[str], direction: bool, pool: list[str], rng: random.Random) -> dict[str, Fact]:
    """Every wrong version of this fact that a reader of the claim could notice.

    `shown` holds the slots that both the quote and the claim state. An edit to anything else
    would leave the claim unprovable for a reason the labels wouldn't show.
    """
    out = {"metric": replace(fact, metric=other_metric(fact.metric, pool, rng)), "forecast": replace(fact, forecast=not fact.forecast)}
    if direction and fact.up is not None:
        swap = fact.now and fact.before and rng.random() < 0.5
        out["direction"] = replace(fact, up=not fact.up, now=fact.before if swap else fact.now, before=fact.now if swap else fact.before)
    if fact.period and fact.prior and shown & {"period", "prior"}:
        out["period"] = replace(fact, period=fact.prior, prior=fact.period)
    elif "period" in shown:
        out["period"] = replace(fact, period=_shift_year(fact.period, rng))
    if fact.amount and fact.now and shown & {"amount", "now"}:
        out["role"] = replace(fact, amount=fact.now, now=fact.amount)
    if fact.amount and fact.up is not None and not fact.forecast and shown <= {"amount", "period"} and "amount" in shown:
        # "Costs fell by $204 million" read as "costs were $204 million"
        out["size"] = Fact(fact.metric, now=fact.amount, period=fact.period)
    if fact.now and fact.before and shown & {"now", "before"} and not direction:
        out["role"] = replace(fact, now=fact.before, before=fact.now)
    money = [s for s in ("now", "amount", "before") if s in shown and re.search("million|billion", getattr(fact, s) or "")]
    if money:
        swap_scale = {s: re.sub("million|billion", lambda m: "billion" if m[0] == "million" else "million", getattr(fact, s))
                      for s in ("now", "amount", "before") if getattr(fact, s)}
        out["scale"] = replace(fact, **swap_scale)
    numbers = [s for s in ("pct", "amount", "now", "before") if s in shown]
    if numbers:
        slot = rng.choice(numbers)
        out["number"] = replace(fact, **{slot: _new_number(getattr(fact, slot), rng)})

    def noticeable(other: Fact) -> bool:
        return other.up is None and fact.up is not None or (other.metric, other.forecast) != (fact.metric, fact.forecast) or (direction and other.up != fact.up) \
            or any(getattr(other, s) != getattr(fact, s) for s in shown)
    return {kind: other for kind, other in out.items() if noticeable(other)}


# ---------------------------------------------------------------- invented facts, to pour into real moulds
def _money(value: float, unit: str, places: int) -> str:
    return f"${value:,.{places}f} {unit}".strip()


def invent(metric: str, rng: random.Random) -> Fact:
    """A made-up fact whose arithmetic holds together."""
    unit, places = rng.choice([("million", 1), ("million", 0), ("billion", 1), ("billion", 2), ("", 0)])
    before = round(rng.choice([rng.uniform(1, 12), rng.uniform(12, 95), rng.uniform(95, 950)]) * (1000 if not unit else 1), places)
    pct = rng.choice([rng.uniform(1, 12), rng.uniform(5, 45)])
    up = rng.random() < 0.5
    now = round(before * (1 + pct / 100 * (1 if up else -1)), places)
    if now == before:
        now = before + (1 if up else -1) * 10 ** -places
    pct = abs(now / before - 1) * 100
    year = rng.randint(2001, 2026)
    period, prior = rng.choice([(f"{year}", f"{year - 1}"), (f"fiscal {year}", f"fiscal {year - 1}"),
                                (f"the {(q := rng.choice(['first', 'second', 'third', 'fourth']))} quarter of {year}", f"the {q} quarter of {year - 1}"),
                                (f"the year ended june 30, {year}", f"the year ended june 30, {year - 1}"),
                                (f"fy{year % 100:02}", f"fy{(year - 1) % 100:02}"), (f"the half year to december {year}", f"the half year to december {year - 1}")])
    return Fact(metric, up, f"{pct:.{rng.choice([0, 1])}f}%" if pct >= 1 else f"{pct:.1f}%", _money(abs(now - before), unit, places),
                _money(now, unit, places), _money(before, unit, places), period, prior)
