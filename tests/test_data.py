"""The training data has to be right, because the model can only be as right as its labels."""
import collections
import random
import re

from quotecheck.data import CLAIMS, HELD_OUT_CLAIMS, Maker, four_from_sentence, part_of
from quotecheck.facts import WORDS, Fact, edits, invent, say, slots_in
from quotecheck.moulds import change_mould, level_mould, tidy
from quotecheck.rules import numbers_in, numbers_match
from quotecheck.tokenizer import Tokenizer, clean

SENTENCES = ["net sales increased 5% to $10.5 billion in 2012 from $10.0 billion in 2011, primarily due to higher volumes.",
             "interest expense decreased $3 million, or 4%, in 2010 compared to 2009.",
             "operating profit fell by 12% to $88 million in fiscal 2018 from $100 million in fiscal 2017."]


def maker(seed=0):
    moulds = [m | {"slots": slots_in(m["mould"])} for m in map(change_mould, SENTENCES)]
    for name in ("gross margin", "capital expenditures", "net interest income", "staff costs"):
        moulds.append(moulds[0] | {"facts": moulds[0]["facts"] | {"metric": name}})
    return Maker(moulds, ["the board met in march."], random.Random(seed), CLAIMS)


def test_a_mould_gives_back_its_own_sentence():
    for sentence in SENTENCES:
        mould = change_mould(sentence)
        facts = {k: v for k, v in mould["facts"].items() if k != "up"}
        verb = re.search(r"increased|decreased|fell", sentence)[0]
        assert mould["mould"].format(verb=verb, **facts) == sentence


def test_a_mould_reads_the_right_facts():
    facts = change_mould(SENTENCES[0])["facts"]
    assert facts == {"metric": "net sales", "up": True, "pct": "5%", "now": "$10.5 billion", "period": "2012", "before": "$10.0 billion", "prior": "2011"}
    level = level_mould("rent expense was $9 million in 2010 and $7 million in 2009.")["facts"]
    assert (level["now"], level["period"], level["before"], level["prior"]) == ("$9 million", "2010", "$7 million", "2009")


def test_every_side_appears_once_with_each_answer():
    """The whole design rests on this: neither the claim nor the quote alone gives the answer away."""
    made = maker()
    for _ in range(400):
        for rows in (made.four(random.choice(made.moulds)), four_from_sentence(SENTENCES[0], made.rng)):
            for side in ("claim", "quote"):
                answers = collections.defaultdict(list)
                for row in rows:
                    answers[row[side]].append(row["proved"])
                assert all(sorted(a) == [0, 1] for a in answers.values()), rows


def test_edits_change_what_the_claim_shows():
    rng = random.Random(3)
    for _ in range(300):
        fact = invent("net sales", rng)
        for template in CLAIMS:
            shown, direction = slots_in(template), "{rose}" in template or "{up}" in template
            for kind, wrong in edits(fact, shown, direction, ["gross margin", "staff costs"], rng).items():
                if kind in ("forecast", "size"):  # these change the kind of statement, not a slot
                    continue
                same = all(getattr(fact, s) == getattr(wrong, s) for s in shown) and fact.metric == wrong.metric
                assert not (same and (not direction or fact.up == wrong.up)), (kind, template)


def test_invented_facts_add_up():
    rng = random.Random(5)

    def number(text):
        return float(re.search(r"[\d,.]+", text)[0].replace(",", ""))
    for _ in range(500):
        f = invent("revenue", rng)
        now, before, amount = number(f.now), number(f.before), number(f.amount)
        assert abs(abs(now - before) - amount) < 0.02 * max(1, amount) + 1e-6
        assert (now > before) == f.up
        assert abs(abs(now / before - 1) * 100 - number(f.pct)) < 0.6


def test_direction_words_never_cross():
    assert not set(WORDS[True]["rose"]) & set(WORDS[False]["rose"])
    text = say(Fact("revenue", up=False, pct="5%"), "{metric} {rose} {pct}", random.Random(0))
    assert any(text == f"revenue {w} 5%" for w in WORDS[False]["rose"])


def test_parts_do_not_overlap():
    assert part_of("ADI") == part_of("ADI") and {part_of(str(i)) for i in range(200)} == {"train", "calibrate", "test"}
    assert HELD_OUT_CLAIMS < set(CLAIMS)


def test_tidy_mends_split_text():
    assert tidy("sales rose 9% ( 9 % ) to $ 5 .") == "sales rose 9% to $5."


def test_numbers_rule():
    assert numbers_in("$84.2 million, up 12%") == {"84.2", "12"}
    assert numbers_match("Profit fell 5%", "Profit rose 5.0%")  # the hole this project is about
    assert not numbers_match("Profit rose 6%", "Profit rose 5%")


def test_tokenizer():
    tok = Tokenizer.load()
    name = {i: s for s, i in tok.vocab.items()}
    text = clean("Net sales rose 13.2 per cent to US$1.5bn \u2013 caf\u00e9 \u20ac3m")
    assert text == "net sales rose 13.2% to us$1.5 billion - caf\u00e9 \u20ac3 million"
    back = {c: b for b, c in tok.symbols.items()}
    assert bytes(back[c] for i in tok.encode(text) for c in name[i]).decode() == text


def test_size_of_a_change_is_not_a_level():
    """'Costs fell by $204 million' must never count as proof that costs were $204 million."""
    made, seen = maker(4), 0
    for _ in range(3000):
        rows = made.four(random.choice(made.moulds))
        if rows and rows[0]["kind"] == "size":
            seen += 1
            assert [r["proved"] for r in rows] == [1, 0, 0, 1]
            assert rows[0]["claim"] != rows[2]["claim"]
    assert seen > 20
