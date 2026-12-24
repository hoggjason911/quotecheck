# quotecheck

A small AI that reads a claim and a quote, and says whether the quote proves the claim. It runs on a laptop, with no account and no key.

```text
> python -m quotecheck.check --claim "Net profit fell 5%" --quote "Net profit rose 5% to $10 million."
NOT PROVED  (score -6.9; above 0 leans to proved)
Words it leaned on, and how the score moves without them: fell (+7.1), 5% (+0.2), Net (+0.1)
```

## Why it exists

My research agent writes facts about companies and has to give a quote for each one. Ordinary code checks that every number in the fact is also in the quote. That stops invented numbers. It can't stop "profit fell 5%" from passing with a quote that says profit **rose** 5%.

On an exam of 86 false claims whose numbers all appear in the quote, that rule catches none. This network catches 74.

**It's strict, though.** It also turns away about half of the true claims when they're worded differently from the quote. Today it's useful for flagging claims to look at, not for approving them alone.

## Results

![False claims caught, by type of mistake](results/by_mistake.svg)

Three exams. The quotes come from reports held back from training. One of the 59 practice quotes turned out to share a sentence with a training document. None of the 43 sealed ones do.

| Exam | Matching numbers | This model | False claims caught | True claims accepted |
|---|---|---|---|---|
| Generated claims (4,000) | 56.6% | 92.5% | 1,807 of 2,000 | 1,894 of 2,000 |
| Practice exam, natural wording (236) | 51.3% | 78.0% | 95 of 118 | 89 of 118 |
| **Sealed exam, natural wording (172)** | **49.4%** | **67.4%** | **74 of 86** | **42 of 86** |

**The sealed exam is the one to believe.** It was written before any mistakes were read and marked once, after the model was frozen. With 172 claims the true figure could be anywhere from 60% to 74%. The practice exam guided some choices, so its score is flattering, and the gap between the two shows by how much.

Accuracy depends on where the line is drawn. Ranking doesn't: given one true and one false claim from the sealed exam, the network scores the true one higher 84% of the time.

### What each step added

| Network | Generated | Practice | Sealed |
|---|---|---|---|
| 6 layers, generated claims only | 90.8% | 66.5% | 63.9% |
| 6 layers, plus 84,000 claims people wrote | 92.4% | 72.5% | 66.9% |
| 12 layers, plus 360 natural claims about company reports | 92.5% | 78.0% | 67.4% |

Pretraining matters most of all. The 6-layer network was also started from random numbers and shown the same first 40,960 examples. It was still at 50.0% on generated claims, a coin toss, when the pretrained one had reached 79.1%. That run was stopped a quarter of the way through, so it may have got going later.

On the sealed exam these steps are too close together to rank. On the practice exam the climb is clear.

### An acceptance line, and where its promise breaks

[`threshold.py`](quotecheck/threshold.py) works like audit sampling. It picks the lowest score to accept at, so that with 95% confidence no more than a chosen share of false claims gets through.

| Limit promised | Generated: let through | Sealed: let through | Sealed: true claims kept |
|---|---|---|---|
| 10% | 8.4% | 14.0% (12 of 86) | 41 of 86 |
| 5% | 4.2% | 5.8% (5 of 86) | 25 of 86 |
| 2% | 2.1% | 4.7% (4 of 86) | 11 of 86 |

On claims like the ones it was set on, the line does about what it says. On naturally worded claims it lets more through at every limit. A promise from one kind of data doesn't carry over to another, so the line needs setting on real claims before anyone relies on it.

## How it works

```mermaid
flowchart LR
    A[Claim and quote] --> B[Cut into pieces]
    B --> C[12 transformer layers compare every piece with every other]
    C --> D[One score]
    D -->|above the line| E[Proved]
    D -->|below| F[Not proved, and which words mattered]
```

- **The transformer is written out**, about 100 lines in [`model.py`](quotecheck/model.py). A test checks that it gives the same answers as the Hugging Face version of RoBERTa. It starts from RoBERTa's weights, as they come inside spaCy's English model, with the vocabulary cut from 50,265 pieces to 14,644.
- **Real sentences are used as moulds.** The facts are cut out of about 1,100 sentences from annual reports and other facts poured in, so the wording is real and the right answer is known. See [`moulds.py`](quotecheck/moulds.py).
- **Examples come in sets of four**, so that neither side gives the answer away alone. A model shown only the claims scores exactly 50.0% on this data. With the usual recipe, true claims plus broken copies, it scores 57.8% without ever seeing a quote ([`claim_only.py`](experiments/claim_only.py)). The idea of near-identical pairs comes from contrast sets and VitaminC, listed below.

**New to this?** [GUIDE.md](GUIDE.md) explains the hard parts from the start, with the attention sum worked by hand.

## Try it

You need Python 3.10 or newer and [Git](https://git-scm.com). The download is about 100 MB, plus PyTorch.

Windows (PowerShell), from the project folder:

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m quotecheck.check --claim "Costs were $204 million" --quote "Costs fell by $204 million in 2019."
```

In PowerShell, put a backtick before each `$` inside double quotes, or use single quotes.

Mac or Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m quotecheck.check --claim 'Costs were $204 million' --quote 'Costs fell by $204 million in 2019.'
```

One check takes well under a second on an ordinary processor once the model has loaded.

## Where it fails

- **It's strict with rewording.** "SG&A rose by a third" is turned away when the quote says 33%. So are "held steady" and "swung to a gain". This is the main thing to fix.
- **A change read as a total.** "Net interest was $16 million" gets through when the quote says net interest *rose by* $16 million. It caught 8 of 14 on the sealed exam, its weakest type.
- **It doesn't do sums**, and it doesn't know anything the quote doesn't say.
- **English company reports only**, mostly from the United States.
- **The natural exams were written by Claude and nobody independent has checked the answers yet.** Claude also wrote the 360 natural training claims, so the exams may suit this model more than a stranger's claims would.
- **It hasn't been compared with a large model**, and it isn't connected to the research agent yet.

## Run the tests, or train it again

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests
python -m quotecheck.evaluate assets/model-int8.pt --exams data/test.jsonl data/handwritten.jsonl data/sealed.jsonl
```

Training took 2 hours 41 minutes on four processor cores, without a graphics card.

```bash
python experiments/base_weights.py <spaCy wheel> <folder with FinQA and TAT-QA> base.pt
python -m quotecheck.data --sources <folder with FinQA and TAT-QA>
python -m quotecheck.human --vitaminc vitaminc.zip --mnli mnli.zip
python -m quotecheck.train --base base.pt --layers 12 --out runs/deep
python -m quotecheck.export runs/deep
```

The first two commands rebuild the same files exactly. The wheel is `en_core_web_trf` 3.8.0 from spaCy's releases page, and reading it needs `pip install msgpack`.

## Built on

| What | Used for | Licence |
|---|---|---|
| [FinQA](https://github.com/czyssrs/FinQA) | Sentences from annual reports | MIT |
| [TAT-QA](https://github.com/NExTplusplus/TAT-QA) | Sentences from annual reports | CC BY 4.0 |
| [VitaminC](https://github.com/TalSchuster/VitaminC) | Claims people wrote about Wikipedia edits | Wikipedia's terms, or CC BY-SA 3.0 |
| MultiNLI, in VitaminC's copy | Whether one sentence follows from another | See its own licence |
| RoBERTa, from [spaCy's English model](https://github.com/explosion/spacy-models) | Starting weights | MIT |

Reading behind it:

- [When FEVER Meets Finance](https://aclanthology.org/2026.finnlp-1.42.pdf) (2026) found that models trained on general fact checking got 98.8% on copied claims and about a third or less when one detail was changed.
- [Contrast sets](https://arxiv.org/abs/2004.02709v2) (2020) and [VitaminC](https://arxiv.org/abs/2103.08541v1) (2021) on testing with near-identical pairs.
- [Learn then Test](https://arxiv.org/abs/2110.01052v4) (2021) on thresholds with a stated error limit.

---

The code, the generated data, the exams and this page were written with Claude.
