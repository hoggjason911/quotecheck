# The hard parts, explained

This is for anyone who wants to understand the code well enough to change it or argue about it. No maths beyond multiplying and adding is needed. Read it with the files open.

## 1. The problem in one example

> **Quote:** Net profit rose 5% to $10 million in 2025.
> **Claim:** Net profit fell 5% to $10 million in 2025.

Every number in the claim is in the quote. Nearly every word is too. A checker that matches words and numbers says yes. Only a checker that knows "fell" and "rose" are opposites, and that both describe the same net profit, says no.

## 2. Text becomes pieces, pieces become lists of numbers

[`tokenizer.py`](quotecheck/tokenizer.py) cuts text into pieces from a fixed list of 14,644. Common words are one piece. Rare words are several. `13.2%` becomes `13`, `.`, `2`, `%`.

**The network never sees 13.2 as an amount.** It sees four pieces in a row. That's why models like this one can mix up similar numbers, and why exact number matching stays the job of ordinary code.

Each piece then becomes a list of 768 numbers, called an embedding. Pieces used in similar ways have similar lists. A second list is added for the position, because otherwise "A beat B" and "B beat A" would look the same.

## 3. Attention, by hand

Attention lets a piece gather information from other pieces. It's 10 lines in [`model.py`](quotecheck/model.py). Here it is with three words and lists of two numbers instead of 768.

"fell", in the claim, asks a question. As numbers, say the question is `[1, 2]`. Three words in the quote each hold up a label:

| Word | Label | Question × label | Divided by √2 | Share of attention |
|---|---|---|---|---|
| rose | `[1, 1.5]` | 1×1 + 2×1.5 = 4 | 2.83 | 92% |
| 5% | `[1, -1]` | 1×1 + 2×(-1) = -1 | -0.71 | 3% |
| 2019 | `[-1, 0.5]` | 1×(-1) + 2×0.5 = 0 | 0 | 5% |

The last column is softmax: raise *e* to each score, then divide by the total, so the shares add up to 100%. "fell" now takes 92% of its new information from "rose". The next layer has both words in one place and can notice that they clash.

Nobody writes those questions and labels. Training finds them.

- **Why divide by √2?** Two is the length of the lists. Longer lists give bigger scores, and big scores push softmax to 100% and 0%, where learning stalls. In the real model it's √64.
- **Why 12 heads?** Each runs this with its own questions, so one can link directions while another links years.
- **Why is `x + ...` everywhere?** Each layer adds a correction to its input instead of replacing it. Without that, deep networks are very hard to train.

## 4. Where the knowledge comes from

The network starts from RoBERTa, which was trained to fill in blanked-out words across a huge amount of text. To guess the blank in "profits ____ by 5% after a poor year", it helps to know how profits, poor years and falling go together. That's **pretraining**.

**Fine-tuning** then nudges the same weights towards one task, with a small step size (0.00003) so the old knowledge survives.

To see what that's worth, the same network was started from random numbers. After 40,960 examples it was still guessing at 50%, when the pretrained one had reached 79%. It had to learn English before it could learn the job.

The first networks here used 6 of RoBERTa's 12 layers, which trains twice as fast. The final one uses all 12.

## 5. Why the examples come in fours

The obvious way to make training data is to take true claims and break them. It goes wrong quietly. Broken claims are a bit odd ("sales fell... driven by strong demand"), so a network can learn to spot odd claims and never look at the quote.

So each fact makes four examples:

| | Claim: profit **rose** 5% | Claim: profit **fell** 5% |
|---|---|---|
| **Quote: profit rose 5%** | proved | not proved |
| **Quote: profit fell 5%** | not proved | proved |

Look down a column: the same claim is right once and wrong once. Look along a row: same for the quote. Anything that reads one side only scores exactly 50%. The only way to win is to compare.

Programmers will recognise XOR, a classic puzzle for simple models. It shows in the training log: the network sits at a coin toss for several hundred steps, and then something clicks.

`test_every_side_appears_once_with_each_answer` in [`tests/test_data.py`](tests/test_data.py) checks this property.

## 6. Moulds: natural sentences with facts we control

Made-up sentences are too tidy and real ones have no labels. [`moulds.py`](quotecheck/moulds.py) gets both. It finds a real sentence like

> net sales increased 5% to $10.5 billion in 2012 from $10.0 billion in 2011, primarily due to higher volumes.

and cuts out the facts, leaving `{metric} {verb} {pct} to {now} in {period} from {before} in {prior}, primarily due to higher volumes.` Pour in other facts and the sentence still sounds like a company report, and we know exactly what it says.

## 7. What training does

For each batch of 32 examples ([`train.py`](quotecheck/train.py)):

1. The network gives each pair a score. Above 0 leans to "proved".
2. The loss measures how wrong it was. Being confidently wrong costs far more than being unsure. A coin toss scores 0.693, so that's the number to beat.
3. Working backwards, calculus gives each of the network's roughly 97 million weights a direction that would have helped.
4. Every weight moves a tiny step that way.

## 8. The acceptance line, and the auditor's 59

A score isn't a decision. Where should the line go?

An auditor testing invoices faces the same thing. Suppose a control is only worth relying on if it fails less than 5% of the time. Test 59 items and find no failures. If the true failure rate were 5%, a clean run of 59 would happen with probability 0.95⁵⁹ = 4.8%. That's unlikely enough to rule it out, with 95% confidence. With one failure, you'd need 93.

[`threshold.py`](quotecheck/threshold.py) does this for the network. It scores false claims from companies held back from training, then lowers the line for as long as the slips it can see still rule out a slip rate above the limit. `test_the_promise_is_kept` runs the whole thing 2,000 times on simulated data and counts how often the promise breaks.

**The promise is about claims like the ones in the sample.** An audit sample from one branch says nothing about another. On generated claims, the 5% line let 4.2% through. On naturally worded ones it let 5.8% through, and the 2% line let 4.7% through.

## 9. Questions worth being able to answer

- **Why not ask a large model to do the checking?** You could, and it would probably do better. This one runs on a laptop for nothing, keeps documents on your machine, gives the same answer every time, and can be tested thousands of times. The real comparison hasn't been run yet.
- **Why keep the number rule?** It's exact and never tires. The network is for what the rule can't see.
- **What does "accuracy" hide?** Two different mistakes. On the sealed exam it caught 86% of false claims and accepted only 49% of true ones, and the single figure, 67%, tells you neither.
- **Why two exams?** The practice one was used while making choices. The sealed one was written before any errors were read, and marked once at the end. The scores were 78% and 67%. Reporting only the first would have been misleading.
- **Why is it so strict?** In training, a claim that named a different line of the accounts was nearly always false. It learned that a changed name means trouble, and real writers change names all the time. That's a flaw in the training data, not in the network.
- **Who checked the exams?** Nobody independent. That's the biggest weakness, and section 10 starts there.

## 10. Do these yourself

Roughly in order of difficulty.

1. **Run it.** Try your own claims with `python -m quotecheck.check` and guess the answer first.
2. **Mark 50 claims by hand.** Open `data/sealed.jsonl`, hide the `proved` column and judge 50 yourself. Compare. Any disagreement is worth writing up, and it makes the exam yours.
3. **Break it.** Find five claims it gets wrong with `python -m quotecheck.check`. Look for the pattern.
4. **Fix the strictness.** Write 100 more true claims that reword the quote heavily, add them to `data/natural.jsonl` and train again. You'll need a new sealed exam, because this one has now been seen.
5. **Teach it totals.** Its weakest type is a change read as a total. Find where `size` is made in `facts.py`, make more of it, add a test and see whether the `role` row moves without hurting the others.
6. **Compare it with Claude.** Send the sealed exam to Claude and put the two scores side by side, with the cost and the time.
