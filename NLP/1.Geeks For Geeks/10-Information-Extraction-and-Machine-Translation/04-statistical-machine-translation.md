# 10.4 Statistical Machine Translation

> **In one line:** **Statistical Machine Translation (SMT)** learns from a large **parallel corpus** (the same sentences in two languages) how likely each translation is, and picks the target sentence with the highest probability.

## Simple idea

A traveller has a huge pile of menus printed in two languages. For a new sentence, they ask two questions. Which pieces usually translate to which? And which version would a native speaker actually say? They pick the option that scores well on both.

## Key points

- SMT learns from data. Nobody writes grammar rules by hand.
- Two models work together. The **translation model** checks faithfulness and is learned from the parallel corpus. The **language model** checks fluency and is learned from plain target-language text, often with n-grams (see 4.4).
- **Word alignment** links each source word to the target word(s) it translates to. The **IBM models** learn it.
- **Phrase-based SMT** translates chunks of words and reorders them. A **decoder** searches for the best-scoring sentence.
- Limits (GfG): trouble with ambiguity, wrong word order, weak on new domains, and usually lower quality than neural translation (10.5).

## The noisy-channel formula

```text
e* = argmax over e of P(e | f)  =  argmax over e of P(f | e) x P(e)
```

- f = the foreign (source) sentence. e = a candidate English (target) sentence. argmax = pick the e with the biggest value.
- P(f | e) = **translation model**. P(e) = **language model**.
- Bayes' rule gives P(e | f) = P(f | e) x P(e) / P(f). P(f) is the same for every candidate, so it drops out.
- GfG writes the same formula with the letters swapped (e as source, f as target).

Worked example: translate German "das Haus" (made-up numbers):

```text
Candidate e   P(f|e)   P(e)     P(f|e) x P(e)
the house     0.30     0.0100   0.003000   <- best
house the     0.30     0.0001   0.000030
the home      0.10     0.0080   0.000800
```

The translation model alone cannot tell "the house" from "house the" (same words). The language model fixes the word order.

## Word alignment and the IBM models

- **IBM Model 1**: only word-translation probabilities t(f | e). Word order is ignored.
- **Model 2** adds position probabilities. **Model 3** adds **fertility**: one word can become several (English "not" becomes French "ne ... pas"). **Models 4 and 5** improve reordering.
- They are trained with **EM** (expectation-maximization): start with equal probabilities, count likely alignments, re-estimate, repeat.

## Phrase-based SMT (GfG's steps)

1. Split the source sentence into phrases (five in GfG's English-to-French figure), and translate each one with a **phrase table** learned from the parallel corpus.
2. Reorder the phrases. Each gets a **distortion value** D: D = 0 stays in place, D > 0 moves right, D < 0 moves left (GfG's figure: D1 = 0, D2 = +1, D3 = -2, D4 = +1, D5 = 0).
3. The **decoder** combines the translation, language and distortion scores, and uses beam search to find the best sentence.

## BLEU in plain words

**BLEU** (Bilingual Evaluation Understudy) compares a machine translation with human reference translations. It counts the 1- to 4-word sequences (n-grams) that also appear in the reference. A word counts at most as often as it appears in the reference (**clipping**). A **brevity penalty** lowers the score of outputs that are too short. The score goes from 0 to 1 (often shown as 0 to 100).

## Code: IBM Model 1 and BLEU with NLTK

```python
from nltk.translate import AlignedSent, IBMModel1
from nltk.translate.bleu_score import sentence_bleu

bitext = [AlignedSent(["das", "haus"], ["the", "house"]),    # (German, English)
          AlignedSent(["das", "buch"], ["the", "book"]),
          AlignedSent(["ein", "buch"], ["a", "book"])]
ibm1 = IBMModel1(bitext, 10)                 # 10 rounds of EM
t = ibm1.translation_table                   # t[german][english]
print(round(t["haus"]["house"], 3), round(t["das"]["house"], 3))   # 0.974 0.026
print(bitext[0].alignment)                   # 0-0 1-1 : das-the, haus-house

ref = ["the cat sat on the mat".split()]
cand = "the cat is on the mat".split()
print(round(sentence_bleu(ref, cand, weights=(0.5, 0.5)), 3))      # 0.707
```

After 1 round of EM, "house" is split 50/50 between "das" and "haus". After 10 rounds, EM has learned that "das" goes with "the" (they appear together twice), so "haus" must be "house". BLEU-2 by hand: 5 of 6 single words match and 3 of 5 word pairs match ("the cat", "on the", "the mat"). BLEU-2 = sqrt(5/6 x 3/5) = sqrt(0.5) = **0.707**. Both sentences have 6 words, so the brevity penalty is 1. (GfG's own code only looks whole sentences up in a Python dictionary.)

## Remember for exams

- e* = argmax P(f | e) x P(e): translation model (faithful) x language model (fluent).
- IBM Model 1 learns word-translation probabilities with EM. Model 3 adds fertility.
- Phrase-based SMT: phrase table + distortion (reordering) + language model, searched by a decoder.

---

Source: [Statistical Machine Translation of Languages in Artificial Intelligence](https://www.geeksforgeeks.org/artificial-intelligence/statistical-machine-translation-of-languages-in-artificial-intelligence/)

Previous: [10.3 Relationship Extraction](03-relationship-extraction.md) | [Chapter 10 home](README.md) | Next: [10.5 Machine Translation with Transformers](05-machine-translation-with-transformers.md)
