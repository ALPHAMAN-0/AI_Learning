# 3.9 Part-of-Speech (POS) Tagging

> **In one line:** **POS tagging** gives every word in a sentence a grammar label, such as noun, verb or adjective, based on the word and its context.

## Simple idea

At a party, every guest wears a badge with their role: host, cook, guest. The same person can wear a different badge at another party. "book" is a noun in "a good book" but a verb in "book a flight".

## Key points

- Input: tokens (3.4). Output: (word, tag) pairs. The list of labels is the **tagset**. Taggers learn from a tagged **corpus**.
- English taggers usually use the **Penn Treebank** tagset (about 36 word tags). spaCy also gives the simpler **Universal** tags (NOUN, VERB, ADJ...).
- Types (GfG): **rule-based** (hand rules: words ending in "-tion" or "-ment" are nouns), **transformation-based** (Brill: start with simple tags, then apply learned fixes such as "change NN to VB after TO") and **statistical** (probabilities from a tagged corpus: HMM, CRF). NLTK's `pos_tag` uses a trained averaged perceptron.
- Uses: lemmatization (3.8), parsing (3.10), NER (Chapter 10), search and translation. Challenges: ambiguous words, idioms, unknown words, new domains.

## Common Penn Treebank tags

| Tag | Meaning | Example |
|---|---|---|
| NN, NNS | noun, singular / plural | dog, dogs |
| NNP | proper noun | NLTK, London |
| VB, VBD, VBG | verb: base / past / -ing | run, ran, running |
| VBZ, VBP | present: 3rd person singular / other | runs, run |
| JJ, JJR, JJS | adjective / comparative / superlative | big, bigger, biggest |
| RB | adverb | quickly |
| PRP | personal pronoun | I, they |
| DT, IN, CC | determiner, preposition, conjunction | the, over, and |
| MD, TO, CD | modal, "to", number | can, to, 3 |

## NLTK pos_tag

```python
import nltk
nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger_eng')
from nltk import pos_tag, word_tokenize

print(pos_tag(word_tokenize("They refuse to permit us to obtain the refuse permit.")))
```

```text
[('They', 'PRP'), ('refuse', 'VBP'), ('to', 'TO'), ('permit', 'VB'), ('us', 'PRP'), ('to', 'TO'),
 ('obtain', 'VB'), ('the', 'DT'), ('refuse', 'NN'), ('permit', 'NN'), ('.', '.')]
```

Context decides: the first "refuse" and "permit" are verbs, the last two are nouns. Taggers still make mistakes: on GfG's fox sentence NLTK tags "brown" as NN, not JJ.

## Default tagging and backoff

```python
from nltk.corpus import treebank           # nltk.download('treebank')
from nltk.tag import DefaultTagger, UnigramTagger, BigramTagger

train, test = treebank.tagged_sents()[:3000], treebank.tagged_sents()[3000:]
t0 = DefaultTagger('NN')                    # every word -> NN
t1 = UnigramTagger(train, backoff=t0)       # each word's most common tag
t2 = BigramTagger(train, backoff=t1)        # also uses the previous tag
for t in (t0, t1, t2):
    print(round(t.accuracy(test), 3))       # 0.143, 0.874, 0.881
```

- **DefaultTagger** gives one tag to every word: poor alone, but a safety net at the end of the chain.
- **UnigramTagger** returns `None` for a word it never saw, and then **backs off** to the next tagger.
- A `BigramTagger` with no backoff scores only about 0.113 here, because most (previous tag, word) pairs are unseen.
- The Brown corpus (`brown.tagged_sents(categories='news')`, `nltk.download('brown')`) works the same way, with its own tagset (AT, NP...).

**Update:** `tagger.evaluate()` is deprecated in NLTK 3.10. Use `tagger.accuracy(gold)`.

## spaCy: pos_ vs tag_

```python
import spacy
nlp = spacy.load("en_core_web_sm")
for t in nlp("The quick brown fox jumps over the lazy dog."):
    print(t.text, t.pos_, t.tag_)
```

```text
The DET DT        quick ADJ JJ      brown ADJ JJ      fox NOUN NN      jumps VERB VBZ
over ADP IN       the DET DT        lazy ADJ JJ       dog NOUN NN      . PUNCT .
```

(The real output has one token per line. It is shown in two rows here to save space.)

`pos_` is the coarse Universal tag. `tag_` is the detailed Penn Treebank tag. `spacy.explain("VBZ")` returns "verb, 3rd person singular present".

## Remember for exams

- The same word can get different tags in different contexts: POS tagging needs context.
- Backoff chain: Bigram -> Unigram -> Default. Each tagger hands the words it cannot tag to the next one.
- spaCy `pos_` = Universal (NOUN), `tag_` = Penn Treebank (NN).

---

Source: [POS(Parts-Of-Speech) Tagging in NLP](https://www.geeksforgeeks.org/nlp/nlp-part-of-speech-default-tagging/)

Previous: [3.8 Lemmatization](08-lemmatization.md) | [Chapter 3 home](README.md) | Next: [3.10 Parsing](10-parsing.md)
