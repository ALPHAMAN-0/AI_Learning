# 2.3 spaCy

> **In one line:** **spaCy** is a fast, production-ready Python library that runs text through a **pipeline**: a tokenizer first, then trained parts that add POS tags, grammar links, lemmas and named entities.

## Simple idea

spaCy is like a factory line. The text is first cut into pieces (tokens). Each station then adds a label: part of speech, grammar role, base form, entity type. At the end you get a finished `Doc` with every label attached.

## Key points

- Install: `pip install spacy`, then a trained model once: `python -m spacy download en_core_web_sm` (small English model).
- `nlp = spacy.load("en_core_web_sm")` gives a pipeline. `doc = nlp(text)` runs it. A `Doc` is a sequence of `Token` objects.
- `spacy.blank("en")` gives a **tokenizer only**, with no trained parts. It is the fastest way to just split text.
- The tokenizer puts **punctuation** in its own tokens and follows English rules: "Let's" becomes "Let" + "'s", but "U.K." stays one token. **Emails and URLs** stay whole, and "#NLP" becomes "#" + "NLP".
- Nothing is thrown away: `doc.text` gives the input back exactly.

## Step 1: tokenization (what GfG covers)

The tokenizer splits on spaces, then checks each piece. Special cases ("Let's", "U.K.") follow exception rules. Otherwise it cuts off **prefixes** (like `#`, `(`) and **suffixes** (like `!`, `.`, `)`) until nothing is left to cut.

```python
import spacy
nlp = spacy.blank("en")                     # tokenizer only, no trained parts
doc = nlp("Let's visit the U.K.! Mail help@gfg.org or see https://gfg.org #NLP")
print([token.text for token in doc])
# ['Let', "'s", 'visit', 'the', 'U.K.', '!', 'Mail', 'help@gfg.org', 'or', 'see',
#  'https://gfg.org', '#', 'NLP']
```

**Note:** GfG's blank-model example breaks its string with a backslash at the line end, so Python glues "stop" and "learning" into one token, "stoplearning".

## Step 2: the processing pipeline

```python
nlp = spacy.load("en_core_web_sm")
print(nlp.pipe_names)   # ['tok2vec', 'tagger', 'parser', 'attribute_ruler', 'lemmatizer', 'ner']
doc = nlp("Apple opened a new office in California.")
for t in doc:
    print(t.text, t.pos_, t.tag_, t.dep_, t.lemma_)
print([(ent.text, ent.label_) for ent in doc.ents], spacy.explain("GPE"))
```

```text
Apple PROPN NNP nsubj Apple
opened VERB VBD ROOT open
a DET DT det a
new ADJ JJ amod new
office NOUN NN dobj office
in ADP IN prep in
California PROPN NNP pobj California
. PUNCT . punct .
[('Apple', 'ORG'), ('California', 'GPE')] Countries, cities, states
```

| Component | What it adds | Read it with |
|---|---|---|
| tokenizer (runs first, not in `pipe_names`) | the tokens | `token.text` |
| `tok2vec` | context vectors that the later parts share | used inside |
| `tagger` | detailed POS tags (3.9) | `token.tag_` |
| `parser` | grammar links (3.10) and sentence boundaries | `token.dep_`, `token.head`, `doc.sents` |
| `attribute_ruler` | rule fixes, and maps tags to simple POS | `token.pos_` |
| `lemmatizer` | the base form | `token.lemma_` |
| `ner` | named entities (10.2) | `doc.ents`, `ent.label_` |

`spacy.explain()` turns any label into plain words. For many texts, use `nlp.pipe(texts)`: it is much faster than a loop.

## Good for, not good for

- **Good for:** fast, accurate tokens, POS, parsing and NER in real apps, large text sets, custom rules and pipelines.
- **Not good for:** learning each algorithm by hand (NLTK is clearer) or text generation. Large models use a lot of memory, special domains may need extra training, and quality is lower for languages with few resources.

**Used later in:** POS tagging (3.9), parsing (3.10), topic modelling (4.6), NER (10.1, 10.2) and relation extraction (10.3).

## Remember for exams

- `spacy.blank("en")` = tokenizer only. `spacy.load("en_core_web_sm")` = full trained pipeline.
- The tokenizer is not listed in `nlp.pipe_names`. The trained parts are tok2vec, tagger, parser, attribute_ruler, lemmatizer, ner.
- `pos_` is the simple POS (VERB), `tag_` the detailed one (VBD). Entities are in `doc.ents`.

---

Source: [Tokenization Using Spacy](https://www.geeksforgeeks.org/nlp/tokenization-using-spacy-library/)

Previous: [2.2 NLTK](02-nltk.md) | [Chapter 2 home](README.md) | Next: [2.4 TextBlob](04-textblob.md)
