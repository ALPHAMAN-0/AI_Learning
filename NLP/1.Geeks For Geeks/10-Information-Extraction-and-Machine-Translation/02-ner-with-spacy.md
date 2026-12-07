# 10.2 NER with spaCy

> **In one line:** **spaCy**'s ready-made English pipelines include an NER component, so `nlp(text).ents` gives you every entity and its label with no training.

## Simple idea

It is like a trained assistant who already knows thousands of names. You hand over a page, and it hands it back with the people, companies, places and amounts marked and labeled. For common entity types you do not need to teach it anything.

## Key points

- Install once: `pip install spacy`, then `python -m spacy download en_core_web_sm` (the small English pipeline).
- `en_core_web_sm` runs these components in order: tok2vec, tagger, parser, attribute_ruler, lemmatizer, **ner**.
- `doc.ents` holds the entities as **Span** objects with `ent.text`, `ent.label_`, `ent.start_char` and `ent.end_char`.
- Each token also has its BIO tag (10.1): `token.ent_iob_` ("B", "I" or "O") and `token.ent_type_`.
- `spacy.explain("GPE")` returns a plain-English meaning of a label.
- `en_core_web_sm` knows **18 labels**, including PERSON, ORG, GPE (countries, cities, states), LOC (other places: mountains, rivers), DATE, TIME, MONEY, PERCENT, PRODUCT, EVENT, LAW, NORP (nationalities, religious or political groups) and WORK_OF_ART.
- Why spaCy (GfG): fast, pre-trained models, easy API, a full pipeline, and you can add or train your own entities. Larger pipelines (`en_core_web_md`, `_lg`, `_trf`) are more accurate.

## Code: find entities

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("Why Apple is looking at buying U.K. startup for $1 billion ?")

for ent in doc.ents:
    print(ent.text, ent.start_char, ent.end_char, ent.label_, "-", spacy.explain(ent.label_))

print([(t.text, t.ent_iob_, t.ent_type_) for t in doc if t.ent_iob_ != "O"])
```

```text
Apple 4 9 ORG - Companies, agencies, institutions, etc.
U.K. 31 35 GPE - Countries, cities, states
$1 billion 48 58 MONEY - Monetary values, including unit
[('Apple', 'B', 'ORG'), ('U.K.', 'B', 'GPE'), ('$', 'B', 'MONEY'), ('1', 'I', 'MONEY'), ('billion', 'I', 'MONEY')]
```

`start_char` and `end_char` are character positions: "Apple" covers characters 4 to 8, and 9 is the first position after it. "$1 billion" is one MONEY entity of three tokens: B, I, I.

## Case matters, and adding your own entity

```python
doc = nlp("Why apple is now looking at buying U.K. startup for $1 billion ?")
print([(ent.text, ent.label_) for ent in doc.ents])  # [('U.K.', 'GPE'), ('$1 billion', 'MONEY')]

from spacy.tokens import Span
doc = nlp("Flipkart is planning to launch a new product.")
print(doc.ents)                                       # () : the small model misses it
doc.ents = (Span(doc, 0, 1, label="ORG"),)            # token 0 only (end 1 is excluded)
print([(ent.text, ent.label_) for ent in doc.ents])  # [('Flipkart', 'ORG')]
```

In lowercase, "apple" looks like the fruit, so it is no longer an ORG. A `Span` marks an entity by hand. To teach the model new names for good, you train it on labeled examples.

**Update:** GfG adds "Tesla" by hand, but the current `en_core_web_sm` (3.8) already finds Tesla as an ORG. "Flipkart" is used here because the small model really misses it.

## See and save the entities

- Show coloured highlights: `displacy.render(doc, style="ent")` in a Jupyter notebook (after `from spacy import displacy`). From a script, use `displacy.serve(doc, style="ent")` and open the local web page it starts.
- Make a table: `pd.DataFrame([(e.text, e.label_) for e in doc.ents], columns=["text", "type"])`.

## Remember for exams

- `doc.ents`, `ent.label_` and `spacy.explain()` are the three things to know. The model is downloaded separately from `pip install spacy`.
- GPE = countries, cities, states. LOC = other places (mountains, rivers). ORG = companies, agencies, institutions.
- NER models are case-sensitive and the small model misses some names: use a larger model or train your own.

---

Source: [Named Entity Recognition (NER) using spaCy](https://www.geeksforgeeks.org/python/python-named-entity-recognition-ner-using-spacy/), [Named Entity Recognition](https://www.geeksforgeeks.org/nlp/named-entity-recognition/)

Previous: [10.1 Named Entity Recognition (NER)](01-named-entity-recognition.md) | [Chapter 10 home](README.md) | Next: [10.3 Relationship Extraction](03-relationship-extraction.md)
