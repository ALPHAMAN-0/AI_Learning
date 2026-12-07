# 10.1 Named Entity Recognition (NER)

> **In one line:** **Named Entity Recognition (NER)** finds the names of real-world things in text, such as people, organizations, places and dates, and labels each one with its type.

## Simple idea

Imagine marking a newspaper with coloured pens: yellow for people, green for companies, blue for places. NER does this marking automatically. The result is a neat table of facts pulled out of free text.

## Key points

- Common entity types (GfG): **person** (Albert Einstein), **organization** (GeeksforGeeks), **location** (Paris), **date and time** (5th May 2025), **quantity and percentage** (50%, $100).
- Context decides the type. "**Amazon** is expanding rapidly" is an organization. "The **Amazon** is the largest rainforest" is a location.
- NER is a **sequence labeling** task: every token gets one tag.
- It turns unstructured text into structured data for knowledge graphs, question answering, summarization, search and relationship extraction (10.3).
- Steps (GfG): read the text -> find sentence boundaries -> tokenize and POS-tag (see 3.4, 3.9) -> detect and classify entities -> train and refine the model -> adapt to new kinds of text.

## BIO tagging (worked example)

An entity can be several tokens long, so each token gets a **BIO** tag:
- **B-type**: the **beginning** of an entity.
- **I-type**: **inside** an entity (it continues the one before).
- **O**: **outside** any entity.

```text
John    works  at  Google  in  New    York   .
B-PER   O      O   B-ORG   O   B-LOC  I-LOC  O
```

"New York" is one location of two tokens: B-LOC then I-LOC. The B tag also separates two entities of the same type that sit side by side.

## Approaches

| Approach | How it works | Good | Bad |
|---|---|---|---|
| **Lexicon** (dictionary) | Look up words in a list of known names | Very simple | The list needs constant updates, and misses new names |
| **Rule-based** | Patterns on word shape (capital letters, "Mr.", "Inc.") and context ("born in X") | No training data, easy to explain | Brittle, hard to scale |
| **Machine learning** | A classifier for each token, or a **CRF** (Conditional Random Field), which also looks at the neighbouring tags | Learns from labeled data | Needs labeled data and hand-made features |
| **Deep learning** | Word embeddings + BiLSTM, CNN or Transformers (like BERT, Chapter 8) learn the features themselves | Highest accuracy on large, varied data | Needs much data and compute |

## Code: NER with NLTK

```python
import nltk
from nltk import word_tokenize, pos_tag, ne_chunk
from nltk.chunk import tree2conlltags
for pkg in ["punkt_tab", "averaged_perceptron_tagger_eng", "maxent_ne_chunker_tab", "words"]:
    nltk.download(pkg)

tree = ne_chunk(pos_tag(word_tokenize("John works at Google in New York.")))
for chunk in tree.subtrees(filter=lambda t: t.label() != "S"):
    print(chunk.label(), " ".join(word for word, tag in chunk.leaves()))

print([(word, iob) for word, tag, iob in tree2conlltags(tree)])
```

```text
PERSON John
ORGANIZATION Google
GPE New York
[('John', 'B-PERSON'), ('works', 'O'), ('at', 'O'), ('Google', 'B-ORGANIZATION'), ('in', 'O'), ('New', 'B-GPE'), ('York', 'I-GPE'), ('.', 'O')]
```

`ne_chunk` needs POS tags as input. It returns a tree, and `tree2conlltags` turns the tree into BIO tags. **GPE** means a geo-political entity: a country, city or state. NLTK's chunker is an old statistical model, so it makes mistakes. On "Elon Musk founded SpaceX in California." it puts "Elon" and "Musk" in two separate PERSON chunks. spaCy's small model (10.2) keeps "Elon Musk" together as one PERSON, but it misses SpaceX: every model has gaps.

**Update:** NLTK 3.10 needs `maxent_ne_chunker_tab` (not the old `maxent_ne_chunker`), plus `punkt_tab` and `averaged_perceptron_tagger_eng`.

## Remember for exams

- NER = find entity spans and classify them. It is a sequence labeling task.
- BIO: B starts an entity, I continues it, O is outside. "New York" = B-LOC I-LOC.
- Methods in order of history: lexicon -> rules -> machine learning (CRF) -> deep learning (BiLSTM, BERT).

---

Source: [Named Entity Recognition](https://www.geeksforgeeks.org/nlp/named-entity-recognition/)

[Chapter 10 home](README.md) | Next: [10.2 NER with spaCy](02-ner-with-spacy.md)
