# 10.3 Relationship Extraction

> **In one line:** **Relationship extraction (RE)** finds how the entities in a text are connected, and stores each link as a **(subject, relation, object)** triple.

## Simple idea

NER (10.1) circles the names on a page. Relationship extraction draws the arrows between them: "Steve Jobs -> born in -> San Francisco". With enough arrows, a pile of sentences becomes a map of facts (a **knowledge graph**) that a program can search.

## Key points

- RE runs **after NER**: first find the entities, then decide how each pair is related.
- Example (GfG): "Steve Jobs was born in San Francisco on 24 Feb 1955." gives (Steve Jobs, born in, San Francisco) and (Steve Jobs, born on, 24 Feb 1955).
- Parts: the **entity pair**, the **relation** and its **type**, and the **context** (the words around them).
- Uses: knowledge graphs, question answering, search, medicine (drug treats disease) and finance.
- Hard cases: NER mistakes flow into RE, complex sentences, implicit relations, and relations spread over several sentences.

## Types of RE (from GfG)

- **Binary**: one relation between two entities. "Steve Jobs founded Apple." gives (Steve Jobs, founded, Apple).
- **Multi-class**: pick the relation from a fixed list (Founded, Works For, Located In, Born In, CEO Of). "Satya Nadella is the CEO of Microsoft." gives CEO Of.
- **Open RE**: take the relation words straight from the text, with no fixed list. (Eiffel Tower, is located in, Paris).
- **Cross-sentence**: "Marie Curie was a renowned scientist. She won two Nobel Prizes." The system must know that "She" is Marie Curie.

## Approaches

| Approach | Idea | Needs |
|---|---|---|
| **Rule / pattern-based** | Hand-written patterns over words or the dependency tree, e.g. subject -> verb -> object | No training data. Precise, but misses unusual wording |
| **Supervised** | A classifier (from features, or a model like BERT) labels each entity pair with a relation type | Many sentences labeled by hand |
| **Distant supervision** | Labels made automatically: if a knowledge base says (Steve Jobs, founder of, Apple), every sentence with both names becomes a training example | A knowledge base + raw text. The labels are noisy |
| **Joint models** | One neural model finds the entities and the relations together, so NER errors do not pile up | Labeled data and more compute |

## Code: a dependency pattern with spaCy

The dependency parser (see 3.10) marks the subject (`nsubj`) and object (`dobj`) of each verb. A preposition (`prep`) has its own object (`pobj`).

```python
import spacy
nlp = spacy.load("en_core_web_sm")

def phrase(tok):                       # the word plus its modifiers: "Elon Musk"
    return " ".join(t.text for t in tok.subtree)

def triples(text):
    for verb in nlp(text):
        subj = [c for c in verb.children if c.dep_ in ("nsubj", "nsubjpass")]
        if verb.pos_ != "VERB" or not subj:
            continue
        for c in verb.children:
            if c.dep_ == "dobj":                          # founded -> SpaceX
                yield (phrase(subj[0]), verb.text, phrase(c))
            for p in (c.children if c.dep_ == "prep" else []):
                if p.dep_ == "pobj":                      # born -> in -> San Francisco
                    yield (phrase(subj[0]), verb.text + " " + c.text, phrase(p))

print(list(triples("Elon Musk founded SpaceX in 2002.")))
print(list(triples("Steve Jobs was born in San Francisco.")))
```

```text
[('Elon Musk', 'founded', 'SpaceX'), ('Elon Musk', 'founded in', '2002')]
[('Steve Jobs', 'born in', 'San Francisco')]
```

GfG's version keeps only the single subject word ("Musk"). Using `subtree` returns the whole name, "Elon Musk". A real system would also check the entity types from NER. GfG does this step with a BERT model, `pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english", aggregation_strategy="simple")`, and its run finds Elon Musk (PER) and SpaceX (ORG). The `ner` pipeline still works in transformers 5.

## Remember for exams

- The output of RE is a set of **(subject, relation, object)** triples, and RE needs NER first.
- Closed (multi-class) RE picks from a fixed list of relations. Open RE takes the relation words from the text.
- Distant supervision = training labels taken from a knowledge base. Cheap, but noisy.

---

Source: [Relationship Extraction in NLP](https://www.geeksforgeeks.org/nlp/relationship-extraction-in-nlp/)

Previous: [10.2 NER with spaCy](02-ner-with-spacy.md) | [Chapter 10 home](README.md) | Next: [10.4 Statistical Machine Translation](04-statistical-machine-translation.md)
