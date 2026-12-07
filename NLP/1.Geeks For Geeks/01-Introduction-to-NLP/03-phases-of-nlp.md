# 1.3 Phases of NLP

> **In one line:** NLP reads language in **phases**: from words, to grammar, to meaning, to the links between sentences, and finally to the speaker's real intention.

## Simple idea

Reading a note from a friend, you see the words, check the grammar, get the meaning, link each sentence to the one before, and at last see what your friend wants from you. A computer goes through the same steps.

## Key points

- GfG lists five phases: **lexical and morphological analysis**, **syntactic analysis**, **semantic analysis**, **discourse integration** and **pragmatic analysis**.
- Each phase uses the result of the one before. The first phases look at **structure** (words and grammar), the later ones at **meaning** and **context**.

## One example through every phase

Our text: **"Riya left her phone at the bank. Can you bring it to her?"**

**1. Lexical and morphological analysis (words)**
- **Lexical analysis** splits the text into **tokens** and gives each a **part of speech (POS)**: Riya (proper noun), left (verb), her (pronoun), phone (noun), at (preposition), the (determiner), bank (noun).
- **Morphological analysis** looks inside words. **Morphemes** are the smallest units of meaning ("play" + "-ing"). A **stemmer** cuts endings by rules ("running" to "run") but leaves "left" as "left". A **lemmatizer** knows the dictionary form, so "left" becomes "leave" (GfG: "better" becomes "good").

**2. Syntactic analysis, or parsing (grammar)**
- Checks the word order against grammar rules and builds a **parse tree**.
- Subject = Riya, verb = left, object = phone, and "at the bank" tells where.
- "Phone her bank Riya the left at" has the same words but fails this phase (GfG: "John eats an apple." vs "Apple eats John an.").

**3. Semantic analysis (meaning)**
- **Named entity recognition (NER)**: Riya is a PERSON.
- **Word sense disambiguation (WSD)**: "left" means "forgot it there", not the direction. "bank" most likely means a money bank, not a river bank.
- A sentence can be grammatical but still make no sense: GfG's "Apple eats a John."

**4. Discourse integration (links between sentences)**
- **Anaphora resolution** links each pronoun to what it stands for: "it" = the phone, "her" = Riya.
- GfG: "Taylor went to the store. She bought groceries." Here "She" = Taylor.

**5. Pragmatic analysis (intention)**
- Finds the real purpose behind the words, using context and tone.
- "Can you bring it to her?" is a polite **request**, not a question about your ability.
- GfG: "Can you pass the salt?" is a request. "I'm falling for you." means love, not falling down.

## Code: the first three phases with spaCy

```python
import spacy   # setup: pip install spacy, then: python -m spacy download en_core_web_sm
nlp = spacy.load("en_core_web_sm")
doc = nlp("Riya left her phone at the bank.")
for t in doc:
    print(t.text, t.pos_, t.lemma_, t.dep_, t.head.text)
print([(e.text, e.label_) for e in doc.ents])
```

```text
Riya   PROPN  Riya   nsubj  left
left   VERB   leave  ROOT   left
her    PRON   her    poss   phone
phone  NOUN   phone  dobj   left
at     ADP    at     prep   left
the    DET    the    det    bank
bank   NOUN   bank   pobj   at
.      PUNCT  .      punct  left
[('Riya', 'PERSON')]
```

Columns (aligned here for reading): token, POS, lemma, grammar role, head word. "Riya" is the subject (`nsubj`) of "left", "phone" its object (`dobj`), and the lemma of "left" is "leave". spaCy is explained in 2.3.

## Remember for exams

- Order: **lexical and morphological, syntactic, semantic, discourse, pragmatic**.
- Syntax asks "is it grammatical?". Semantics asks "does it make sense?". Pragmatics asks "what does the speaker really want?".
- Linking pronouns across sentences (anaphora) is **discourse integration**.
- "Can you pass the salt?" is the classic **pragmatic** example.

---

Source: [Phases of Natural Language Processing (NLP)](https://www.geeksforgeeks.org/machine-learning/phases-of-natural-language-processing-nlp/)

Previous: [1.2 NLP vs NLU vs NLG](02-nlp-vs-nlu-vs-nlg.md) | [Chapter 1 home](README.md) | Next: [1.4 Why NLP Is Important](04-why-nlp-is-important.md)
