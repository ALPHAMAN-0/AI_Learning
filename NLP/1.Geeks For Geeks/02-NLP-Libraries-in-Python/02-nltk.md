# 2.2 NLTK

> **In one line:** **NLTK (Natural Language Toolkit)** is a classic Python library with tools and datasets for tokenization, stemming, lemmatization, POS tagging, NER and more.

## Simple idea

NLTK is like a school science lab. It has every basic instrument and plenty of sample material, so you can try each step of NLP by hand, one at a time.

## Key points

- Install with `pip install nltk`. Models and word lists are separate downloads: `nltk.download(...)`, once per machine.
- It ships **corpora** (text collections) and **lexical resources** such as WordNet and stop word lists.
- **Canonicalization** maps "play", "plays", "played", "playing" to one base form, "play". There are two ways:
- **Stemming** cuts affixes by fixed rules. It is fast, but the result may not be a real word ("communication" to "commun").
- **Lemmatization** finds the dictionary form, the **lemma**. It is slower, always gives a real word, and needs the part of speech: `pos="v"` for verbs, noun by default.

## Key functions

| Task | Function | Download once |
|---|---|---|
| Word and sentence tokens | `word_tokenize`, `sent_tokenize` | `punkt_tab` |
| Stemming | `PorterStemmer().stem(word)` | nothing |
| Lemmatization | `WordNetLemmatizer().lemmatize(word, pos)` | `wordnet`, `omw-1.4` |
| POS tagging | `pos_tag(tokens)` | `averaged_perceptron_tagger_eng` |
| Named entities | `ne_chunk(tagged_tokens)` | `maxent_ne_chunker_tab`, `words` |
| Stop words | `stopwords.words("english")` | `stopwords` |

**Update:** Current NLTK needs the resource names above. Old tutorials download `punkt` or `averaged_perceptron_tagger` and then hit a `LookupError`. GfG's `nltk.download('all')` works but fetches far more than you need.

## Code: tokens, stems and lemmas

```python
import nltk
for pkg in ["punkt_tab", "wordnet", "averaged_perceptron_tagger_eng", "maxent_ne_chunker_tab", "words"]:
    nltk.download(pkg)                      # one time only
from nltk import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

text = "GeeksforGeeks is a great learning platform. It is one of the best for CS students."
print(sent_tokenize(text))
# ['GeeksforGeeks is a great learning platform.', 'It is one of the best for CS students.']
print(word_tokenize("I study Machine Learning on GeeksforGeeks."))
# ['I', 'study', 'Machine', 'Learning', 'on', 'GeeksforGeeks', '.']
print([PorterStemmer().stem(w) for w in ["plays", "played", "playing", "Communication"]])
# ['play', 'play', 'play', 'commun']
print([WordNetLemmatizer().lemmatize(w, pos="v") for w in ["plays", "played", "playing"]])
# ['play', 'play', 'play']
```

**Update:** The Porter stemmer lowercases by default, so you get "commun", not GfG's "Commun". The lemmatizer is case-sensitive: `lemmatize("Communication", "v")` returns the word unchanged. GfG's tokenizing example joins two lines with a backslash and no space ("platform.It"), so `sent_tokenize` finds only one sentence.

## Code: POS tags and named entities

```python
from nltk import word_tokenize, pos_tag, ne_chunk
print(pos_tag(word_tokenize("GeeksforGeeks is a Computer Science platform.")))
# [('GeeksforGeeks', 'NNP'), ('is', 'VBZ'), ('a', 'DT'), ('Computer', 'NNP'),
#  ('Science', 'NNP'), ('platform', 'NN'), ('.', '.')]
print(ne_chunk(pos_tag(word_tokenize("Barack Obama was born in Hawaii in 1961."))))
```

```text
(S
  (PERSON Barack/NNP)
  (PERSON Obama/NNP)
  was/VBD
  born/VBN
  in/IN
  (GPE Hawaii/NNP)
  in/IN
  1961/CD
  ./.)
```

`ne_chunk` returns a tree. It splits "Barack Obama" into two PERSON chunks and misses the date 1961. spaCy (2.3) finds "Barack Obama" as one PERSON and 1961 as a DATE.

## Good for, not good for

- **Good for:** learning each NLP step, research, classic preprocessing, text classification and chatbots, many corpora and word lists.
- **Not good for:** fast production pipelines or deep learning. Its tagger and NER are older and less accurate than spaCy or transformer models.

**Used later in:** [Chapter 3](../03-Text-Preprocessing/README.md) (3.2 to 3.9), Bag of Words (4.2), n-gram models (4.4), NER (10.1) and the rule-based chatbot (11.8).

## Remember for exams

- Stemming = rules, fast, may give non-words. Lemmatization = dictionary, slower, real words, needs the POS.
- `word_tokenize` keeps punctuation as tokens. Tokenizers need `punkt_tab`.
- Pipeline for NER in NLTK: `word_tokenize`, then `pos_tag`, then `ne_chunk`.

---

Source: [NLTK - NLP](https://www.geeksforgeeks.org/python/nltk-nlp/)

Previous: [2.1 NLP Libraries: An Overview](01-nlp-libraries-overview.md) | [Chapter 2 home](README.md) | Next: [2.3 spaCy](03-spacy.md)
