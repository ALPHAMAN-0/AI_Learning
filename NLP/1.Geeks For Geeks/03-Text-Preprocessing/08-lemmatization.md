# 3.8 Lemmatization

> **In one line:** **Lemmatization** turns a word into its dictionary form, the **lemma** ("running" to "run", "better" to "good"), using a vocabulary and the word's part of speech.

## Simple idea

Stemming (3.7) is a hedge trimmer. Lemmatization is a librarian who looks each word up in a dictionary: "went? That is the past tense of go." It is slower, but the answer is a real word.

## Key points

- The output is a real word, and irregular forms work: "went" to "go", "feet" to "foot", "better" to "good".
- It needs the **part of speech (POS)**. "meeting" as a noun stays "meeting". As a verb it becomes "meet".
- Three techniques (GfG):
  - **Rule-based**: strip endings such as "-ed" ("walked" to "walk"). Simple, but fails on irregular words.
  - **Dictionary-based**: look the word up in a lexicon such as **WordNet**. Handles exceptions.
  - **Machine-learning-based**: a trained model learns the forms ("happier" to "happy").
- NLTK: `WordNetLemmatizer().lemmatize(word, pos='n')`. The **default pos is `'n'` (noun)**. Others: `'v'` verb, `'a'` adjective, `'r'` adverb, `'s'` satellite adjective. Needs `wordnet` (and `omw-1.4`).
- It does not lowercase: "Running" stays "Running", so lowercase first.
- spaCy: `token.lemma_`. spaCy finds the POS by itself.

## The pos argument matters

```python
import nltk
nltk.download('wordnet'); nltk.download('omw-1.4')
from nltk.stem import WordNetLemmatizer

lem = WordNetLemmatizer()
print(lem.lemmatize("better"), lem.lemmatize("better", pos="a"))    # better good
print(lem.lemmatize("running"), lem.lemmatize("running", pos="v"))  # running run
print(lem.lemmatize("went", pos="v"), lem.lemmatize("feet"))        # go foot
print(lem.lemmatize("was"))   # wa  (read as a plural noun: the wrong POS gives nonsense)
```

## With tags from pos_tag (GfG's method)

```python
from nltk import pos_tag, word_tokenize   # also needs 'punkt_tab' and 'averaged_perceptron_tagger_eng'

def wordnet_pos(tag):                      # Penn tag (3.9) -> WordNet pos
    return {'J': 'a', 'V': 'v', 'N': 'n', 'R': 'r'}.get(tag[0], 'n')

sentence = "The children are running towards a better place."
tagged = pos_tag(word_tokenize(sentence))
print([lem.lemmatize(w, wordnet_pos(t)) for w, t in tagged])
# ['The', 'child', 'be', 'run', 'towards', 'a', 'good', 'place', '.']
```

GfG's code skips "are", "is" and "am" by hand. With the right tag that is not needed: "are" simply becomes "be".

## spaCy

```python
import spacy
nlp = spacy.load("en_core_web_sm")
print([t.lemma_ for t in nlp("The children are running towards a better place.")])
# ['the', 'child', 'be', 'run', 'towards', 'a', 'well', 'place', '.']
```

spaCy's rules give "well" for "better" here, while WordNet gives "good". Lemmatizers can disagree on irregular words.

## Stemming vs lemmatization

| | Stemming (3.7) | Lemmatization |
|---|---|---|
| Method | Cuts suffixes by rules | Dictionary lookup + POS |
| Output | May not be a word ("studi") | A real word ("study") |
| Context and POS | Ignored | Used |
| Speed | Fast | Slower |
| "studies" | studi (Porter) | study |
| "better" | better (Porter), bet (Lancaster) | good (`pos='a'`) |
| "went" | went | go (`pos='v'`) |
| "feet" | feet | foot |
| Use when | Speed matters: search, big data | Meaning matters: chatbots, QA, analysis |

## Remember for exams

- `WordNetLemmatizer` treats every word as a noun unless you pass `pos`: "running" stays "running", but `pos='v'` gives "run".
- Map Penn tags to WordNet: J to `a`, V to `v`, N to `n`, R to `r`.
- Lemmatization gives real words and handles irregular forms. It is slower than stemming.

---

Source: [Lemmatization with NLTK](https://www.geeksforgeeks.org/python/python-lemmatization-with-nltk/)

Previous: [3.7 Stemming](07-stemming.md) | [Chapter 3 home](README.md) | Next: [3.9 Part-of-Speech (POS) Tagging](09-pos-tagging.md)
