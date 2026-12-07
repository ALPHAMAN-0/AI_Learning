# 3.3 What Is Tokenization?

> **In one line:** **Tokenization** breaks text into small units called **tokens** (words, characters, subwords or sentences). It is the first step of almost every NLP pipeline.

## Simple idea

You learn a new language through letters, then syllables, then words and sentences (GfG's analogy). A model also needs text cut into pieces it can count and look up.

## Key points

- Tokens are the units a model sees. Each distinct token gets an ID in the model's **vocabulary**.
- It turns unstructured text into a structured list, ready for features (Chapter 4), classification, translation and search.
- The token type is a trade-off between **vocabulary size** and **sequence length**.
- Tools: NLTK and spaCy for words and sentences (3.4). **BPE**, **WordPiece** (BERT) and **SentencePiece** for subwords.

## Types

| Type | Example | Good for |
|---|---|---|
| **Word** | "Chatbots are helpful." -> `Chatbots`, `are`, `helpful`, `.` | Languages with spaces, like English |
| **Character** | "Chat" -> `C`, `h`, `a`, `t` | Spelling tasks, languages without spaces |
| **Subword** | "timetable" -> `time`, `table`; "gracefully" -> `grace`, `fully` | Rare and new words |
| **Sentence** | "AI is new. ML is fun." -> `AI is new.`, `ML is fun.` | Work on one sentence at a time |
| **N-gram** | bigrams of "Machine learning is powerful": (Machine, learning), (learning, is), (is, powerful) | Keeping nearby words together (4.4) |

## The OOV problem, and why subwords help

A word-level model knows only the words it saw in training. A new word (a name, a typo) is **out of vocabulary (OOV)**: it becomes an unknown token such as `[UNK]`, and its meaning is lost. Characters are never OOV, but sequences get very long.

**Subword tokenization** is the middle path: common words stay whole, rare words split into known pieces. The vocabulary stays small, yet any word can be built.

- **Byte-Pair Encoding (BPE)**: start from single characters and keep **merging the most frequent neighbouring pair** into a new symbol. GPT-2 uses a byte-level BPE.
- **WordPiece** (BERT): similar merging, but it picks the merge that helps the training data most. Inner pieces start with `##`: the library docs show "unaffable" -> `un`, `##aff`, `##able`.
- **SentencePiece** (T5): works on raw text and treats the space as a normal symbol (`▁`), so it needs no language-specific word splitting.

## A toy BPE (real output)

```python
import re
from collections import Counter

vocab = {"l o w": 5, "l o w e r": 2, "n e w e s t": 6, "w i d e s t": 3}  # word: count
for step in range(1, 5):
    pairs = Counter()
    for word, freq in vocab.items():
        s = word.split()
        for pair in zip(s, s[1:]):
            pairs[pair] += freq
    a, b = max(pairs, key=pairs.get)                  # most frequent pair
    pat = re.compile(r'(?<!\S)' + re.escape(a + ' ' + b) + r'(?!\S)')
    vocab = {pat.sub(a + b, w): f for w, f in vocab.items()}
    print(step, (a, b), list(vocab))
```

```text
1 ('e', 's') ['l o w', 'l o w e r', 'n e w es t', 'w i d es t']
2 ('es', 't') ['l o w', 'l o w e r', 'n e w est', 'w i d est']
3 ('l', 'o') ['lo w', 'lo w e r', 'n e w est', 'w i d est']
4 ('lo', 'w') ['low', 'low e r', 'n e w est', 'w i d est']
```

Step 1 picks `e s` (6 + 3 = 9 times). The unseen word "lowest" now splits into known pieces, `low` + `est`, so it is not OOV.

## Challenges (GfG)

Ambiguity ("I saw her duck"), languages without spaces (Chinese, Japanese), emails and URLs, OOV words, compound words, **multi-word expressions** ("New York") and domain terms.

## Remember for exams

- Word tokens: OOV problem. Character tokens: very long sequences. Subwords: a small vocabulary and few or no OOV words.
- BPE merges the most frequent pair, again and again. WordPiece (BERT) marks inner pieces with `##`.
- Tokenization only splits text. It does not understand meaning.

---

Source: [What is Tokenization?](https://www.geeksforgeeks.org/nlp/what-is-tokenization/)

Previous: [3.2 Text Normalization](02-text-normalization.md) | [Chapter 3 home](README.md) | Next: [3.4 Sentence and Word Tokenization in Practice](04-sentence-and-word-tokenization.md)
