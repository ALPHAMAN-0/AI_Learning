# 4.4 N-Gram Language Models

> **In one line:** An **n-gram** is a run of n words in a row, and an **n-gram language model** predicts the next word from the previous n - 1 words.

## Simple idea

Your phone keyboard suggests "you" after you type "thank", because it has seen "thank you" many times. It looks only at the last word or two, not at the whole message. That is an n-gram model.

## Key points

- A **language model** gives a probability to a word sequence. Used in autocomplete, speech recognition, machine translation, spam detection and text generation.
- **Unigram** = 1 word, **bigram** = 2 words, **trigram** = 3 words. A sentence of N words has N - n + 1 n-grams.
- **Chain rule**: `P(w1 w2 ... wn) = P(w1) x P(w2 | w1) x P(w3 | w1 w2) x ...`
- **Markov assumption**: a word depends only on the last n - 1 words. For bigrams, `P(wi | w1 ... wi-1) ≈ P(wi | wi-1)`.
- **MLE** (count and divide): `P(w2 | w1) = count(w1 w2) / count(w1)`.
- Limits: no long-range context, needs a lot of data, memory grows with n, and unseen n-grams get probability 0.

## Worked example

Corpus, with `<s>` (start) and `</s>` (end) markers:

```text
<s> I like cats </s>      <s> I like dogs </s>      <s> you like cats </s>
```

```text
P(I | <s>)     = count(<s> I) / count(<s>)        = 2/3
P(like | I)    = count(I like) / count(I)         = 2/2 = 1
P(cats | like) = count(like cats) / count(like)   = 2/3
P(</s> | cats) = count(cats </s>) / count(cats)   = 2/2 = 1
P(<s> I like cats </s>) = 2/3 x 1 x 2/3 x 1 = 4/9 = 0.444
```

**Zero problem:** "I like you" never appeared, so `P(you | like) = 0/3 = 0`, and the whole sentence gets probability 0.

**Laplace (add-one) smoothing:** add 1 to every count.

```text
P(w2 | w1) = (count(w1 w2) + 1) / (count(w1) + V)
V = vocabulary size = 6 (I, you, like, cats, dogs, </s>)
P(you | like)  = (0 + 1) / (3 + 6) = 1/9 = 0.111   (was 0)
P(cats | like) = (2 + 1) / (3 + 6) = 3/9 = 0.333   (was 0.667)
```

Seen pairs give a little probability to unseen pairs.

**Perplexity:** `PP = P(sentence) ^ (-1/N)`, N = number of predicted words. For `<s> I like cats </s>`, 4 words are predicted (I, like, cats, `</s>`): (4/9)^(-1/4) = **1.22**. Lower is better (the model is less surprised). Perplexity is the exponential of the **cross-entropy**.

## Code: NLTK

```python
from collections import Counter, defaultdict
from nltk import bigrams, ngrams

print(list(bigrams("I like green tea".split())))
# [('I', 'like'), ('like', 'green'), ('green', 'tea')]
print(list(ngrams("I like green tea".split(), 3)))
# [('I', 'like', 'green'), ('like', 'green', 'tea')]

corpus = ["I like cats", "I like dogs", "you like cats"]
model = defaultdict(Counter)
for sent in corpus:
    for w1, w2 in bigrams(["<s>"] + sent.split() + ["</s>"]):
        model[w1][w2] += 1
print(model["like"]["cats"] / sum(model["like"].values()))  # 0.6666666666666666
print(model["like"].most_common(1))   # [('cats', 2)]: predicted next word
```

GfG builds the same thing with trigrams (`model[(w1, w2)][w3] += 1`) on the Reuters corpus (`nltk.download('reuters')`), and its model predicts "of" after "the stock".

**Update:** GfG also downloads `punkt`. NLTK 3.10 tokenizers only need `nltk.download('punkt_tab')`.

## Remember for exams

- Bigram MLE: divide by the count of the FIRST word: `count(w1 w2) / count(w1)`.
- One unseen n-gram makes the whole sentence probability 0. Laplace adds 1 to each count and V to the denominator.
- Perplexity: lower is better. A bigger n gives more context but sparser counts.

---

Source: [N-Gram Language Modelling with NLTK](https://www.geeksforgeeks.org/nlp/n-gram-language-modelling-with-nltk/)

Previous: [4.3 TF-IDF](03-tf-idf.md) | [Chapter 4 home](README.md) | Next: [4.5 Latent Semantic Analysis (LSA)](05-latent-semantic-analysis.md)
