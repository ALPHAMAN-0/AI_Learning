# 4.3 TF-IDF

> **In one line:** **TF-IDF** (Term Frequency x Inverse Document Frequency) gives a word a high score when it is frequent in one document but rare in the other documents.

## Simple idea

In a pile of recipes, "salt" is in every recipe, so it tells you nothing about any one of them. "Saffron" is in only one recipe, so it says a lot about that one. TF-IDF rewards words like "saffron" and pushes down words like "salt".

## Key points

- **TF** (term frequency): how often the word appears in this document. More often means more important here.
- **IDF** (inverse document frequency): how rare the word is across all documents. Rarer means more informative.
- It improves BoW counts (4.2): common words like "the" are pushed down.
- Uses: search ranking, document similarity and clustering, text classification, keyword extraction, recommendations.

## Formula (textbook)

```text
TF(t, d)     = count of t in d / total words in d
IDF(t)       = log(N / df(t))
TF-IDF(t, d) = TF(t, d) x IDF(t)
```

t = a term (word), d = a document, N = number of documents, df(t) = number of documents that contain t. GfG uses log base 10.

## Worked example (by hand)

GfG's corpus, N = 3: d1 "The cat sat on the mat.", d2 "The dog played in the park.", d3 "Cats and dogs are great pets."

| Word in d1 | count | TF = count / 6 | df | IDF = log10(3 / df) | TF-IDF |
|---|---|---|---|---|---|
| cat | 1 | 0.1667 | 1 | 0.4771 | **0.0795** |
| the | 2 | 0.3333 | 2 | 0.1761 | **0.0587** |

"cats" in d3 is a different token, so df(cat) = 1, and "cat" scores 0 in d2 and d3. "the" appears twice in d1 but scores lower than "cat", because d2 also has it.

## Code: TfidfVectorizer (real output)

```python
from sklearn.feature_extraction.text import TfidfVectorizer

docs = ["The cat sat on the mat.", "The dog played in the park.",
        "Cats and dogs are great pets."]
tfidf = TfidfVectorizer()
X = tfidf.fit_transform(docs)
words = tfidf.get_feature_names_out()
idf = dict(zip(words, tfidf.idf_))
print(round(idf["cat"], 4), round(idf["the"], 4))   # 1.6931 1.2877
row = dict(zip(words, X.toarray()[0]))               # d1
print({w: round(float(v), 3) for w, v in row.items() if v > 0})
# {'cat': 0.398, 'mat': 0.398, 'on': 0.398, 'sat': 0.398, 'the': 0.605}
```

sklearn gives cat = **0.398** and the = **0.605**, not 0.0795 and 0.0587. Even the order flips.

## Why sklearn's numbers differ

The defaults `smooth_idf=True` and `norm="l2"` change four things:

1. **Natural log** (ln), not log10.
2. **Smoothing**: `idf = ln((1 + N) / (1 + df)) + 1`. The two 1s act as if one extra document held every word, so df is never 0.
3. **The final +1**: a word in every document gets idf = 1, not 0. Common words are weakened, not removed.
4. **TF is the raw count** (2 for "the", not 2/6). Then each row is **L2-normalized**: divided by its length, so the vector has length 1.

Redo d1 the sklearn way:

```text
idf(cat) = ln(4/2) + 1 = 1.6931        idf(the) = ln(4/3) + 1 = 1.2877
raw: cat = sat = on = mat = 1 x 1.6931    the = 2 x 1.2877 = 2.5754
length = sqrt(4 x 1.6931^2 + 2.5754^2) = sqrt(18.099) = 4.2543
cat = 1.6931 / 4.2543 = 0.398           the = 2.5754 / 4.2543 = 0.605
```

This matches sklearn. "the" wins because its count is 2 and its idf is not much smaller than cat's. In practice, add `stop_words="english"`, or `sublinear_tf=True` (uses 1 + ln(count)).

## Remember for exams

- High TF-IDF = frequent in this document AND rare in the corpus. A word in every document gets textbook IDF = log(1) = 0.
- sklearn: `idf = ln((1 + N) / (1 + df)) + 1`, raw counts, then L2 row normalization. Even with `smooth_idf=False, norm=None` it keeps the +1 and raw counts, so it never matches the textbook formula exactly.
- After L2 normalization, the squared values of a row add up to 1.

---

Source: [Understanding TF-IDF (Term Frequency-Inverse Document Frequency)](https://www.geeksforgeeks.org/machine-learning/understanding-tf-idf-term-frequency-inverse-document-frequency/)

Previous: [4.2 Bag of Words (BoW)](02-bag-of-words.md) | [Chapter 4 home](README.md) | Next: [4.4 N-Gram Language Models](04-n-gram-language-models.md)
