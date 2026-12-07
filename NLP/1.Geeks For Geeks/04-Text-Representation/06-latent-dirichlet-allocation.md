# 4.6 Latent Dirichlet Allocation (LDA) and Topic Modelling

> **In one line:** **Topic modelling** finds hidden themes in many documents without labels, and **Latent Dirichlet Allocation (LDA)** does it with probabilities: each document is a mixture of topics, and each topic is a mixture of words.

## Simple idea

A news story about a football club's new stadium might be 70% "sport" and 30% "money". The sport topic likes words such as team, goal and match. The money topic likes cost, bank and price. LDA sees only the words and works backwards to guess each story's topic mix and each topic's word list.

## Key points

- **Unsupervised** and **probabilistic**: no labels. You choose the number of topics k before training.
- Input is bag of words (4.2), so word order is ignored.
- Each **document** is a probability distribution over topics. Each **topic** is a probability distribution over words.
- **Bayesian inference** (Gibbs sampling or variational Bayes) recovers the hidden mixes from the observed words.
- Check quality with **perplexity** (lower is better) and **topic coherence** (higher is better: do a topic's top words belong together?).
- Uses: grouping news and reviews by topic, recommendations, topic-based search.

## The generative story

LDA pretends every document was written like this:

1. Draw the document's topic mix from a Dirichlet distribution, for example 70% sport, 30% money.
2. For each word slot, draw a topic from that mix (say sport), then draw a word from that topic's word list (say "goal").

Training runs the story backwards: from the words alone, it finds the topic mixes and word lists that explain them best.

**Dirichlet priors in plain words.** A Dirichlet distribution produces lists of probabilities that add up to 1, which is exactly what a "mixture" is.

- **alpha** (document-topic prior): small alpha means each document uses few topics. Large alpha means documents mix many topics.
- **beta** (topic-word prior, called `eta` in gensim): small beta means each topic uses a few specific words. Large beta means topics spread over many words.

## Example: gensim LdaModel

```python
from gensim import corpora
from gensim.models import LdaModel

texts = [["football", "team", "goal", "match"], ["team", "won", "match", "goal"],
         ["pizza", "cheese", "food", "tasty"], ["food", "restaurant", "pizza", "menu"],
         ["team", "ate", "pizza", "after", "match"]]
dictionary = corpora.Dictionary(texts)            # word <-> id
corpus = [dictionary.doc2bow(t) for t in texts]   # [(id, count), ...]
lda = LdaModel(corpus=corpus, id2word=dictionary, num_topics=2,
               random_state=100, passes=50)
for topic in lda.print_topics(num_words=4):
    print(topic)
print(lda.get_document_topics(corpus[0]))
```

```text
(0, '0.178*"team" + 0.178*"match" + 0.127*"goal" + 0.076*"won"')
(1, '0.175*"pizza" + 0.171*"food" + 0.104*"restaurant" + 0.104*"menu"')
document 0: topic 0 = 0.90, topic 1 = 0.10   (printed as np.float32 values)
```

**Results vary with `random_state`.** With `random_state=1` the same two topics came out with their numbers swapped. On real data, a different seed can give different topics.

GfG's pipeline on Yelp-style reviews: clean, remove stop words, keep noun and adjective lemmas (spaCy), `Dictionary` + `doc2bow`, `LdaModel(num_topics=10, passes=50, iterations=100)`, then `log_perplexity`, `CoherenceModel(coherence='c_v')` and a pyLDAvis chart. scikit-learn has the same model: `LatentDirichletAllocation(n_components=k)`.

**Update:** GfG prints `lda_model.log_perplexity(...)` as "Perplexity: -5.05". In gensim this is the per-word likelihood bound, not the perplexity. The perplexity is 2^(-bound) = 2^5.05, about 33.

## LSA vs LDA

| | LSA (4.5) | LDA |
|---|---|---|
| Method | Linear algebra (SVD) | Probability (Bayesian generative model) |
| Input | Counts or TF-IDF | Word counts (BoW) |
| Topic values | Any real number, even negative | Probabilities that add up to 1 |
| Easy to read? | Harder | Yes: "90% sport, 10% food" |
| Speed | One SVD, fast | Many passes, slower |

Both use bag of words, and both need k chosen in advance.

## Remember for exams

- LDA: a document is a mixture of topics, and a topic is a mixture of words. It is unsupervised, and you choose k.
- alpha controls topics per document. beta (eta) controls words per topic.
- Here LDA means Latent Dirichlet Allocation, not Linear Discriminant Analysis (a supervised classifier with the same short name).

---

Source: [Latent Dirichlet Allocation and Topic Modelling](https://www.geeksforgeeks.org/machine-learning/latent-dirichlet-allocation-and-topic-modelling/)

Previous: [4.5 Latent Semantic Analysis (LSA)](05-latent-semantic-analysis.md) | [Chapter 4 home](README.md) | Next: [4.7 Summary and Practice](07-summary-and-practice.md)
