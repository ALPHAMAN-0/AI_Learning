# 12.9 Solved Problems

Seventeen exam-style problems with full working. Try each one on paper first. Formulas: [12.3](03-formula-sheet.md).
Every number below was checked by running it (NumPy, scikit-learn, NLTK 3.10, spaCy 3.8). Answers are rounded to 3 or 4 decimal places.

## Text Representation Problems

The first three problems use the same three documents:

```text
D1: "the cat sat on the mat"
D2: "the dog sat on the log"
D3: "the cat chased the dog"
```

**Problem 1 (Bag of Words).** Build the vocabulary (sorted alphabetically) and the BoW count vector of each document.

- Distinct words, sorted: cat, chased, dog, log, mat, on, sat, the. So V = 8 and each vector has 8 entries.
- Count each word in each document. "the" appears twice in every document.

| Document | cat | chased | dog | log | mat | on | sat | the |
|---|---|---|---|---|---|---|---|---|
| D1 | 1 | 0 | 0 | 0 | 1 | 1 | 1 | 2 |
| D2 | 0 | 0 | 1 | 1 | 0 | 1 | 1 | 2 |
| D3 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 2 |

- **Answer:** D1 = **[1, 0, 0, 0, 1, 1, 1, 2]**, D2 = **[0, 0, 1, 1, 0, 1, 1, 2]**, D3 = **[1, 1, 1, 0, 0, 0, 0, 2]**. This is exactly what `CountVectorizer().fit_transform(docs).toarray()` prints. Word order is lost: "mat the on sat cat the" would get the same vector as D1.

**Problem 2 (TF-IDF by hand).** (a) Using TF = count / document length and IDF = log10(N / df), find the TF-IDF of every word of D1. Which word is most typical of D1? (b) What does scikit-learn's `TfidfVectorizer` give for D1?

- N = 3. Document frequencies: the = 3; cat, dog, on, sat = 2; chased, log, mat = 1. D1 has 6 words.
- IDF: the = log10(3/3) = 0; cat, on, sat = log10(3/2) = 0.1761; mat = log10(3/1) = 0.4771.

| Word in D1 | TF | IDF (log10) | TF-IDF | scikit-learn IDF | raw x IDF | after L2 |
|---|---|---|---|---|---|---|
| the | 2/6 | 0 | 0 | ln(4/4) + 1 = 1.0000 | 2.0000 | 0.5812 |
| cat | 1/6 | 0.1761 | 0.0293 | ln(4/3) + 1 = 1.2877 | 1.2877 | 0.3742 |
| sat | 1/6 | 0.1761 | 0.0293 | 1.2877 | 1.2877 | 0.3742 |
| on | 1/6 | 0.1761 | 0.0293 | 1.2877 | 1.2877 | 0.3742 |
| mat | 1/6 | 0.4771 | 0.0795 | ln(4/2) + 1 = 1.6931 | 1.6931 | 0.4920 |

- (b) scikit-learn uses IDF = ln((1 + n) / (1 + df)) + 1 and the raw count as TF. The row length is sqrt(2^2 + 3 x 1.2877^2 + 1.6931^2) = sqrt(11.841) = 3.4411; divide each raw value by it.
- **Answer:** (a) **mat = 0.0795** is the highest, so "mat" is most typical of D1; "the" scores 0. (b) the 0.5812, cat/sat/on 0.3742, mat 0.4920. In scikit-learn "the" is not 0 (the "+ 1" keeps its IDF at 1) and even ranks first because it appears twice. That is why `stop_words='english'` is often added.

**Problem 3 (cosine and Jaccard similarity).** Using the BoW vectors of Problem 1, is D1 more similar to D2 or to D3? Check with Jaccard similarity on the word sets.

- cos(D1, D2): dot product = on 1x1 + sat 1x1 + the 2x2 = 6. ||D1|| = sqrt(1 + 1 + 1 + 1 + 4) = sqrt(8) = 2.8284, ||D2|| = sqrt(8). cos = 6 / 8 = 0.75.
- cos(D1, D3): dot product = cat 1x1 + the 2x2 = 5. ||D3|| = sqrt(1 + 1 + 1 + 4) = sqrt(7) = 2.6458. cos = 5 / (2.8284 x 2.6458) = 5 / 7.4833 = 0.6682.
- Jaccard: D1 = {the, cat, sat, on, mat}, D2 = {the, dog, sat, on, log}: shared {the, sat, on} = 3, union = 7, so 3/7 = 0.4286. D1 and D3 = {the, cat, chased, dog}: shared {the, cat} = 2, union = 7, so 2/7 = 0.2857.
- **Answer:** D1 is closer to **D2** (cosine **0.75** vs **0.668**; Jaccard **0.429** vs **0.286**). With scikit-learn TF-IDF vectors the scores are 0.618 and 0.515: same order.

**Problem 4 (word analogy with embeddings).** Toy 3-dimensional vectors (person, royal, female): king = [0.8, 0.9, 0.1], man = [0.7, 0.1, 0.1], woman = [0.7, 0.1, 0.9], queen = [0.8, 0.9, 0.8], prince = [0.6, 0.7, 0.1]. Solve "man is to king as woman is to ?".

- Result vector r = king - man + woman = [0.8 - 0.7 + 0.7, 0.9 - 0.1 + 0.1, 0.1 - 0.1 + 0.9] = [0.8, 0.9, 0.9]. ||r|| = sqrt(2.26) = 1.5033.
- cos(r, queen) = (0.64 + 0.81 + 0.72) / (1.5033 x 1.4457) = 2.17 / 2.1733 = 0.9985.
- cos(r, prince) = (0.48 + 0.63 + 0.09) / (1.5033 x 0.9274) = 1.20 / 1.3942 = 0.8608.
- The input words (king, man, woman) are skipped, as gensim's `most_similar(positive=['king', 'woman'], negative=['man'])` does.
- **Answer:** **queen** (cosine 0.9985).

## Language Model Problems

Problems 5 to 7 use this corpus, with start `<s>` and end `</s>` markers:

```text
<s> I like NLP </s>
<s> I like deep learning </s>
<s> you like NLP </s>
<s> I study NLP </s>
```

**Problem 5 (bigram probabilities).** (a) Find P(I | `<s>`), P(like | I), P(NLP | like), P(`</s>` | NLP). (b) Find P(`<s>` I like NLP `</s>`). (c) Find P(`<s>` you study NLP `</s>`). (d) How many bigrams does a 7-token sentence have?

- Unigram counts: `<s>` 4, I 3, like 3, NLP 3, you 1, study 1, deep 1, learning 1, `</s>` 4.
- Bigram counts: (`<s>` I) 3, (`<s>` you) 1, (I like) 2, (I study) 1, (like NLP) 2, (like deep) 1, (NLP `</s>`) 3, (you like) 1, (study NLP) 1, (deep learning) 1, (learning `</s>`) 1.
- (a) P(I | `<s>`) = 3/4. P(like | I) = 2/3. P(NLP | like) = 2/3. P(`</s>` | NLP) = 3/3 = 1.
- (b) 3/4 x 2/3 x 2/3 x 1 = 12/36 = 1/3.
- (c) P(you | `<s>`) = 1/4, but C(you study) = 0, so P(study | you) = 0 and the whole product is 0.
- (d) T - n + 1 = 7 - 2 + 1 = 6.
- **Answer:** (a) **0.75, 0.667, 0.667, 1**; (b) **1/3 = 0.333**; (c) **0** (a sensible sentence gets zero: the sparsity problem); (d) **6**.

**Problem 6 (Laplace smoothing).** Redo Problem 5 (c) with add-one smoothing. What happens to P(like | I)?

- V = the words that can follow something = I, like, NLP, deep, learning, you, study, `</s>` = 8 (`<s>` is never predicted).
- Rule: P(w | prev) = (C(prev w) + 1) / (C(prev) + V).
- P(you | `<s>`) = (1 + 1) / (4 + 8) = 2/12 = 1/6. P(study | you) = (0 + 1) / (1 + 8) = 1/9. P(NLP | study) = (1 + 1) / (1 + 8) = 2/9. P(`</s>` | NLP) = (3 + 1) / (3 + 8) = 4/11.
- Product = 1/6 x 1/9 x 2/9 x 4/11 = 8/5346 = 4/2673.
- P(like | I) = (2 + 1) / (3 + 8) = 3/11 = 0.273, down from 0.667.
- **Answer:** P = **4/2673 = 0.0015** (no longer 0). Smoothing takes probability from seen pairs (like | I: **0.667 -> 0.273**) and gives it to unseen ones.

**Problem 7 (perplexity).** (a) Find the perplexity of "`<s>` I like NLP `</s>`" under the plain (MLE) bigram model. (b) Find the perplexity of "`<s>` you study NLP `</s>`" under the Laplace model.

- N = number of predicted tokens = I, like, NLP, `</s>` = 4 (do not count `<s>`).
- (a) PP = P ^ (-1/N) = (1/3) ^ (-1/4) = 3 ^ (1/4) = 1.316. With logs: -log2(1/3) = 1.585 bits; / 4 = 0.396 bits per token; 2 ^ 0.396 = 1.316.
- (b) PP = (4/2673) ^ (-1/4) = (668.25) ^ (1/4) = 5.084. Under the MLE model it would be infinite, because P = 0.
- **Answer:** (a) **1.316**; (b) **5.084**. The rarer sentence surprises the model more, so its perplexity is higher.

## Classification and Evaluation Problems

**Problem 8 (Naive Bayes spam filter).** Training data: spam = "free money now", "free prize win"; ham = "meeting today", "money for lunch today", "project meeting now". Classify "free money today" with multinomial Naive Bayes and add-one smoothing.

- Priors: P(spam) = 2/5 = 0.4, P(ham) = 3/5 = 0.6.
- Vocabulary: free, money, now, prize, win, meeting, today, for, lunch, project: V = 10.
- Spam has 6 words in total (free 2, money 1, now 1, prize 1, win 1). Ham has 9 (meeting 2, today 2, money 1, for 1, lunch 1, project 1, now 1).
- P(free | spam) = (2 + 1) / (6 + 10) = 3/16; P(money | spam) = 2/16; P(today | spam) = 1/16.
- P(free | ham) = (0 + 1) / (9 + 10) = 1/19; P(money | ham) = 2/19; P(today | ham) = 3/19.
- Spam score = 0.4 x 3/16 x 2/16 x 1/16 = 0.000586. Ham score = 0.6 x 1/19 x 2/19 x 3/19 = 0.000525.
- Normalize: P(spam | text) = 0.000586 / (0.000586 + 0.000525) = 0.527.
- **Answer:** **spam**, with probability **0.527**. scikit-learn's `MultinomialNB(alpha=1)` on `CountVectorizer` counts gives the same 0.527. The prior favoured ham, but "free" tipped it.

**Problem 9 (logistic regression and softmax).** (a) A sentiment model has weights w1 = 0.8 (positive-word count), w2 = -1.2 (negative-word count) and bias b = -0.5. A review has 3 positive and 1 negative word. Find P(positive) and the log loss if the review is really positive, and if it is really negative. (b) A 3-class model outputs logits [2, 1, 0]. Find the softmax probabilities and the cross-entropy loss if the first class is correct.

- (a) z = 0.8 x 3 + (-1.2) x 1 - 0.5 = 2.4 - 1.2 - 0.5 = 0.7. p = 1 / (1 + e^(-0.7)) = 1 / (1 + 0.4966) = 0.6682 >= 0.5, so predict positive.
- Loss if y = 1: -ln(0.6682) = 0.4032. Loss if y = 0: -ln(1 - 0.6682) = -ln(0.3318) = 1.1032.
- (b) e^2 = 7.3891, e^1 = 2.7183, e^0 = 1; sum = 11.1074. Softmax = 0.6652, 0.2447, 0.0900. Loss = -ln(0.6652) = 0.4076.
- **Answer:** (a) p = **0.668** (positive); loss **0.403** if right, **1.103** if wrong. (b) **[0.665, 0.245, 0.090]**, loss **0.408**. A confident wrong answer costs more than a confident right one.

**Problem 10 (precision, recall, F1).** A spam filter checks 200 emails; 60 are spam. It flags 50 emails, and 45 of them are really spam. Find accuracy, precision, recall and F1. Compare with a lazy model that marks every email as ham.

```text
                 predicted spam   predicted ham
actual spam         TP = 45          FN = 15
actual ham          FP = 5           TN = 135
```

- Accuracy = (45 + 135) / 200 = 0.90. Precision = 45 / (45 + 5) = 0.90. Recall = 45 / (45 + 15) = 0.75.
- F1 = 2 x 0.90 x 0.75 / (0.90 + 0.75) = 1.35 / 1.65 = 0.818.
- Lazy model: TP = 0, so accuracy = 140 / 200 = 0.70, but recall = 0 and F1 = 0 (precision is 0/0; scikit-learn reports 0 with a warning).
- **Answer:** accuracy **0.90**, precision **0.90**, recall **0.75**, F1 **0.818**. The lazy model still has 70% accuracy, which is why imbalanced data is judged with precision, recall and F1.

**Problem 11 (BLEU and ROUGE).** Reference: "the cat is on the mat". Candidates: A = "the the the the the the the", B = "the cat sat on the mat", C = "the cat". Find (a) the clipped unigram precision of A, (b) BLEU-2 of B (unigram and bigram precision, equal weights), (c) BLEU-2 and ROUGE-1 recall of C.

- (a) A has 7 words, all "the". The reference has "the" only twice, so clip to 2: p1 = 2/7 = 0.286 (without clipping it would be a wrong 7/7).
- (b) B unigrams: the, cat, sat, on, the, mat; all but "sat" match, so p1 = 5/6 = 0.833. B bigrams: the cat (yes), cat sat (no), sat on (no), on the (yes), the mat (yes), so p2 = 3/5 = 0.6. Both have 6 words, so BP = 1. BLEU-2 = 1 x exp(0.5 x ln 0.833 + 0.5 x ln 0.6) = sqrt(0.833 x 0.6) = sqrt(0.5) = 0.707.
- (c) C: p1 = 2/2 = 1 and p2 = 1/1 = 1, but c = 2 < r = 6, so BP = e^(1 - 6/2) = e^(-2) = 0.135. BLEU-2 = 0.135. ROUGE-1 recall = matching words / reference words = 2/6 = 0.333 (for B it is 5/6 = 0.833).
- **Answer:** (a) **0.286**; (b) **0.707**; (c) BLEU-2 **0.135**, ROUGE-1 recall **0.333**. Precision alone would call C perfect: the brevity penalty (BLEU) and recall (ROUGE) catch that it is too short. NLTK's `sentence_bleu(..., weights=(0.5, 0.5))` gives the same values.

## Preprocessing and Tagging Problems

**Problem 12 (edit distance).** Find the Levenshtein distance from "kitten" to "sitting" (insert, delete and substitute all cost 1) and list the operations.

- Fill the table row by row: D[i][j] = min(top + 1, left + 1, diagonal + (0 if the letters match, else 1)). The first row and column are 0, 1, 2, ...

```text
        ""  s  i  t  t  i  n  g
   ""    0  1  2  3  4  5  6  7
   k     1  1  2  3  4  5  6  7
   i     2  2  1  2  3  4  5  6
   t     3  3  2  1  2  3  4  5
   t     4  4  3  2  1  2  3  4
   e     5  5  4  3  2  2  3  4
   n     6  6  5  4  3  3  2  3
```

- Operations: substitute k -> s ("sitten"), substitute e -> i ("sittin"), insert g ("sitting").
- **Answer:** **3** (the bottom-right cell). `nltk.edit_distance("kitten", "sitting")` returns 3; with `substitution_cost=2` it returns 5.

**Problem 13 (stemming vs lemmatization).** Give the Porter stem and the WordNet lemma (first without a POS, then with the right POS) of: studies, studying, flies, running, better, was, caring, feet, university, universal.

| Word | Porter stem | Lemma, no POS | Lemma, right POS |
|---|---|---|---|
| studies | studi | study | study (n) |
| studying | studi | studying | study (v) |
| flies | fli | fly | fly (n) |
| running | run | running | run (v) |
| better | better | better | good (a) |
| was | wa | wa | be (v) |
| caring | care | caring | care (v) |
| feet | feet | foot | foot (n) |
| university | univers | university | university (n) |
| universal | univers | universal | universal (a) |

- **Answer:** as in the table (NLTK 3.10 output). Lessons: stems can be non-words (studi, fli, wa); stemming merges "university" and "universal" (over-stemming); the lemmatizer needs the POS, or it treats every word as a noun ("was" -> "wa", "running" unchanged); only the lemmatizer knows irregular forms (feet -> foot, better -> good).

**Problem 14 (POS tags).** (a) Give the Penn Treebank tags of "The students quickly wrote their answers." (b) Tag both "refuse" and both "permit" in "They refuse to permit us to obtain the refuse permit." (c) NLTK tags "I can book a flight to Delhi." as I/PRP can/MD book/NN a/DT flight/NN to/TO Delhi/NNP. Find the mistake.

- (a) The/DT students/NNS quickly/RB wrote/VBD their/PRP$ answers/NNS ./.
- (b) They/PRP refuse/VBP to/TO permit/VB us/PRP to/TO obtain/VB the/DT refuse/NN permit/NN ./.
- (c) After the modal "can", "book" is a verb: it should be VB. spaCy's small model gets VB here.
- **Answer:** (a) **DT NNS RB VBD PRP$ NNS .**; (b) first refuse = **VBP** (verb), first permit = **VB**, second refuse and permit = **NN** (nouns): the same word gets different tags from context; (c) **book/NN should be book/VB**. Both NLTK and spaCy give the answers in (a) and (b).

**Problem 15 (BIO tags for NER).** Tag "Apple Inc. was founded by Steve Jobs in Cupertino." with BIO tags, using ORG, PER and LOC. How many entities are there? Which of these sequences is invalid: (i) B-PER I-PER, (ii) O I-ORG, (iii) B-ORG B-ORG?

```text
Apple/B-ORG  Inc./I-ORG  was/O  founded/O  by/O  Steve/B-PER  Jobs/I-PER  in/O  Cupertino/B-LOC  ./O
```

- Count the B tags: Apple Inc., Steve Jobs, Cupertino.
- (ii) is invalid: an I tag must follow a B or I of the same type. (iii) is valid: two separate one-word organizations side by side.
- **Answer:** **3 entities**; sequence **(ii)** is invalid. spaCy gives the same spans (`token.ent_iob_` = B, I, O, O, O, B, I, O, B, O) but labels Cupertino `GPE` and uses `PERSON`.

## Neural Model Problems

**Problem 16 (attention weights).** One query q = [1, 0, 1, 0] attends to three tokens with keys k1 = [1, 0, 1, 0], k2 = [0, 1, 0, 1], k3 = [1, 1, 0, 0] and values v1 = [10, 0], v2 = [0, 10], v3 = [5, 5]. Use scaled dot-product attention. Find the weights and the output.

- Scores q · k: k1 = 1 + 0 + 1 + 0 = 2, k2 = 0, k3 = 1.
- d_k = 4, so divide by sqrt(4) = 2: [1, 0, 0.5].
- Softmax: e^1 = 2.7183, e^0 = 1, e^0.5 = 1.6487; sum = 5.3670. Weights = [0.5065, 0.1863, 0.3072] (they add up to 1).
- Output = 0.5065 x [10, 0] + 0.1863 x [0, 10] + 0.3072 x [5, 5] = [5.065 + 1.536, 1.863 + 1.536] = [6.601, 3.399].
- **Answer:** weights **[0.507, 0.186, 0.307]**, output **[6.60, 3.40]**. The query matches k1 best, so the output leans towards v1.

**Problem 17 (counting parameters).** A Keras model: Embedding(input_dim=10000, output_dim=64) -> LSTM(32) -> Dense(1). (a) Count the parameters. (b) How many does the recurrent layer have if it is GRU(32) or SimpleRNN(32)? (c) And Bidirectional(LSTM(32))?

- Embedding: 10000 x 64 = 640,000.
- LSTM: 4 x u x (n_in + u + 1) = 4 x 32 x (64 + 32 + 1) = 4 x 32 x 97 = 12,416.
- Dense(1): (32 + 1) x 1 = 33.
- (b) GRU (Keras default `reset_after=True`): 3 x 32 x (64 + 32 + 2) = 9,408. SimpleRNN: 32 x (64 + 32 + 1) = 3,104.
- (c) Two LSTMs (forward and backward): 2 x 12,416 = 24,832. Their outputs are joined, so Dense(1) now has 64 + 1 = 65 parameters.
- **Answer:** (a) **652,449** in total (almost all in the embedding); (b) GRU **9,408**, SimpleRNN **3,104**; (c) **24,832** for the bidirectional layer.

---

Source: [Bag of words (BoW) model in NLP](https://www.geeksforgeeks.org/nlp/bag-of-words-bow-model-in-nlp/), [Understanding TF-IDF (Term Frequency-Inverse Document Frequency)](https://www.geeksforgeeks.org/machine-learning/understanding-tf-idf-term-frequency-inverse-document-frequency/), [N-Gram Language Modelling with NLTK](https://www.geeksforgeeks.org/nlp/n-gram-language-modelling-with-nltk/), [Naive Bayes Classifiers](https://www.geeksforgeeks.org/machine-learning/naive-bayes-classifiers/), [Logistic Regression in Machine Learning](https://www.geeksforgeeks.org/machine-learning/understanding-logistic-regression/), [Introduction to Stemming](https://www.geeksforgeeks.org/machine-learning/introduction-to-stemming/), [Lemmatization with NLTK](https://www.geeksforgeeks.org/python/python-lemmatization-with-nltk/), [POS(Parts-Of-Speech) Tagging in NLP](https://www.geeksforgeeks.org/nlp/nlp-part-of-speech-default-tagging/), [Named Entity Recognition](https://www.geeksforgeeks.org/nlp/named-entity-recognition/), [Transformers in Machine Learning](https://www.geeksforgeeks.org/machine-learning/getting-started-with-transformers/), [Natural Language Processing Interview Question](https://www.geeksforgeeks.org/nlp/advanced-natural-language-processing-interview-question/)

Previous: [12.8 Interview Questions: Tasks and Applications](08-interview-questions-tasks-and-applications.md) | [Chapter 12 home](README.md) | Next: [12.10 Quizzes and Practice Links](10-quizzes-and-practice-links.md)
