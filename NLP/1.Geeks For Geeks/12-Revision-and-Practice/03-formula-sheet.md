# 12.3 Formula Sheet

Write the formula first, then put in the numbers: examiners give marks for the method. Every heading links to the note that explains the formula.

- Symbols used everywhere below: `x` = ordinary multiplication, `·` = dot product or matrix product, `*` = element-wise multiplication, `^` = power, `ln` = natural log, `log10` = log base 10, `sum` = add over all items, `prod` = multiply over all items.

## Text Representation ([Chapter 4](../04-Text-Representation/README.md))

### One-hot and Bag of Words ([4.1](../04-Text-Representation/01-one-hot-encoding.md), [4.2](../04-Text-Representation/02-bag-of-words.md))

```text
Length of a one-hot vector = V        (one 1, all others 0)
Length of a BoW vector     = V        (entry i = count of word i in the document)
Number of n-grams in a text of T tokens = T - n + 1
```

- V = vocabulary size (number of distinct words). T = number of tokens. n = 1 (unigram), 2 (bigram), 3 (trigram).
- Example: "the cat sat on the mat" has T = 6, so 5 bigrams and 4 trigrams.

### TF-IDF ([4.3](../04-Text-Representation/03-tf-idf.md))

```text
TF(t, d)     = count of t in d / total terms in d
IDF(t)       = log(N / df(t))                         textbook (GfG uses log10)
TF-IDF(t, d) = TF(t, d) x IDF(t)

scikit-learn TfidfVectorizer (defaults: smooth_idf=True, norm='l2'):
IDF(t)       = ln((1 + n) / (1 + df(t))) + 1
row value    = raw count x IDF, then each row is divided by its L2 norm
L2 norm      = sqrt(sum of squares of the row)
```

- t = term (word); d = document; N or n = number of documents; df(t) = number of documents that contain t.
- A word found in every document gets textbook IDF = log(1) = 0. In scikit-learn the "+ 1" keeps it above 0, so its weight is small but not zero.
- scikit-learn uses the raw count as TF (it does not divide by document length). The L2 step handles length.
- Example (GfG): D1 = "The cat sat on the mat." with 6 terms, N = 3, and "cat" is only in D1. TF = 1/6 = 0.1667, IDF = log10(3/1) = 0.4771, TF-IDF = 0.1667 x 0.4771 = **0.0795**. scikit-learn's IDF for "cat" is ln(4/2) + 1 = 1.6931 instead.

## Similarity and Distance

### Cosine similarity ([5.1](../05-Word-and-Document-Embeddings/01-word-embeddings-and-word2vec.md), [4.3](../04-Text-Representation/03-tf-idf.md))

```text
cos(A, B) = (A · B) / (||A|| x ||B||)
A · B     = A1 x B1 + A2 x B2 + ... + An x Bn
||A||     = sqrt(A1^2 + A2^2 + ... + An^2)
```

- A, B = two vectors (BoW, TF-IDF or embeddings). 1 = same direction, 0 = nothing in common, -1 = opposite (only possible with negative values, as in embeddings).
- Example: A = [1, 0, 0, 0, 1, 1, 1, 2], B = [0, 0, 1, 1, 0, 1, 1, 2]. A · B = 1 + 1 + 4 = 6, ||A|| = ||B|| = sqrt(8). cos = 6 / 8 = **0.75**.

### Jaccard similarity and edit distance ([4.2](../04-Text-Representation/02-bag-of-words.md), [1.5](../01-Introduction-to-NLP/05-applications-of-nlp.md))

```text
Jaccard(A, B) = |A ∩ B| / |A ∪ B|

Edit (Levenshtein) distance, table D for words a and b:
D[i][0] = i        D[0][j] = j
D[i][j] = min( D[i-1][j] + 1,                      delete
               D[i][j-1] + 1,                      insert
               D[i-1][j-1] + (0 if a_i = b_j else 1) )   substitute
Answer = D[len(a)][len(b)]
```

- Jaccard: A, B = sets of words; ∩ = words in both; ∪ = words in either. It ignores counts.
- Edit distance = the fewest insertions, deletions and substitutions that turn one word into the other. Spell checkers use it (1.5). Example: kitten -> sitting = **3**. Some books give a substitution a cost of 2, which gives 5 here.

## Language Models ([4.4](../04-Text-Representation/04-n-gram-language-models.md))

```text
Chain rule:   P(w1, w2, ..., wN) = P(w1) x P(w2 | w1) x ... x P(wN | w1 ... wN-1)
Markov (bigram) assumption:  P(wi | w1 ... wi-1) ≈ P(wi | wi-1)
Bigram MLE:   P(wi | wi-1) = C(wi-1 wi) / C(wi-1)
Trigram MLE:  P(wi | wi-2 wi-1) = C(wi-2 wi-1 wi) / C(wi-2 wi-1)
Laplace (add-one): P(wi | wi-1) = (C(wi-1 wi) + 1) / (C(wi-1) + V)
Perplexity:   PP(W) = P(w1 ... wN) ^ (-1/N)
                    = 2 ^ ( -(1/N) x sum of log2 P(wi | history) )
```

- C(...) = how many times the word or word pair appears in the training text. V = vocabulary size. N = number of predicted tokens (count the end marker `</s>`, not the start marker `<s>`).
- MLE = maximum likelihood estimate (plain counting). An unseen pair gets probability 0 and makes the whole sentence 0. Laplace smoothing fixes that.
- Lower perplexity = better model. It is the "average number of choices" the model hesitates between.
- Example: if "I" appears 3 times and "I like" 2 times, P(like | I) = 2/3. With Laplace and V = 8, it becomes (2 + 1) / (3 + 8) = 3/11 = 0.273.
- A sentence with probability 1/3 over N = 4 predicted tokens has PP = 3^(1/4) = **1.316**.

## Topic Models and Embeddings ([4.5](../04-Text-Representation/05-latent-semantic-analysis.md), [5.1](../05-Word-and-Document-Embeddings/01-word-embeddings-and-word2vec.md))

```text
LSA (truncated SVD):  A ≈ Uk · Sk · Vk^T
Word analogy:         v(king) - v(man) + v(woman) ≈ v(queen)
```

- A = term-document matrix; k = number of topics kept; Uk = terms vs topics; Sk = topic strengths (singular values); Vk^T = topics vs documents.
- For the analogy, the answer is the word whose vector has the highest cosine similarity with the result.

## Classic Machine Learning ([Chapter 6](../06-Machine-Learning-for-NLP/README.md))

### Bayes theorem and Naive Bayes ([6.1](../06-Machine-Learning-for-NLP/01-naive-bayes.md), [9.2](../09-Text-Classification-and-Sentiment-Analysis/02-naive-bayes-text-classification.md))

```text
Bayes:        P(y | X) = P(X | y) x P(y) / P(X)
Naive Bayes:  y_hat = argmax over y of  P(y) x prod of P(xi | y)
In logs:      y_hat = argmax over y of  ln P(y) + sum of ln P(xi | y)
Multinomial NB with Laplace:  P(w | c) = (count(w, c) + 1) / (total words in c + V)
```

- y = class; X = (x1, ..., xn) = the features (words); P(y) = prior; P(X | y) = likelihood; P(y | X) = posterior; P(X) = evidence (the same for every class, so it can be skipped when comparing).
- "Naive" = it assumes the words are independent given the class. Logs stop very small products from becoming 0 on a computer.

### Logistic regression and SVM ([6.2](../06-Machine-Learning-for-NLP/02-logistic-regression.md), [6.3](../06-Machine-Learning-for-NLP/03-support-vector-machines.md))

```text
z = w · x + b
sigmoid(z) = 1 / (1 + e^(-z))           P(y = 1) = sigmoid(z)
log-odds:  ln(p / (1 - p)) = z
Log loss (binary cross-entropy):  L = -[ y x ln(p) + (1 - y) x ln(1 - p) ]
SVM hyperplane:  w · x + b = 0     margin width = 2 / ||w||
Hinge loss:      max(0, 1 - y x (w · x + b))      (y is -1 or +1)
```

- w = weights; x = features; b = bias; p = predicted probability; y = true label. Predict class 1 when p >= 0.5 (that is, z >= 0).
- Example: z = 0.7 gives p = 0.668. If y = 1, loss = -ln(0.668) = 0.403. If y = 0, loss = -ln(0.332) = 1.103.
- Random forest ([6.4](../06-Machine-Learning-for-NLP/04-random-forest.md)) has no single formula: the trees vote and the majority class wins (the average for regression). scikit-learn averages the trees' class probabilities instead of counting plain votes (soft voting). Each tree splits on **Gini** = 1 - sum of p_k^2 (p_k = share of class k in a node; 0 = pure, 0.5 = worst for two classes).

## Neural Networks ([Chapter 7](../07-Deep-Learning-for-NLP/README.md))

### Neuron, softmax and cross-entropy ([7.2](../07-Deep-Learning-for-NLP/02-artificial-neural-networks.md))

```text
Neuron:         y = f(w · x + b)            f = activation (ReLU, sigmoid, tanh)
ReLU(z) = max(0, z)       tanh(z) is between -1 and 1
Softmax:        p_i = e^(z_i) / sum over j of e^(z_j)
With temperature T:  p_i = e^(z_i / T) / sum over j of e^(z_j / T)
Cross-entropy:  L = - sum over classes of y_c x ln(p_c)  =  -ln(p of the true class)
```

- z = the raw scores (logits) of the classes; p = probabilities that add up to 1; y_c = 1 for the true class, 0 for the others.
- Temperature: T < 1 makes the distribution sharper (safe, repetitive text), T > 1 flatter (varied, error-prone text). Text generation ([11.4](../11-Text-Generation-Summarization-and-QA/04-text-generation-with-lstm.md)) and distillation ([8.4](../08-Pre-Trained-Language-Models/04-distilbert.md)) use it.
- Example: logits [2, 1, 0] -> softmax [0.665, 0.245, 0.090]. If the first class is the true one, loss = -ln(0.665) = 0.408.

### RNN, LSTM and GRU ([7.3](../07-Deep-Learning-for-NLP/03-recurrent-neural-networks.md), [7.4](../07-Deep-Learning-for-NLP/04-lstm.md), [7.5](../07-Deep-Learning-for-NLP/05-gru.md))

```text
RNN:   h_t = tanh(W_hh · h_(t-1) + W_xh · x_t + b_h)        y_t = W_hy · h_t

LSTM:  f_t = sigmoid(W_f · [h_(t-1), x_t] + b_f)            forget gate
       i_t = sigmoid(W_i · [h_(t-1), x_t] + b_i)            input gate
       C~_t = tanh(W_c · [h_(t-1), x_t] + b_c)              candidate memory
       C_t = f_t * C_(t-1) + i_t * C~_t                     new cell state
       o_t = sigmoid(W_o · [h_(t-1), x_t] + b_o)            output gate
       h_t = o_t * tanh(C_t)

GRU:   r_t = sigmoid(W_r · [h_(t-1), x_t] + b_r)            reset gate
       z_t = sigmoid(W_z · [h_(t-1), x_t] + b_z)            update gate
       h~_t = tanh(W_h · [r_t * h_(t-1), x_t] + b_h)        candidate
       h_t = (1 - z_t) * h_(t-1) + z_t * h~_t
```

- x_t = input at step t; h_t = hidden state; C_t = LSTM cell state (long-term memory); [a, b] = the two vectors joined end to end; W, b = weights and biases learned in training.
- Gates use sigmoid (0 = block, 1 = let through). LSTM has 3 gates, GRU has 2 and no separate cell state. Some books and Keras swap the roles of z_t and (1 - z_t) in the GRU: the idea is the same.

### Attention and the Transformer ([7.7](../07-Deep-Learning-for-NLP/07-transformers.md))

```text
Attention(Q, K, V) = softmax( Q · K^T / sqrt(d_k) ) · V
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_O
     head_i = Attention(Q · W_i^Q, K · W_i^K, V · W_i^V)
FFN(x) = ReLU(x · W1 + b1) · W2 + b2
Sinusoidal positions:  PE(pos, 2i) = sin(pos / 10000^(2i / d_model))
                       PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
```

- Q = queries ("what am I looking for"), K = keys ("what do I contain"), V = values ("what I pass on"). d_k = size of each key vector; h = number of heads; d_model = size of the token vectors; pos = position of the token.
- Dividing by sqrt(d_k) keeps the scores small, so softmax does not become too sharp and gradients do not vanish. Self-attention compares every token with every token, so its cost grows with the square of the sequence length.

### Counting parameters ([7.3](../07-Deep-Learning-for-NLP/03-recurrent-neural-networks.md) to [7.5](../07-Deep-Learning-for-NLP/05-gru.md))

```text
Embedding(V, d)       = V x d
Dense(n_out)          = (n_in + 1) x n_out
SimpleRNN(u)          = u x (n_in + u + 1)
LSTM(u)               = 4 x u x (n_in + u + 1)
GRU(u), Keras default = 3 x u x (n_in + u + 2)     (reset_after=True adds a second bias)
```

- n_in = size of the input vector at each step; u = number of units. LSTM has 4 weight blocks (3 gates + candidate), GRU has 3.

## Evaluation ([9.1](../09-Text-Classification-and-Sentiment-Analysis/01-text-classification-with-scikit-learn.md), [10.5](../10-Information-Extraction-and-Machine-Translation/05-machine-translation-with-transformers.md), [11.1](../11-Text-Generation-Summarization-and-QA/01-summarization-with-hugging-face.md))

```text
Accuracy  = (TP + TN) / (TP + TN + FP + FN)
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 x Precision x Recall / (Precision + Recall)
Macro-F1  = average of the F1 of each class

BLEU = BP x exp( sum over n of w_n x ln p_n )         usually n = 1..4, w_n = 1/4
p_n  = clipped matching n-grams / n-grams in the candidate
BP   = 1 if c > r,  else e^(1 - r/c)
ROUGE-N recall = matching n-grams / n-grams in the reference
```

- TP = true positives (predicted yes, really yes); FP = predicted yes, really no; FN = predicted no, really yes; TN = predicted no, really no.
- Precision = "of what I flagged, how much was right". Recall = "of what was really there, how much I found". F1 balances both and is the honest score when classes are imbalanced.
- Example: TP = 45, FP = 5, FN = 15, TN = 135. Accuracy = 0.90, precision = 0.90, recall = 0.75, F1 = **0.818**.
- BLEU (translation) is precision-based: "clipped" means a candidate word is counted at most as often as it appears in the reference. c = candidate length, r = reference length. The brevity penalty BP punishes candidates that are too short.
- ROUGE (summaries) is recall-based: how much of the human reference the system covered. ROUGE-1 uses single words, ROUGE-2 word pairs, ROUGE-L the longest common subsequence.
- Example: reference "the cat is on the mat", candidate "the the the the the the the". Clipped unigram precision = 2/7 = **0.286** ("the" counts only twice).

---

Source: [Understanding TF-IDF (Term Frequency-Inverse Document Frequency)](https://www.geeksforgeeks.org/machine-learning/understanding-tf-idf-term-frequency-inverse-document-frequency/), [N-Gram Language Modelling with NLTK](https://www.geeksforgeeks.org/nlp/n-gram-language-modelling-with-nltk/), [Naive Bayes Classifiers](https://www.geeksforgeeks.org/machine-learning/naive-bayes-classifiers/), [Logistic Regression in Machine Learning](https://www.geeksforgeeks.org/machine-learning/understanding-logistic-regression/), [Introduction to Recurrent Neural Networks](https://www.geeksforgeeks.org/machine-learning/introduction-to-recurrent-neural-network/), [Introduction to Long Short Term Memory](https://www.geeksforgeeks.org/deep-learning/deep-learning-introduction-to-long-short-term-memory/), [Gated Recurrent Unit Networks](https://www.geeksforgeeks.org/machine-learning/gated-recurrent-unit-networks/), [Transformers in Machine Learning](https://www.geeksforgeeks.org/machine-learning/getting-started-with-transformers/), [Natural Language Processing Interview Question](https://www.geeksforgeeks.org/nlp/advanced-natural-language-processing-interview-question/)

Previous: [12.2 Last-Minute Notes: Chapters 6-11](02-last-minute-notes-chapters-6-to-11.md) | [Chapter 12 home](README.md) | Next: [12.4 Code Cheat Sheet: Libraries](04-code-cheat-sheet.md)
