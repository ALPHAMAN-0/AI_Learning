# 12.11 Study Plan

There are two plans. The 4-week plan (about 2 hours a day) is for a first full pass, with one hands-on task every day. The 2-week fast track is for students who studied NLP or machine learning before.
Do each hands-on task yourself before you read its answer. Code you type and run is remembered far better than code you only read.

- **Q** = interview questions: Q1-Q10 and X1-X5 in [12.5](05-interview-questions-basics-and-preprocessing.md), Q11-Q22 and X6-X11 in [12.6](06-interview-questions-representation-and-embeddings.md), Q23-Q45 and X12-X18 in [12.7](07-interview-questions-models-and-transformers.md), Q46-Q64 and X19-X24 in [12.8](08-interview-questions-tasks-and-applications.md).
- **Problems** = solved problems 1-17 in [12.9](09-solved-problems.md). **Quiz** and project links are in [12.10](10-quizzes-and-practice-links.md). Code for every library is in [12.4](04-code-cheat-sheet.md).

## 4-Week Plan

| Day | Study | Hands-on task | Practise |
|---|---|---|---|
| 1 | [Chapter 1](../01-Introduction-to-NLP/README.md): 1.1-1.3 (NLP, NLU vs NLG, phases) | Take one sentence and write what each phase of NLP does with it | Q1, Q10, X1 |
| 2 | Chapter 1: 1.4-1.7 (importance, applications, future) | List five apps you use and the NLP task inside each | 1.7 practice questions |
| 3 | [Chapter 2](../02-NLP-Libraries-in-Python/README.md): 2.1-2.3 (overview, NLTK, spaCy) | Install NLTK and spaCy, download `punkt_tab` and `en_core_web_sm`, tokenize one paragraph with both and compare | 12.4 NLTK and spaCy tables |
| 4 | Chapter 2: 2.4-2.7 (TextBlob, gensim, transformers) | Get TextBlob polarity for three reviews; run a `sentiment-analysis` pipeline if PyTorch is installed | 2.7 practice questions |
| 5 | [Chapter 3](../03-Text-Preprocessing/README.md): 3.1-3.4 (regex, normalization, tokenization) | Write regexes that pull emails and numbers out of a paragraph; split it with `sent_tokenize` and `word_tokenize` | Q2, Q4, X5 |
| 6 | Chapter 3: 3.5-3.8 (stop words, punctuation, stemming, lemmatization) | Do Problem 13 on paper, then run Porter and WordNet on the same words | Q3, Q7, X2-X4 |
| 7 | Chapter 3: 3.9-3.11 (POS tagging, parsing) | Tag three sentences with NLTK and spaCy and find a disagreement (Problem 14); draw one dependency tree with displaCy | Q5, Q6, Q8, Q9; NLP Quiz |
| 8 | [Chapter 4](../04-Text-Representation/README.md): 4.1-4.2 (one-hot, BoW) | Do Problem 1 by hand, then check it with `CountVectorizer` | Q11, X11 |
| 9 | Chapter 4: 4.3 (TF-IDF) | Do Problems 2 and 3 by hand, then compare with `TfidfVectorizer` and `cosine_similarity` | Q12, X9 |
| 10 | Chapter 4: 4.4 (n-gram models) | Do Problems 5-7; count the bigrams of a short text with `nltk.ngrams` and `Counter` | Q13, Q14 |
| 11 | Chapter 4: 4.5-4.7 (LSA, LDA) | Run `TruncatedSVD(n_components=2)` and a 2-topic gensim `LdaModel` on six short documents; print the topics | Q15, X8; 4.7 practice questions |
| 12 | [Chapter 5](../05-Word-and-Document-Embeddings/README.md): 5.1 (Word2Vec) | Train gensim `Word2Vec` on ten sentences (`min_count=1`) and call `most_similar`; do Problem 4 | Q16, Q21, X6 |
| 13 | Chapter 5: 5.2-5.6 (GloVe, fastText, ELMo, Doc2Vec) | Get a fastText vector for a word that is not in the training text; get a Doc2Vec vector with `infer_vector` | Q17-Q20, Q22, X7, X10 |
| 14 | [Chapter 6](../06-Machine-Learning-for-NLP/README.md): 6.1-6.2 (Naive Bayes, logistic regression) | Do Problem 8 by hand and check it with `MultinomialNB(alpha=1)`; do Problem 9 | X12, X13 |
| 15 | Chapter 6: 6.3-6.5 (SVM, random forest) | Train Naive Bayes, logistic regression, `LinearSVC` and a random forest on the same TF-IDF data and compare their accuracy | X14; 6.5 practice questions |
| 16 | [Chapter 7](../07-Deep-Learning-for-NLP/README.md): 7.1-7.3 (overview, ANN, RNN) | Compute softmax and cross-entropy for logits [3, 1, 0] by hand, then with NumPy | Q23-Q25 |
| 17 | Chapter 7: 7.4-7.6 (LSTM, GRU, seq2seq) | Do Problem 17; if Keras is installed, build the model from 12.4 and check the counts with `model.summary()` | Q26-Q29, X15 |
| 18 | Chapter 7: 7.7-7.8 (the Transformer) | Do Problem 16 by hand, then with NumPy | Q30-Q33, X16, X17 |
| 19 | [Chapter 8](../08-Pre-Trained-Language-Models/README.md): 8.1-8.4 (overview, BERT, RoBERTa, DistilBERT) | Run a `fill-mask` pipeline; print how a BERT tokenizer splits "unhappiness" and a made-up word | Q34-Q37, Q39 |
| 20 | Chapter 8: 8.5-8.9 (GPT, Transformer-XL, T5, fine-tuning) | Generate from one prompt with GPT-2 three ways: greedy, `num_beams=4`, `do_sample=True`; compare | Q38, Q40-Q45; Natural Language Processing Quiz Questions |
| 21 | [Chapter 9](../09-Text-Classification-and-Sentiment-Analysis/README.md): 9.1-9.3 (scikit-learn, Naive Bayes, logistic regression) | Build a TF-IDF + logistic regression pipeline and print `classification_report`; do Problem 10 | Q50, X20 |
| 22 | Chapter 9: 9.4-9.6 (RNN, CNN, fake news) | Write the Keras model (TextVectorization, Embedding, LSTM or Conv1D, Dense); train 1-2 epochs if TensorFlow is installed | X18 |
| 23 | Chapter 9: 9.7-9.9 (VADER, RNN sentiment) | Score ten short texts with VADER and TextBlob, including negation, CAPS and "!!"; note where they disagree | Q49, X21, X22 |
| 24 | [Chapter 10](../10-Information-Extraction-and-Machine-Translation/README.md): 10.1-10.3 (NER, spaCy NER, relations) | Do Problem 15; print `doc.ents` and `ent_iob_` for a news paragraph | Q46-Q48, X19, X23 |
| 25 | Chapter 10: 10.4-10.6 (statistical and neural translation) | Do Problem 11 by hand and check it with `sentence_bleu`; translate a sentence with a MarianMT model and `generate()` | Q51, X24 |
| 26 | [Chapter 11](../11-Text-Generation-Summarization-and-QA/README.md): 11.1-11.4 (summarization, text2text, LSTM generation) | Summarize one article with sumy (LSA and LexRank) and with a BART or T5 model; compare | Q52, Q55 |
| 27 | Chapter 11: 11.5-11.9 (FNet, RAG, generative QA, chatbot) | Build the retrieval step of RAG: TF-IDF + cosine similarity to pick the best of five passages for a question; add two rules to the chatbot | Q53, Q54, Q56-Q64 |
| 28 | Final revision: 12.1-12.4 and your mistakes list | Redo Problems 1-17 without looking; take both quizzes with a timer; answer 20 interview questions aloud | Rest after |

## 2-Week Fast Track

| Day | Study | Hands-on task |
|---|---|---|
| 1 | Chapters 1 and 2 | Install the libraries; tokenize one paragraph with NLTK, spaCy and TextBlob |
| 2 | Chapter 3 | Problems 12-14; NLP Quiz |
| 3 | Chapter 4: 4.1-4.3 | Problems 1-3, checked with scikit-learn |
| 4 | Chapter 4: 4.4-4.7 | Problems 5-7; a 2-topic LDA in gensim |
| 5 | Chapter 5 | Train Word2Vec and fastText on ten sentences; Problem 4 |
| 6 | Chapter 6 | Problems 8-9; compare four classifiers on the same TF-IDF data |
| 7 | Chapter 7 | Problems 16-17 |
| 8 | Chapter 8 | fill-mask and text-generation pipelines; Natural Language Processing Quiz Questions |
| 9 | Chapter 9 | Problem 10; a TF-IDF + logistic regression pipeline; VADER on ten texts |
| 10 | Chapter 10 | Problems 11 and 15; spaCy NER on a news paragraph |
| 11 | Chapter 11 | sumy vs a seq2seq summary; the TF-IDF retriever for RAG |
| 12 | Interview questions 12.5-12.8 | Answer them aloud, under a minute each |
| 13 | Both quizzes (timed) and all solved problems | Redo every wrong one |
| 14 | 12.1-12.4 and your mistakes list | Light revision only |

## Daily Habits

- Start each session by solving again one problem you got wrong the day before. Spaced repetition works better than re-reading.
- Type and run the code; do not copy-paste it. Change one input and predict the output before you run it again.
- For every calculation, write the formula first, then the numbers, then a quick check: probabilities add up to 1, cosine stays between -1 and 1, F1 lies between precision and recall.
- When a GfG snippet fails, look for the **Update** line in the matching note: most errors are old names (`punkt`, `get_feature_names`, `size=`, `Tokenizer`, removed pipelines).
- For interviews, answer ten questions aloud every day, each in under a minute: one definition line, one detail, one example.

---

Source: [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/), [Natural Language Processing Interview Question](https://www.geeksforgeeks.org/nlp/advanced-natural-language-processing-interview-question/)

Previous: [12.10 Quizzes and Practice Links](10-quizzes-and-practice-links.md) | [Chapter 12 home](README.md) | [All chapters](../README.md)
