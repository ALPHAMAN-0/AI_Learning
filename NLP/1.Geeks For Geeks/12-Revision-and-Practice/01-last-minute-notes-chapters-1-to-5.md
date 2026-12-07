# 12.1 Last-Minute Notes: Chapters 1-5

Read this the night before an exam. If a line is not clear, open its chapter (the link is in each heading).

## Introduction to NLP ([Chapter 1](../01-Introduction-to-NLP/README.md))

- **NLP:** helps computers understand, interpret and produce human language, in text and speech. It treats **language as data** and mixes linguistics, computer science and machine learning.
- Machines work only with numbers, so text must become **vectors** before a model can learn from it.
- Pipeline order: input -> preprocessing -> language analysis -> representation (text to vectors) -> model training -> output.
- History: **rule-based** systems -> **statistical** methods -> **neural networks** and large pre-trained models.
- Most applications combine a few core tasks: classification, NER, sentiment analysis, translation and text generation.

| | NLP | NLU | NLG |
|---|---|---|---|
| Job | The umbrella: every computer method for language | Text -> meaning (intent, slots, context) | Data or meaning -> text |
| Typical tasks | POS tagging, classification, parsing | Intent classification, slot filling, coreference | Content selection, aggregation, surface realization |
| Main risk | Early mistakes spread to later steps | A wrong intent | Unsupported or made-up facts |
| Evaluation | Precision, recall, F1 | Intent accuracy, slot F1 | BLEU, ROUGE, humans (the hardest to evaluate) |

- NLU and NLG are **parts of NLP**. A chatbot uses both: NLU on the user's message, NLG for the reply.

| Phase | Question it answers | Example: "Riya left her phone at the bank. Can you bring it to her?" |
|---|---|---|
| Lexical and morphological | What are the tokens and word parts? | Tokens with POS tags; lemma of "left" = "leave" |
| Syntactic (parsing) | Is it grammatical? | Subject Riya, verb left, object phone |
| Semantic | Does it make sense? | NER: Riya = PERSON; WSD: "bank" = money bank |
| Discourse integration | How do sentences link? | Anaphora: "it" = the phone, "her" = Riya |
| Pragmatic | What does the speaker really want? | "Can you bring it?" is a request, not a question |

- Four building blocks: **syntax, semantics, pragmatics, discourse**. Methods: rules, statistics, machine learning, deep learning.
- NLP matters because most text is **unstructured** (posts, emails, records); NLP turns it into structured information. Uses: talking to computers, information extraction, automation, translation, healthcare, content, security, research.
- Main challenges: **ambiguity**, many languages and dialects, privacy and **bias**.
- Applications: chatbots, autocomplete, voice assistants (speech recognition first, then NLU), machine translation, sentiment analysis, grammar checking, email filtering (= text classification).
- Trends: **multilingual, multimodal, efficient, grounded (RAG), fair and explainable** models. Ethics: bias and privacy.
- Exam tips: syntax asks "is it grammatical?", semantics "does it make sense?", pragmatics "what is meant?". Linking pronouns across sentences is **discourse**. "Can you pass the salt?" is the classic **pragmatic** example.

## NLP Libraries in Python ([Chapter 2](../02-NLP-Libraries-in-Python/README.md))

- GfG lists 15 Python NLP libraries. The five used most: **NLTK, spaCy, TextBlob, Gensim, Hugging Face Transformers**.

| Library | Best for | Key calls |
|---|---|---|
| NLTK | Learning and research: tokens, stems, lemmas, POS, NER, corpora | `word_tokenize`, `sent_tokenize`, `PorterStemmer`, `WordNetLemmatizer`, `pos_tag`, `ne_chunk` |
| spaCy | Fast production pipelines | `nlp = spacy.load("en_core_web_sm")`, `token.pos_`, `token.tag_`, `token.dep_`, `token.lemma_`, `doc.ents` |
| TextBlob | Quick sentiment and tokens (built on NLTK and Pattern) | `.sentiment` (polarity -1 to 1, subjectivity 0 to 1), `.words`, `.sentences` |
| VADER | Rule-based sentiment for social media | `polarity_scores(text)` |
| Gensim | Topic models, word vectors, similarity | `Dictionary`, `doc2bow`, `TfidfModel`, `Word2Vec`, `LdaModel`, `LsiModel` |
| Transformers | Pre-trained BERT, GPT, T5 and more | `pipeline()`, `AutoTokenizer`, `AutoModel...` |

- **Update (NLTK 3.10):** download `punkt_tab` (tokenizers), `averaged_perceptron_tagger_eng` (POS), `maxent_ne_chunker_tab` + `words` (NER), `stopwords`, `wordnet`. The old `punkt` pickle and `averaged_perceptron_tagger` names give a `LookupError`.
- NLTK pipeline for NER: `word_tokenize` -> `pos_tag` -> `ne_chunk`. The Porter stemmer lowercases ("commun"); the lemmatizer is case-sensitive.
- spaCy: `spacy.blank("en")` = tokenizer only. `en_core_web_sm` adds tok2vec, tagger, parser, attribute_ruler, lemmatizer and ner (the tokenizer is not in `nlp.pipe_names`). `pos_` = simple (VERB), `tag_` = detailed (VBD).
- TextBlob: high subjectivity means "opinion", not "positive". **Update:** `translate()` and `detect_language()` are gone.
- Gensim order: `simple_preprocess` -> `Dictionary` -> `doc2bow` -> `TfidfModel` -> similarity index or topic model. **Update (gensim 4):** `size` -> `vector_size`, `iter` -> `epochs`, `wv.vocab` -> `wv.index_to_key` / `key_to_index`; `gensim.summarization` was removed in 4.0.
- Transformers: `pipeline()` = quickest start, Auto classes = full control, models come from the **Hub**. **Update (transformers 5):** PyTorch only (no `TFAutoModel`); the `summarization`, `translation`, `text2text-generation` and `question-answering` pipelines were removed. Run seq2seq models with `AutoModelForSeq2SeqLM` + `generate()`.
- KerasNLP is now called **KerasHub**.

## Text Preprocessing ([Chapter 3](../03-Text-Preprocessing/README.md))

- **Regex:** `*` 0 or more, `+` 1 or more, `?` 0 or 1, `^`/`$` anchors, `\d \w \s` classes (`\w` also matches digits and `_`), `[^...]` = NOT, `( )` groups. `.*` is greedy, `.*?` lazy. `re.match` checks only the start, `re.search` scans everything, `re.findall` returns every match.
- **Normalization:** lowercase, remove numbers, punctuation and extra spaces, expand contractions, strip accents, fix spelling. It shrinks the vocabulary, but **over-normalization** loses meaning ("US" -> "us").

| Token type | Example | Note |
|---|---|---|
| Word | "Chatbots are helpful." -> Chatbots, are, helpful, . | Has the **OOV** problem |
| Character | "Chat" -> C, h, a, t | No OOV, but very long sequences |
| Subword | "timetable" -> time, table | Small vocabulary, few or no OOV words |
| Sentence | "AI is new. ML is fun." -> 2 sentences | Work one sentence at a time |
| N-gram | (Machine, learning), (learning, is) | Keeps nearby words together |

- **BPE** keeps merging the most frequent neighbouring pair. **WordPiece** (BERT) marks inner pieces with `##`. **SentencePiece** works on raw text.
- NLTK tokenizers (all need `punkt_tab`): `sent_tokenize` (Punkt), `word_tokenize` ("Don't" -> "Do" + "n't"), `TreebankWordTokenizer`, `WordPunctTokenizer` ("Don", "'", "t"), `RegexpTokenizer(r'\w+')` (drops punctuation but breaks "U.S." and "5.50"). spaCy keeps "U.S." and "a.m." whole.
- **Stop words:** frequent, low-meaning words; NLTK's English list has **198**. Remove them for search, BoW, TF-IDF and topic models; keep them (above all "not") for sentiment, translation and QA.
- **Punctuation removal:** `isalnum()`, `str.translate` with `string.punctuation`, or regex. Do it **after** sentence splitting, and watch "n't", decimals and emoticons.

| Word | Porter | Snowball | Lancaster |
|---|---|---|---|
| studies | studi | studi | study |
| generously | gener | generous | gen |
| caring | care | care | car |
| organization | organ | organ | org |
| better | better | better | bet |

- **Stemming** = rules, fast, may give non-words. Lancaster is the most aggressive; Snowball (Porter2) is the improved, multi-language Porter. **Over-stemming** merges unrelated words (university, universe); **under-stemming** splits related ones (alumnus, alumni).
- **Lemmatization** = dictionary + POS, slower, real words, handles irregular forms. `WordNetLemmatizer` assumes `pos='n'`: "running" stays "running", `pos='v'` gives "run". Map Penn tags: J -> `a`, V -> `v`, N -> `n`, R -> `r`.
- **POS tags (Penn):** NN/NNS noun, NNP proper noun, VB/VBD/VBG/VBZ/VBP verbs, JJ adjective, RB adverb, PRP pronoun, DT, IN, CC, MD (modal), TO, CD (number). The same word gets different tags in different contexts.
- NLTK `pos_tag` uses a perceptron tagger. Backoff chain: Bigram -> Unigram -> Default tagger. **Update:** `tagger.evaluate()` is deprecated; use `tagger.accuracy(gold)`. spaCy `pos_` = Universal tags (NOUN), `tag_` = Penn (NN).
- **Parsing:** top-down (start symbol to tokens; recursive descent, LL; fails on left recursion) vs bottom-up (tokens to start symbol; shift-reduce, LR). **Constituency** trees group words into phrases; **dependency** trees link each word to its head (spaCy `dep_`).
- A common order: regex clean-up -> split sentences -> split words -> POS tag -> lemmatize (or stem) -> lowercase, remove stop words and punctuation. The exact steps depend on the task.

## Text Representation ([Chapter 4](../04-Text-Representation/README.md))

- **One-hot:** vector length = vocabulary size, one 1. Two different words have dot product 0 and cosine 0, so no meaning. **Update:** `OneHotEncoder(sparse=False)` is now `sparse_output=False`.
- **Bag of Words:** a document = the counts of each vocabulary word; order and grammar are lost. **Binary BoW** marks only presence. `CountVectorizer`: `fit_transform` learns the vocabulary and counts, `transform` reuses it on new text. **Update:** `get_feature_names()` was removed in scikit-learn 1.2; use `get_feature_names_out()`.
- **TF-IDF** = TF x IDF: high for words frequent in one document but rare in the others.

| | Textbook (GfG) | scikit-learn `TfidfVectorizer` |
|---|---|---|
| TF | count / document length | raw count |
| IDF | log(N / df) (GfG uses log10) | ln((1 + N) / (1 + df)) + 1 |
| Word in every document | IDF = 0 | small, but not 0 |
| Row scaling | none | L2 norm (squares of a row add up to 1) |

- GfG example: "cat" in "The cat sat on the mat." (6 words, N = 3, df = 1): 1/6 x log10(3) = **0.0795**. sklearn never matches the textbook exactly, even with `smooth_idf=False, norm=None`.
- **n-grams:** a sentence of N words has N - n + 1 n-grams. An **n-gram language model** uses the **chain rule** plus the **Markov assumption**. Bigram MLE: P(w2 | w1) = count(w1 w2) / count(w1) (divide by the FIRST word's count).
- One unseen n-gram makes the whole sentence 0. **Laplace:** add 1 to each count and V to the denominator. **Perplexity:** lower is better. A bigger n gives more context but sparser counts. **Update:** NLTK needs only `punkt_tab`.

| | LSA | LDA |
|---|---|---|
| Method | Term-document matrix + **truncated SVD** (k topics) | Bayesian generative model |
| Input | Counts or TF-IDF | Word counts (BoW) |
| Topic values | Any real number, even negative | Probabilities that add up to 1 |
| Read it as | Harder to read | "90% sport, 10% food" |

- LSA handles synonyms, but only partly words with many meanings. `TruncatedSVD` works on sparse TF-IDF and does not centre the data (unlike PCA).
- LDA: a document is a mixture of topics, a topic a mixture of words; unsupervised, you choose k. **alpha** = topics per document, **beta (eta)** = words per topic. Here LDA is not Linear Discriminant Analysis.
- **Update:** gensim's `log_perplexity()` returns a per-word bound (GfG prints -5.05). The perplexity is 2^(-bound) = 2^5.05, about 33.
- All of these are built on counts, so they miss word meaning. Dense embeddings (Chapter 5) fix that.

## Word and Document Embeddings ([Chapter 5](../05-Word-and-Document-Embeddings/README.md))

- A **word embedding** is a dense vector (often 50 to 300 numbers) in which similar words sit close together. Closeness = **cosine similarity** (A · B) / (|A| x |B|), from -1 to 1.

| Model | From | How it learns | Unseen word? | Contextual? |
|---|---|---|---|---|
| Word2Vec | Google | Predicts words in local windows (CBOW or skip-gram) | No vector (`KeyError`) | No |
| GloVe | Stanford | Fits dot products to log co-occurrence counts (global matrix) | No vector | No |
| fastText | Facebook AI Research | Word2Vec-style, on character n-grams (3 to 6 characters) | Yes, built from n-grams | No |
| ELMo | TF Hub model (GfG code) | Deep bidirectional LSTM language model, character input | Yes | Yes |
| Doc2Vec | (gensim) | Word2Vec + one vector per document tag | `infer_vector` for new documents | No |

- **CBOW** predicts the center word from its context (faster, frequent words); **skip-gram** predicts the context from the word (rare words, small data). gensim: `sg=0` (default) / `sg=1`.
- **Window** = context words on each side. **Negative sampling** replaces a huge softmax with a few yes/no checks against random words.
- gensim 4: `Word2Vec(sentences, vector_size=100, window=5, min_count=1, sg=0, epochs=5)`, vectors in `model.wv`. The default `min_count=5` drops rare words, so tiny corpora need `min_count=1`.
- Analogies (king - man + woman ≈ queen) only work with vectors trained on big corpora. Pre-trained GloVe: `gensim.downloader.load("glove-wiki-gigaword-50")`.
- **Update:** GfG's GloVe code uses the Keras `Tokenizer`, which is not in Keras 3: use `TextVectorization`.
- **Static** embeddings: one vector per word, so "bank" is the same in "river bank" and "bank loan". **Contextual** embeddings: a new vector in each sentence.
- ELMo mixes all its LSTM layers with learned weights (low layers = syntax, high layers = meaning) and gives 1024 numbers per token. It joins two one-direction LSTMs; **BERT** (8.2) reads both sides at once with self-attention.
- **Doc2Vec:** input `TaggedDocument(words, tags)`. **PV-DM** (`dm=1`, default, like CBOW) vs **PV-DBOW** (`dm=0`, like skip-gram, faster). Training documents: `model.dv[tag]`. **Update:** `model.docvecs` is now `model.dv`.
- Exam tip: Word2Vec is predictive and local, GloVe count-based and global; both are static and have no vector for unseen words. fastText fixes unseen words; ELMo and BERT fix many-meaning words.

---

Source: [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/)

[Chapter 12 home](README.md) | Next: [12.2 Last-Minute Notes: Chapters 6-11](02-last-minute-notes-chapters-6-to-11.md)
