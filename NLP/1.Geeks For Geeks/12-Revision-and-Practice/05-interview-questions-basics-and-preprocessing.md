# 12.5 Interview Questions: Basics and Preprocessing

Interviewers ask NLP questions to see if you understand how a machine turns human language into something it can work with.
They start with the basics (what NLP is, tokens, stems, tags), then move to vectors, models, Transformers, LLMs and real tasks.

- Core topics: NLU and NLG, tokenization, stemming and lemmatization, POS tagging, parsing, ambiguity. Advanced topics: embeddings, RNNs, attention, BERT and GPT, fine-tuning, RAG, evaluation.
- How to answer: give a short first sentence, then one or two details, then an example if they want more. Practise aloud.
- All 64 questions from the GfG page: Q1-Q10 here, [Q11-Q22](06-interview-questions-representation-and-embeddings.md), [Q23-Q45](07-interview-questions-models-and-transformers.md), [Q46-Q64](08-interview-questions-tasks-and-applications.md). The tag "(GfG n)" gives the question's number on the GfG page.

## NLP Basics ([Chapter 1](../01-Introduction-to-NLP/README.md))

- **Q1. What is NLP, and what are its core components? (GfG 1)** **NLP** is the part of AI that lets computers understand, interpret and produce human language, as text or speech. It mixes linguistics, computer science and machine learning. Its two core parts are **NLU** (understanding: meaning, intent, entities, sentiment) and **NLG** (generation: summaries, replies, reports). Voice assistants add speech processing: speech to text (ASR) and text to speech (TTS). See [1.1](../01-Introduction-to-NLP/01-what-is-nlp.md) and [1.2](../01-Introduction-to-NLP/02-nlp-vs-nlu-vs-nlg.md).

## Text Preprocessing ([Chapter 3](../03-Text-Preprocessing/README.md))

- **Q2. What is tokenization, and what are its types? (GfG 2)** **Tokenization** splits text into small units called tokens. It is the first step, because embeddings, parsers and classifiers all work on tokens. Word level: "NLP is fun" -> ["NLP", "is", "fun"]. Subword level (BPE, WordPiece) splits rare words into known pieces, such as "unhappiness" -> "un" + "happiness"; BERT uses WordPiece and GPT models use byte-level BPE. Character level: "NLP" -> ["N", "L", "P"], good for typos. Sentence level splits a text into sentences. See [3.3](../03-Text-Preprocessing/03-what-is-tokenization.md).
- **Q3. What is the difference between stemming and lemmatization? (GfG 3)** Both reduce a word to a base form. **Stemming** cuts endings with fixed rules: fast, but the result may not be a real word ("studies" -> "studi"). Examples: Porter, Snowball, Lancaster. **Lemmatization** looks the word up with its part of speech and returns the dictionary form ("studies" -> "study", "better" as an adjective -> "good"): slower but correct. Trap: NLTK's `WordNetLemmatizer` treats every word as a noun unless you pass `pos`, so "was" -> "wa". See [3.7](../03-Text-Preprocessing/07-stemming.md) and [3.8](../03-Text-Preprocessing/08-lemmatization.md).
- **Q4. What is the Out-of-Vocabulary (OOV) problem? (GfG 4)** An **OOV** word is one the model never saw in training, so it has no vector or id for it. Word2Vec and GloVe fail on it, or map it to one shared `<UNK>` token. Example: a model trained on "I love NLP" knows nothing about "NLU". Fixes: subword tokenization (BPE, WordPiece), fastText vectors built from character n-grams, and character-level models. **Note:** BERT and ELMo cope with new words because of their input (word pieces for BERT, characters for ELMo), not just because they are contextual. See [5.3](../05-Word-and-Document-Embeddings/03-fasttext.md).
- **Q5. What is POS tagging, and why is it important? (GfG 25)** **POS tagging** gives each word its grammatical class (noun, verb, adjective, ...) from the word and its context. "Data science combines statistics and machine learning" -> Data/NN, science/NN, combines/VBZ, statistics/NNS, and/CC, machine/NN, learning/NN. Approaches: rule-based, statistical (HMM) and neural (BiLSTM-CRF, Transformers). It helps lemmatization, parsing, NER and word sense disambiguation. **Note:** taggers make mistakes: NLTK's tagger labels "combines" here as NNS (plural noun), while spaCy gets VBZ. See [3.9](../03-Text-Preprocessing/09-pos-tagging.md).
- **Q6. How does dependency parsing differ from constituency parsing? (GfG 26)** **Dependency parsing** links each word to its head word with a labelled arrow: in "She reads books", "reads" is the root, "She" is its `nsubj` and "books" its `dobj`. It is compact and good for information and relation extraction. **Constituency parsing** builds a tree of nested phrases: (S (NP She) (VP reads (NP books))). It shows the phrase structure and suits grammar checking. spaCy gives dependencies through `token.dep_`. See [3.10](../03-Text-Preprocessing/10-parsing.md).
- **Q7. How would you build a full text preprocessing pipeline? (GfG 50)** Lowercase, remove (or spell out) numbers, remove punctuation, squeeze extra spaces, tokenize, drop stop words, then stem or lemmatize, and POS-tag if needed. Pick only the steps your task needs: a Transformer wants almost raw text. **Update:** GfG downloads `punkt`; NLTK 3.10 needs `punkt_tab`. Spelling numbers out ("3" -> "three") needs the separate `inflect` package.

```python
import re, string, nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer
for pkg in ["punkt_tab", "stopwords", "wordnet"]:
    nltk.download(pkg)

text = "Data science uses scientific methods, algorithms and 5 types of processes!".lower()
text = re.sub(r"\d+", "", text)                                   # numbers
text = text.translate(str.maketrans("", "", string.punctuation))  # punctuation
text = " ".join(text.split())                                      # extra spaces
tokens = [w for w in word_tokenize(text) if w not in stopwords.words("english")]
print([PorterStemmer().stem(w) for w in tokens])
# ['data', 'scienc', 'use', 'scientif', 'method', 'algorithm', 'type', 'process']
print([WordNetLemmatizer().lemmatize(w) for w in tokens])
# ['data', 'science', 'us', 'scientific', 'method', 'algorithm', 'type', 'process']
```

- The lemmatizer turned "uses" into "us" because it guessed noun. `lemmatize("uses", pos="v")` gives "use".

## Meaning and Ambiguity ([1.3](../01-Introduction-to-NLP/03-phases-of-nlp.md))

- **Q8. What is coreference resolution? (GfG 29)** It finds all the words that point to the same real thing and links them. "Sundar Pichai leads Google. He has held the role since 2015. The company is in California." -> {Sundar Pichai, He} and {Google, The company}. Pronoun links (he, she, it) are pronominal resolution; noun-phrase links ("the company") are nominal resolution. It belongs to the discourse phase and helps summarization, QA and information extraction.
- **Q9. What is Word Sense Disambiguation (WSD), and how is it different from NER? (GfG 30)** **WSD** picks the right meaning of a word with several meanings, using the context: "bank" in "deposit money at the bank" is the financial bank. Methods: knowledge-based (the Lesk algorithm with WordNet, `nltk.wsd.lesk`), supervised and unsupervised. **NER** finds names of real things and labels them (PERSON, ORG, GPE). WSD asks "which meaning?"; NER asks "is this a name, and of what type?". See [10.1](../10-Information-Extraction-and-Machine-Translation/01-named-entity-recognition.md).
- **Q10. What is pragmatic ambiguity? (GfG 48)** The words are clear, but the meaning depends on the situation and the speaker's intent. "Can you pass the salt?" is literally a question about ability, but really a polite request. "It's cold in here" can be a fact or a hint to close the window. It differs from **lexical ambiguity**, where one word has two meanings. **Correction:** GfG's second example, "I'll meet you at the bank", is lexical ambiguity (river bank or money bank), not pragmatic.

## Extra Questions

- **X1. What are the phases of NLP?** Lexical and morphological analysis (tokens, word parts), syntactic analysis (parsing, grammar), semantic analysis (meaning), discourse integration (links between sentences, like "he"), and pragmatic analysis (intent in context). See [1.3](../01-Introduction-to-NLP/03-phases-of-nlp.md).
- **X2. When should you NOT remove stop words?** When small words carry the meaning. NLTK's English list contains "not", "no" and "don't", so "not good" becomes "good" and the sentiment flips. Keep them for sentiment, question answering, translation and for Transformer models. See [3.5](../03-Text-Preprocessing/05-stop-word-removal.md).
- **X3. Porter vs Snowball vs Lancaster stemmer?** Porter is the classic rule set. Snowball (Porter2) is an improved version for many languages. Lancaster is the most aggressive. "generously" -> gener (Porter), generous (Snowball), gen (Lancaster).
- **X4. What are over-stemming and under-stemming?** Over-stemming merges words with different meanings: Porter turns "university" and "universal" into "univers", and "organization" into "organ". Under-stemming fails to merge related words: "data" and "datum" stay different.
- **X5. Why use regular expressions in NLP?** To find or remove patterns: emails, URLs, dates, numbers, hashtags, extra spaces. `re.sub(r"\d+", "", text)` removes digits. Simple tokenizers are regexes too, such as `RegexpTokenizer(r"\w+")`. See [3.1](../03-Text-Preprocessing/01-regular-expressions.md).

---

Source: [Natural Language Processing Interview Question](https://www.geeksforgeeks.org/nlp/advanced-natural-language-processing-interview-question/)

Previous: [12.4 Code Cheat Sheet: Libraries](04-code-cheat-sheet.md) | [Chapter 12 home](README.md) | Next: [12.6 Interview Questions: Representation and Embeddings](06-interview-questions-representation-and-embeddings.md)
