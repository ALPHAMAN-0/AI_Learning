# 12.8 Interview Questions: Tasks and Applications

These questions check that you can turn the models into working systems: extracting facts, classifying and scoring text, translating and summarizing, answering questions, and judging the results.
Many interviews end here with "how would you build...?", so answer with steps, not only definitions.

- Core topics: NER, information extraction, sentiment and text classification, machine translation, summarization, chatbots, evaluation metrics. Advanced topics: zero-shot and in-context learning, prompting, hallucination, RAG, vector databases, agents.
- How to answer a design question: input -> preprocessing -> representation -> model -> output -> how you would evaluate it.
- All 64 questions from the GfG page: [Q1-Q10](05-interview-questions-basics-and-preprocessing.md), [Q11-Q22](06-interview-questions-representation-and-embeddings.md), [Q23-Q45](07-interview-questions-models-and-transformers.md), Q46-Q64 here.

## Information Extraction ([Chapter 10](../10-Information-Extraction-and-Machine-Translation/README.md))

- **Q46. Explain Named Entity Recognition and why it matters. (GfG 28)** **NER** finds the names of real things in text and labels them with a class: person, organization, location, date, money, percent and so on. It has two steps: spot the entity span, then classify it. It powers search, question answering, recommendations and knowledge graphs. See [10.1](../10-Information-Extraction-and-Machine-Translation/01-named-entity-recognition.md) and [10.2](../10-Information-Extraction-and-Machine-Translation/02-ner-with-spacy.md).

```python
import spacy   # python -m spacy download en_core_web_sm
nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple Inc. was founded by Steve Jobs in Cupertino.")
print([(e.text, e.label_) for e in doc.ents])
# [('Apple Inc.', 'ORG'), ('Steve Jobs', 'PERSON'), ('Cupertino', 'GPE')]
```

- spaCy labels cities and countries `GPE` (geopolitical entity) where GfG writes "Location".
- **Q47. What is information extraction? (GfG 32)** **IE** turns unstructured text into structured data that programs can use. Its parts: NER (find the entities), **relation extraction** (Steve Jobs -> founder of -> Apple Inc.) and **event extraction** (who did what, when and where). Uses: building knowledge graphs, question answering, summarizing key facts, and analytics. See [10.3](../10-Information-Extraction-and-Machine-Translation/03-relationship-extraction.md).
- **Q48. How can knowledge graphs be used in NLP? (GfG 41)** A **knowledge graph** stores entities as nodes and their relations as edges. **Entity linking** maps a mention to the right node ("Apple" the company, not the fruit). Relation extraction fills the graph or checks it. Graph facts can be mixed into embeddings, or combined with neural models (graph neural networks plus Transformers). Uses: factual QA, recommendations, semantic search, and keeping chatbots consistent.

## Classification and Sentiment ([Chapter 9](../09-Text-Classification-and-Sentiment-Analysis/README.md))

- **Q49. What are the challenges in sentiment analysis, and how can they be handled? (GfG 33)** **Sarcasm**: "Great job!" after a failure is negative; use contextual models (BERT) or a sarcasm detector. **Mixed or shifting sentiment**: "The movie was good, but the ending was disappointing"; use context-aware Transformers or aspect-based sentiment (X22). **Domain words**: "positive" in a medical report is often bad news; train or fine-tune on domain data. **Negation**: "I don't like this movie"; keep words like "not" and use negation-aware models (VADER scores "The food was not good." as negative, compound -0.34). **Imbalanced classes**: resample, weight the classes or add data. See [9.7](../09-Text-Classification-and-Sentiment-Analysis/07-sentiment-analysis-with-vader.md) and [9.8](../09-Text-Classification-and-Sentiment-Analysis/08-sentiment-analysis-with-rnn.md).
- **Q50. What are common challenges in text classification, and how are they solved? (GfG 34)** **High dimensionality**: huge sparse vocabularies; use feature selection (chi-square), TruncatedSVD (LSA) or dense embeddings (Word2Vec, BERT). **Class imbalance**: over- or under-sample, use `class_weight='balanced'` or a weighted loss, and judge with F1, not accuracy. **Noise**: typos and irrelevant text; clean and normalize. **Ambiguity**: use contextual embeddings. **Domain shift**: fine-tune on target-domain data. **Note:** GfG suggests PCA on TF-IDF; for big sparse TF-IDF matrices the usual tool is `TruncatedSVD`, which works on sparse data without centring it. See [9.1](../09-Text-Classification-and-Sentiment-Analysis/01-text-classification-with-scikit-learn.md).

## Translation, Summarization, QA and Chatbots ([Chapters 10](../10-Information-Extraction-and-Machine-Translation/README.md) and [11](../11-Text-Generation-Summarization-and-QA/README.md))

- **Q51. What are the approaches to machine translation? (GfG 43)** **Rule-based MT (RBMT)**: grammar rules and bilingual dictionaries written by experts; precise on simple sentences, but a lot of manual work and weak on idioms. **Statistical MT (SMT)**: learns word and phrase probabilities from large parallel corpora (phrase-based SMT); more flexible, but less fluent and weak on long-range order. **Neural MT (NMT)**: seq2seq with attention, now Transformers; fluent and context-aware, but needs much data and compute and can "hallucinate" words. See [10.4](../10-Information-Extraction-and-Machine-Translation/04-statistical-machine-translation.md) and [10.5](../10-Information-Extraction-and-Machine-Translation/05-machine-translation-with-transformers.md).
- **Q52. Extractive vs abstractive summarization? (GfG 44)** **Extractive** summaries pick the most important sentences and copy them unchanged (word-frequency or TF-IDF scores, TextRank, LexRank, LSA; the sumy library). They are grammatical and faithful but can read choppily. **Abstractive** summaries write new sentences (seq2seq, BART, T5, PEGASUS). They are fluent and short but can invent facts and are harder to train and evaluate. **Update:** `gensim.summarization` was removed in gensim 4.0, and transformers 5 removed the `summarization` pipeline: load a model such as `facebook/bart-large-cnn` with `AutoModelForSeq2SeqLM` and call `generate()`. See [11.1](../11-Text-Generation-Summarization-and-QA/01-summarization-with-hugging-face.md) and [11.2](../11-Text-Generation-Summarization-and-QA/02-summarization-with-sumy.md).
- **Q53. How is NLP used in recommendation systems, search engines and QA systems? (GfG 45)** **Recommendations**: embeddings of item descriptions, sentiment of reviews, topics, and understanding requests like "affordable phones for photography". **Search**: query cleaning (tokens, stems, lemmas), semantic search with embeddings (BERT, Sentence-BERT), NER on queries, re-ranking models and follow-up questions. **QA**: extractive QA (a BERT-style model marks the answer span in a passage), generative QA (a GPT-style model writes the answer), knowledge-graph QA, conversational QA and domain QA (law, medicine, finance).
- **Q54. How would you build a chatbot with NLP? (GfG 42)** 1) Preprocess the message (tokenize, normalize, fix spelling). 2) Detect the **intent** with a classifier (logistic regression, SVM or BERT), such as "book flight". 3) Extract **entities** with NER (dates, cities). 4) Manage the dialogue with rules and flows or a learned policy. 5) Respond by retrieving a stored answer, generating one (seq2seq, GPT-style), or both. 6) Add knowledge with a knowledge graph or RAG for facts. Examples: banking balance checks, support FAQs, a symptom checker with a disclaimer. The rule-based bot in [11.8](../11-Text-Generation-Summarization-and-QA/08-rule-based-chatbot.md) covers steps 2 and 5 only: regex patterns stand in for intents, and each pattern has ready-made replies.

## Evaluation

- **Q55. What are the evaluation metrics in NLP? (GfG 46)** **Classification**: accuracy, precision, recall, F1. **Translation**: BLEU (n-gram precision with a brevity penalty). **Summarization**: ROUGE (n-gram or longest-common-subsequence overlap with a reference, recall-oriented) and BERTScore (similarity of contextual embeddings). **Semantic similarity**: cosine similarity, Word Mover's Distance. **Language models**: perplexity. Formulas are in [12.3](03-formula-sheet.md) and worked examples in [12.9](09-solved-problems.md).
- **Q56. How do you evaluate LLM outputs beyond BLEU and ROUGE? (GfG 64)** Open-ended answers can be right in many different words, so n-gram overlap is a weak guide. **LLM-as-a-judge**: a strong LLM scores or compares answers against a rubric; fast and cheap, but it can favour longer, confident answers or the answer shown first. **Human preference** ratings: the gold standard, slow and costly (also the data behind RLHF and DPO, Q40). **Benchmarks**: fixed test sets for reasoning, coding, factuality and safety. **Factuality checks** against trusted sources. **Red-teaming**: attacking the model on purpose to find unsafe or biased outputs.

## Using Large Language Models

- **Q57. What are zero-shot and few-shot learning? (GfG 38)** **Zero-shot**: the model does a task with no labelled examples of it, using what it learned in pre-training. GfG's example: an English-trained sentiment model used on Hindi text (cross-lingual zero-shot). **Few-shot**: the model adapts from only a handful of labelled examples, by brief fine-tuning or by examples in the prompt (Q59).

```python
from transformers import pipeline   # transformers 5 still has this pipeline
zs = pipeline("zero-shot-classification")
print(zs("The match ended 2-1 after extra time.", candidate_labels=["sports", "politics", "finance"]))
# the labels come back sorted by score; "sports" should be first
```

- **Q58. What is cross-lingual transfer learning, and what are its challenges? (GfG 39)** Knowledge learned in a high-resource language (English) is reused for a low-resource one (Swahili), through multilingual models such as mBERT and XLM-R that place many languages in one shared vector space. It enables translation, sentiment and QA across languages with little labelled data. Challenges: different grammar and word order, few parallel corpora, domain mismatch, culture-specific idioms, and large, costly models.
- **Q59. What is in-context learning? (GfG 55)** An LLM picks up a task from the instructions and examples in its prompt, with **no weight updates**. Zero-shot = instruction only; one-shot = one example; few-shot = several examples. For example:

```text
Review: "Great battery life."         -> positive
Review: "Screen cracked in a week."   -> negative
Review: "Fast delivery, works well."  ->
```

- **Q60. Explain Chain-of-Thought, Self-Consistency, ReAct and Step-Back prompting. (GfG 56)** **Chain-of-Thought**: ask the model to reason step by step before answering ("Let's think step by step"); helps maths, logic and multi-step problems. **Self-Consistency**: sample several chain-of-thought answers and take the most common final answer. **ReAct**: mix reasoning with actions, such as a search or a code run, and read their results; used by agents and RAG. **Step-Back**: first ask for the general principle behind the question, then solve the specific case.
- **Q61. What causes hallucination in LLMs, and how can it be reduced? (GfG 57)** **Hallucination** is fluent, confident text that is false or has no source. Causes: the model is trained to predict likely tokens, not to check facts; its data has gaps and goes out of date; one early mistake grows during long generation; training text rewards a confident tone. Fixes: ground answers with RAG (Q62); Chain-of-Verification (draft, ask checking questions, revise); a lower temperature for factual tasks; ask for citations or a fixed output format; and alignment (RLHF, DPO) that punishes confident wrong answers.
- **Q62. What is Retrieval-Augmented Generation (RAG)? (GfG 40)** **RAG** joins a **retriever** and a **generator**. The retriever fetches the passages most relevant to the question from an outside source (documents, a wiki, a vector database). The generator (BART, or a GPT-style LLM) writes the answer from those passages plus its own knowledge. It reduces hallucination, brings in new or private knowledge without retraining, and can cite sources. Pipeline: chunk the documents -> embed them -> store in a vector database -> embed the question -> take the top-k closest chunks -> put them in the prompt -> generate. See [11.6](../11-Text-Generation-Summarization-and-QA/06-retrieval-augmented-generation.md).
- **Q63. What are vector databases, and how are they used in NLP? (GfG 58)** A **vector database** stores embedding vectors and quickly finds the nearest ones to a query vector (by cosine similarity or dot product), usually with approximate nearest-neighbour indexes, instead of matching exact keywords. Uses: semantic search, the retrieval step of RAG, long-term memory for chatbots and agents, and finding duplicates or clusters in large text collections.
- **Q64. What are AI agents, and how does the ReAct pattern enable tool use? (GfG 62)** An **agent** is an LLM system that plans, takes actions with tools (web search, code, APIs, databases), looks at the results and repeats until the goal is reached. The **ReAct** loop: Reason (write a thought about the next step) -> Act (call a tool) -> Observe (the tool output goes back into the context) -> repeat -> final answer. It gives the model fresh information, exact calculations and real actions, which also cuts hallucination and stale knowledge.

## Extra Questions

- **X19. What is BIO tagging?** A way to mark multi-word entities token by token: **B** = beginning of an entity, **I** = inside it, **O** = outside any entity. "Steve Jobs founded Apple" -> Steve/B-PER, Jobs/I-PER, founded/O, Apple/B-ORG. An I tag never starts an entity. spaCy exposes it as `token.ent_iob_`. Worked example in [12.9](09-solved-problems.md).
- **X20. Precision or recall: which matters more?** It depends on the cost of each mistake. A spam filter needs high **precision** (do not hide real mail). Disease screening or fraud detection needs high **recall** (do not miss a case). Use F1 when both matter.
- **X21. How does VADER score sentiment?** It uses a sentiment lexicon plus rules for capitals, "!!", "but", negation and degree words ("very"). It returns `neg`, `neu`, `pos` and a `compound` score from -1 to 1; compound >= 0.05 is positive and <= -0.05 negative. It needs no training and suits short social-media text. See [9.7](../09-Text-Classification-and-Sentiment-Analysis/07-sentiment-analysis-with-vader.md).
- **X22. What is aspect-based sentiment analysis?** Sentiment per feature instead of per text: "Great camera, poor battery" -> camera positive, battery negative.
- **X23. What are the main approaches to NER?** Lexicon-based (look names up in a list), rule-based (patterns and context), machine learning (CRF on hand-made features) and deep learning (BiLSTM-CRF, BERT token classification). See [10.1](../10-Information-Extraction-and-Machine-Translation/01-named-entity-recognition.md).
- **X24. What is the core equation of statistical MT?** For a foreign (source) sentence f, pick the English (target) sentence e* = argmax over e of P(f | e) x P(e) (the noisy-channel model). P(f | e) is the **translation model** (faithful?) and P(e) the **language model** (fluent?). See [10.4](../10-Information-Extraction-and-Machine-Translation/04-statistical-machine-translation.md).

---

Source: [Natural Language Processing Interview Question](https://www.geeksforgeeks.org/nlp/advanced-natural-language-processing-interview-question/)

Previous: [12.7 Interview Questions: Models and Transformers](07-interview-questions-models-and-transformers.md) | [Chapter 12 home](README.md) | Next: [12.9 Solved Problems](09-solved-problems.md)
