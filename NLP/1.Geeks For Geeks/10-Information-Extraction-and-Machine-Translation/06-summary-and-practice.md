# 10.6 Summary and Practice

## Quick summary

- **NER** finds entity spans (person, organization, location, date, money...) and labels their type. Context decides: Amazon the company vs the Amazon rainforest.
- NER is **sequence labeling** with **BIO** tags: B = beginning, I = inside, O = outside. "New York" = B-LOC I-LOC.
- NER methods: **lexicon** -> **rules** -> **machine learning** (classifiers, **CRF**) -> **deep learning** (BiLSTM, CNN, Transformers).
- NLTK: `ne_chunk(pos_tag(word_tokenize(text)))` returns a tree, and `tree2conlltags` gives BIO tags. NLTK 3.10 needs `maxent_ne_chunker_tab` and `words`.
- spaCy: `nlp(text).ents` with `ent.text`, `ent.label_`, `ent.start_char`, `ent.end_char`. Use `spacy.explain()` for label meanings and `displacy` to draw them. `en_core_web_sm` knows 18 labels.
- NER models are case-sensitive and can miss names. Add a `Span` by hand or train the model.
- **Relationship extraction** turns text into **(subject, relation, object)** triples, after NER. Types: binary, multi-class, open, cross-sentence.
- RE approaches: **patterns** (e.g. spaCy dependencies nsubj -> verb -> dobj), **supervised**, **distant supervision** (labels from a knowledge base, noisy), **joint** entity + relation models.
- **SMT**: e* = argmax P(f | e) x P(e), the **noisy-channel** model. The translation model gives faithfulness, the language model gives fluency.
- **IBM models** learn **word alignment** with EM. Model 1 = word translation only. Model 3 adds fertility.
- **Phrase-based SMT**: phrase table + **distortion** (reordering) + language model, searched by a **decoder** (beam search).
- **BLEU** = clipped n-gram precision (1 to 4 words) x **brevity penalty**, from 0 to 1.
- **NMT** with Transformers: encoder + decoder + cross-attention. MarianMT (`Helsinki-NLP/opus-mt-xx-yy`) runs with `AutoModelForSeq2SeqLM` + `generate()`. The translation pipeline was removed in transformers 5.

## Practice questions

1. Write the BIO tags for "Sundar Pichai visited New Delhi ."
   **Answer:** Sundar **B-PER**, Pichai **I-PER**, visited **O**, New **B-LOC**, Delhi **I-LOC**, . **O**. (spaCy and NLTK would call New Delhi a **GPE**.)
2. Reference: "the cat sat on the mat". Machine output: "the the the". Find the clipped 1-word precision, the brevity penalty and BLEU-1.
   **Answer:** "the" appears 3 times but only 2 times in the reference, so precision = **2/3**. Output length c = 3, reference length r = 6, so BP = exp(1 - r/c) = exp(1 - 2) = **0.368**. BLEU-1 = 0.368 x 2/3 = **0.245**.
3. Candidate A has P(f | e) = 0.2 and P(e) = 0.004. Candidate B has P(f | e) = 0.5 and P(e) = 0.001. Which does SMT pick?
   **Answer:** A = 0.2 x 0.004 = **0.0008**. B = 0.5 x 0.001 = **0.0005**. It picks **A**: B fits the words better, but A is much more fluent.
4. spaCy prints `Apple 4 9 ORG`. Why is the end 9 when "Apple" has 5 letters and starts at 4?
   **Answer:** `end_char` is the first position **after** the entity: 4 + 5 = 9. The entity covers characters 4 to 8.
5. What is the difference between the spaCy labels GPE and LOC?
   **Answer:** **GPE** = countries, cities, states (places with a government). **LOC** = other places, such as mountain ranges and bodies of water.
6. Using the spaCy dependency pattern, what triple comes from "Marie Curie discovered radium."?
   **Answer:** "Curie" is the `nsubj` and "radium" is the `dobj` of "discovered". With the subtree, the triple is **(Marie Curie, discovered, radium)**.
7. You have a big knowledge base of (company, founded by, person) facts, but no labeled sentences. Which RE approach fits, and what is its weakness?
   **Answer:** **Distant supervision**: every sentence that mentions both names becomes a training example. Weakness: **noisy labels**, because a sentence can mention both names without stating that relation.
8. True or false: IBM Model 1 uses word order to translate.
   **Answer:** **False.** Model 1 only learns word-translation probabilities and ignores order. Later models (2 to 5) and phrase-based SMT add position and reordering.
9. In phrase-based SMT, a phrase moves from position 3 to position 1. What is its distortion value?
   **Answer:** **D = -2**: it moves two places to the left. D = 0 would mean it stays in place.
10. Spot the bug in transformers 5: `pipeline("translation_en_to_fr")("Hello")`.
    **Answer:** The translation pipelines were **removed**, so this raises an error. Load a seq2seq model, such as `Helsinki-NLP/opus-mt-en-fr`, with `AutoTokenizer` + `AutoModelForSeq2SeqLM`, then call `model.generate()` and decode.

---

Source: [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/)

Previous: [10.5 Machine Translation with Transformers](05-machine-translation-with-transformers.md) | [Chapter 10 home](README.md) | Next chapter: [Chapter 11: Text Generation, Summarization and QA](../11-Text-Generation-Summarization-and-QA/README.md)
