# 3.10 Parsing

> **In one line:** **Parsing** checks a sequence of tokens against the rules of a **grammar** and builds a **parse tree** that shows how the tokens fit together.

## Simple idea

In school you may have diagrammed sentences: find the subject, the verb and the object, then draw how the parts connect. A compiler does the same with code. An NLP parser does it with sentences.

The GfG article for this topic comes from **compiler design** (parsers for programming languages). Its ideas (grammar, parse tree, top-down and bottom-up) carry over to NLP, as shown below.

## Key points

- A **context-free grammar (CFG)** has rules such as `S -> NP VP`. **Non-terminals** (S, NP, VP) are categories, **terminals** are the actual tokens, and S is the **start symbol**.
- In a compiler the parser does **syntax analysis**: it builds a parse tree or an **abstract syntax tree (AST)**, reports **syntax errors** and tries to recover.
- **Top-down parsing** expands rules from S down to the tokens (**leftmost derivation**). With backtracking (recursive descent tries another rule when one fails) or without it (**predictive**/**LL** parsing looks ahead one token).
- **Bottom-up parsing** **reduces** the tokens up to S (**rightmost derivation in reverse**), usually by **shift-reduce**. Types: LR, SLR(1), LALR, CLR and operator precedence.
- Recursive descent cannot handle **left recursion** such as `VP -> VP PP`: it expands VP forever (NLTK stops with a `RecursionError`).

## Top-down vs bottom-up

| | Top-down | Bottom-up |
|---|---|---|
| Builds the tree | root to leaves | leaves to root |
| Starts from | the start symbol | the input tokens |
| Derivation | leftmost | rightmost, in reverse |
| Main step | expand a non-terminal | reduce tokens to a non-terminal |
| Backtracking | possible (recursive descent) | none in standard shift-reduce |
| Examples | recursive descent, LL | shift-reduce, LR |

## In NLP: a toy grammar with NLTK

```python
import nltk

grammar = nltk.CFG.fromstring("""
S -> NP VP
NP -> Det N | Det N PP | 'I'
VP -> V NP | V NP PP
PP -> P NP
Det -> 'the' | 'a'
N -> 'dog' | 'ball' | 'man' | 'telescope'
V -> 'chased' | 'saw'
P -> 'with'
""")
for tree in nltk.RecursiveDescentParser(grammar).parse("the dog chased a ball".split()):
    print(tree)    # (S (NP (Det the) (N dog)) (VP (V chased) (NP (Det a) (N ball))))
trees = list(nltk.ChartParser(grammar).parse("I saw a man with a telescope".split()))
print(len(trees))  # 2
```

- `RecursiveDescentParser` is top-down. `nltk.ShiftReduceParser(grammar)` is bottom-up and gives the same tree here. `ChartParser` saves partial results and finds every tree.
- The telescope sentence has **2 trees**: "with a telescope" belongs to "saw" (I used the telescope) or to "man" (he had it). This is **structural ambiguity**.

## Constituency vs dependency parsing

| | Constituency parsing | Dependency parsing |
|---|---|---|
| Shows | nested phrases (NP, VP, PP) | links from each word to its **head** word |
| Based on | a phrase-structure grammar (CFG) | labelled relations (subject, object...) |
| Tool | NLTK grammar parsers | spaCy: `token.dep_`, `token.head` |

```python
import spacy
nlp = spacy.load("en_core_web_sm")
for token in nlp("I saw a man with a telescope."):
    print(token.text, token.dep_, token.head.text)
```

```text
I nsubj saw
saw ROOT saw
a det man
man dobj saw
with prep man
a det telescope
telescope pobj with
. punct saw
```

"saw" is the **ROOT**. "I" is its subject (`nsubj`) and "man" its direct object (`dobj`). The model picked one reading: "with" hangs from "man". `spacy.explain("dobj")` returns "direct object".

## Remember for exams

- Top-down: start symbol to tokens, leftmost derivation, recursive descent and LL. Bottom-up: tokens to start symbol, rightmost derivation in reverse, shift-reduce and LR.
- Recursive descent fails on left-recursive rules.
- Constituency trees group words into phrases. Dependency trees link each word to its head.

---

Source: [Introduction to Parsers](https://www.geeksforgeeks.org/compiler-design/introduction-to-parsing/)

Previous: [3.9 Part-of-Speech (POS) Tagging](09-pos-tagging.md) | [Chapter 3 home](README.md) | Next: [3.11 Summary and Practice](11-summary-and-practice.md)
