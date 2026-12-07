# 8.8 Transfer Learning and Fine-Tuning

> **In one line:** **Transfer learning** reuses what a pre-trained model already knows for a new, related task, and **fine-tuning** is the step that trains it a little more on a small labeled dataset for that task.

## Simple idea

Someone who drives a car can learn to drive a truck in days, not months. Steering, traffic rules and road sense carry over. They only learn the new parts: the size, the mirrors, the gears.

## Key points

- Needs much less labeled data and time than training from scratch, and works well even on domain-specific tasks (GfG).
- Common uses: sentiment analysis, text classification, NER, question answering.
- Steps: load the pre-trained model and **its own tokenizer** -> add a task **head** (for example a classification layer with `num_labels=2`) -> tokenize the data (padding, truncation, `max_length`) -> train for a few epochs -> evaluate -> save.
- Use a **small learning rate** (GfG uses 2e-5, about 1e-5 to 5e-5 is common) and few epochs (2 to 4). A large rate can wipe out what the model learned (**catastrophic forgetting**).
- The optimizer is usually **AdamW**. GfG writes the PyTorch loop by hand: `zero_grad()`, a forward pass with `labels` (the model returns the loss), `backward()`, `step()`. `Trainer` runs the same loop for you.

## Feature extraction vs full fine-tuning

| | Feature extraction | Full fine-tuning |
|---|---|---|
| What trains | Only the new head. The pre-trained body is **frozen** | All layers |
| Data needed | Very little | More |
| Compute | Low | High (a GPU helps) |
| Accuracy | Good | Usually the best |
| Risk | Too weak if your text is very different | Overfitting or forgetting if the rate is too high |

A middle path: freeze the lower layers and train only the top layers and the head. GfG's translation example (10.5) does this.

## Code: freeze the pre-trained body

```python
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert/distilbert-base-uncased", num_labels=2)

for param in model.base_model.parameters():   # the pre-trained DistilBERT body
    param.requires_grad = False               # frozen: only the new head learns
```

## Code: fine-tune with Trainer (outline)

```python
# pip install "transformers[torch]" datasets   (the [torch] extra adds accelerate, needed by Trainer)
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

name = "distilbert/distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)

data = load_dataset("stanfordnlp/imdb")                     # "text" and "label" columns
data = data.map(lambda b: tokenizer(b["text"], truncation=True), batched=True)

args = TrainingArguments(output_dir="results", learning_rate=2e-5, num_train_epochs=3,
                         per_device_train_batch_size=16, eval_strategy="epoch", weight_decay=0.01)
trainer = Trainer(model=model, args=args, train_dataset=data["train"],
                  eval_dataset=data["test"], processing_class=tokenizer)  # pads each batch
trainer.train()
print(trainer.evaluate())          # eval loss and other numbers on the test set
```

Save the result with `model.save_pretrained("my-model")` and `tokenizer.save_pretrained("my-model")`, then load it again with `from_pretrained("my-model")`. (GfG saves the weights with `torch.save(model.state_dict(), ...)`, which also works.)

**Update:** In older tutorials you will see `TrainingArguments(evaluation_strategy=...)`, now `eval_strategy=...`, and `Trainer(tokenizer=...)`, now `processing_class=...`. `from transformers import AdamW` is also gone: use `torch.optim.AdamW`, as GfG does. GfG's DistilBERT code already uses the new names.

## Fine-tune or just prompt?

| Prompt a big model (zero/few-shot, 8.5) | Fine-tune a model |
|---|---|
| Few or no labeled examples | Hundreds or thousands of labeled examples |
| Quick test or a general task | Fixed labels and a fixed output format |
| A large model is available to call | You need a small, fast, cheap model, or must run offline |
| Everyday language | Special vocabulary (medical, legal) |

## Remember for exams

- Feature extraction = freeze the body, train only the head. Full fine-tuning = train all layers.
- Freeze a layer by setting `requires_grad = False` on its parameters.
- Small learning rate and few epochs, so the pre-trained knowledge is not destroyed.

---

Source: [Transfer Learning with Fine-Tuning in NLP](https://www.geeksforgeeks.org/nlp/transfer-learning-and-fine-tuning-in-nlp/)

Previous: [8.7 T5 (Text-to-Text Transfer Transformer)](07-t5.md) | [Chapter 8 home](README.md) | Next: [8.9 Summary and Practice](09-summary-and-practice.md)
