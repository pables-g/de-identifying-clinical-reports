---
language: es
license: apache-2.0
library_name: transformers
pipeline_tag: token-classification
base_model: PlanTL-GOB-ES/roberta-base-biomedical-clinical-es
datasets:
  - bigbio/meddocan
tags:
  - de-identification
  - anonymization
  - clinical
  - medical
  - ner
---

# RoBERTa for de-identifying Spanish clinical reports

[`roberta-base-biomedical-clinical-es`](https://huggingface.co/PlanTL-GOB-ES/roberta-base-biomedical-clinical-es) fine-tuned on MEDDOCAN to find 22 types of personal data in Spanish clinical text: names, ages, dates, addresses, ID numbers, contact details, hospitals and others.

It was trained and chosen to **leave as little personal data uncovered as possible**, not to maximise F1.

- **Demo:** [HF_USER/deidentify-spanish-clinical-reports](https://huggingface.co/spaces/HF_USER/deidentify-spanish-clinical-reports)
- **Code, and comparison with a CRF and a local LLM:** [pables-g/de-identifying-clinical-reports](https://github.com/pables-g/de-identifying-clinical-reports)

## Results

MEDDOCAN test set: 250 reports, 5,661 entities. An entity counts as leaked if any of its letters or digits is left uncovered, whatever type the model gave it. Over-masking is the share of ordinary letters and digits that get masked.

| Setting | Leaked entities [95 % interval] | Reports with no leak | Over-masking | Strict F1 |
|---|---:|---:|---:|---:|
| Default (most probable tag) | 1.22 % [0.69, 1.96] | 84.0 % | 0.10 % | 0.955 |
| **High recall** (threshold on P(O)) | **0.11 % [0.03, 0.20]** | **97.6 %** | 1.07 % | 0.826 |

In the high-recall setting, a word is left unmasked only if the probability of the `O` tag reaches a threshold. The threshold was chosen on dev, as the one that leaks least while masking at most 1 % of the ordinary text. It is saved in `operating_point.json`.

## How to use it

The model expects words split as in training, and long reports cut into overlapping windows. The code in the repository does both:

```python
import json
from huggingface_hub import hf_hub_download
from transformers import AutoModelForTokenClassification, AutoTokenizer

# From a clone of github.com/pables-g/de-identifying-clinical-reports
from src.anonymize import deidentify
from src.brat import Document
from src.roberta import encode_docs, predict_window_probs, spans_from_probs, word_probs

name = "HF_USER/roberta-meddocan-deid"
tokenizer = AutoTokenizer.from_pretrained(name, add_prefix_space=True)
model = AutoModelForTokenClassification.from_pretrained(name).eval()
labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
with open(hf_hub_download(name, "operating_point.json")) as f:
    threshold = json.load(f)["min_o_prob"]

text = "Paciente: Lucía Ferrán, 57 años, ingresada el 22/05/2018."
docs = [Document("report", text)]
enc = encode_docs(docs, tokenizer)
probs = word_probs(enc, predict_window_probs(model, enc, tokenizer))
spans = spans_from_probs(docs, enc, probs, labels, min_o_prob=threshold)["report"]
print(deidentify(text, spans))
```

A plain `pipeline("token-classification")` splits words differently, does not window long reports and does not apply the threshold, so the results above do not hold for it.

## Training

- **Data:** MEDDOCAN, 500 reports for training and 250 for choosing the epoch and the threshold. The 250 test reports were scored once, at the end.
- **Input:** windows of 512 tokens that overlap by 128. The label goes on the first subword of each word.
- **Recipe:** learning rate 5e-5, batch of 16 windows, 10 % warm-up, weight decay 0.01, 10 epochs, seed 42. Epoch 7 was kept, the one with the lowest leak rate on dev.
- **Cost:** about 7 minutes on a T4. Inference takes 16 ms per report on the same GPU.

## Limitations

- **Not for unsupervised use.** It does not catch everything, so a person has to review the output.
- **Synthetic personal data on published case reports**, not real hospital records. Much of the data sits in a tidy header, so expect worse results on real notes until tested.
- **Rare types are weak.** In the default setting it never predicts professions, fax numbers, health centres or the "other" type. The type `ID_EMPLEO_PERSONAL_SANITARIO` had no training examples.
- **In the high-recall setting, types and boundaries are less reliable:** it is meant for masking, not for extracting information.
- It was trained once, so the intervals do not cover the randomness of training.

## Credits

- **Corpus** (CC BY 4.0): M. Marimon et al., *Automatic De-identification of Medical Texts in Spanish: the MEDDOCAN Track, Corpus, Guidelines, Methods and Evaluation of Results*, IberLEF@SEPLN 2019, pp. 618–638. [Zenodo](https://zenodo.org/records/4279323).
- **Base model** (Apache 2.0): `PlanTL-GOB-ES/roberta-base-biomedical-clinical-es`.
