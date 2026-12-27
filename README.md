# De-identifying Spanish clinical reports

**For de-identifying Spanish clinical reports, what pays off most: a CRF, a fine-tuned clinical RoBERTa, or a local LLM?**

**[Try the demo](https://huggingface.co/spaces/pables/deidentify-spanish-clinical-reports)** · **[Get the model](https://huggingface.co/pables/roberta-meddocan-deid)**

Hospitals hold years of clinical reports that could feed research, but the reports cannot be shared while they contain names, dates, addresses or ID numbers. Masking them by hand is slow, so the job calls for a model. The two ways a model can fail do not cost the same:

- a **missed entity is a leak**: personal data leaves the hospital;
- a **false alarm only masks a bit too much**: the report loses a word.

This project trains and compares three approaches on the same data, and judges them first by what they leak.

## The answer

**The fine-tuned clinical RoBERTa.** Set to favour recall, it leaks 6 of 5,661 personal data mentions (0.11 %) and leaves 97.6 % of the reports with no leak at all. It trains in about 7 minutes on a free Colab GPU and reads a report in 16 ms.

![Leaked entities against over-masking for every model on the test set](docs/test_results.png)

*Lower is safer, further left keeps more of the text. Hollow points are the high-recall settings; the dashed line is the 1 % over-masking budget.*

| Model | Setting | Leaked entities | Reports with no leak | Over-masking | Strict F1 | Time per report |
|---|---|---:|---:|---:|---:|---:|
| CRF | default | 2.83 % (160) | 68.8 % | 0.08 % | **0.962** | 19 ms (CPU) |
| CRF | high recall | 0.76 % (43) | 86.8 % | 0.94 % | 0.886 | 19 ms (CPU) |
| Clinical RoBERTa | default | 1.22 % (69) | 84.0 % | 0.10 % | 0.955 | 16 ms (T4) |
| **Clinical RoBERTa** | **high recall** | **0.11 % (6)** | **97.6 %** | 1.07 % | 0.826 | 16 ms (T4) |
| Local LLM (Qwen2.5 7B) | default | 16.9 % (959) | 6.8 % | 1.56 % | 0.804 | 23 s (T4) |
| Local LLM (Qwen2.5 7B) | high recall | 11.8 % (668) | 12.8 % | 1.79 % | 0.833 | 23 s (T4) |
| *Reference: published BSC model* | default | 0.72 % (41) | 88.8 % | 0.12 % | 0.959 | 28 ms (T4) |
| *Reference: published BSC model* | high recall | 0.21 % (12) | 97.2 % | 0.89 % | 0.785 | 28 ms (T4) |

*Test set: 250 reports, 5,661 entities. The reference is [`bsc-bio-ehr-es-meddocan`](https://huggingface.co/BSC-NLP4BIA/bsc-bio-ehr-es-meddocan), a RoBERTa fine-tuned on the same corpus by the Barcelona Supercomputing Center. Confidence intervals are in [notebook 05](notebooks/05_evaluation.ipynb).*

## What I learned

1. **The usual metric picks the wrong model.** The CRF has the best strict F1, yet with default settings it leaks more than twice as many entities as RoBERTa (160 against 69). Strict F1 rewards exact boundaries and types, which is not what protects a patient.
2. **The threshold matters as much as the model.** Moving one threshold takes RoBERTa from 69 leaks to 6, at the price of masking about 1 % of the ordinary text. The same change makes the CRF a reasonable choice where there is no GPU.
3. **The local LLM does not replace a trained model here.** It leaks over 100 times more than RoBERTa at high recall and is about 1,500 times slower. This is one 7B model with one untuned prompt, not a verdict on every LLM.
4. **What leaks matters, not only how much.** I also looked at the leaks one by one. Of RoBERTa's 69, 56 say nothing about who the person is (reagent brands, linking words such as *de*), 13 would only help combined with other data, and none identifies anyone alone. In a sample of 30 from the LLM, 28 help to identify someone.
5. **A published model is still hard to beat.** With default settings the BSC reference leaks less than my RoBERTa. At high recall there is no clear difference.

## Try it

The [demo](https://huggingface.co/spaces/pables/deidentify-spanish-clinical-reports) finds the personal data in a report, highlights it and masks it, with tags (`[NOMBRE]`) or with made-up values that stay consistent within the report. It has two invented reports to start with. **Do not paste real patient data**: it is a public demo.

It opens in the high-recall setting, so it also masks some ordinary words and may give them the wrong tag. That is the price of leaving fewer leaks, and it is easy to compare with the default setting.

The [model](https://huggingface.co/pables/roberta-meddocan-deid) is on the Hugging Face Hub, with its high-recall threshold and an example of how to use it.

## How a leak is counted

An entity leaks if **any of its letters or digits is left unmasked**, whatever type the model gave it. For the name `Ernesto` `Rivera Bueno`, annotated as two entities:

| The model masks | Strict F1 says | Leak? |
|---|---|---|
| `Ernesto Rivera Bueno` as a single entity | both entities are wrong | No, everything is covered |
| `Ernesto` and only `Rivera` | one right, one wrong | Yes, `Bueno` is visible |

*Over-masking* is the share of ordinary letters and digits that get masked by mistake.

## Method

- **Data:** [MEDDOCAN](https://zenodo.org/records/4279323), 1,000 Spanish clinical cases with synthetic personal data and 22 entity types, split into 500 / 250 / 250 for train, dev and test.
- **CRF:** hand-made features (word shape, prefixes and suffixes, the two words on each side, the name of the header field), tuned on dev.
- **RoBERTa:** [`roberta-base-biomedical-clinical-es`](https://huggingface.co/PlanTL-GOB-ES/roberta-base-biomedical-clinical-es) fine-tuned for token classification, with overlapping windows because most reports exceed its 512-token limit.
- **Local LLM:** `qwen2.5:7b-instruct` on Ollama, two examples in the prompt and answers constrained to a JSON schema. It returns text, not positions, so each fragment is searched for in the report, and the ones that cannot be found are counted.
- **Two settings per model.** For the CRF, RoBERTa and the reference, *high recall* is the probability threshold that leaks least on dev while masking at most 1 % of the ordinary text. The LLM gives no probabilities, so its high-recall setting masks every occurrence of each fragment it returns.
- **Same yardstick for all.** Every model outputs character spans, and one module, [`src/evaluate.py`](src/evaluate.py), scores them.
- **Test stays closed until the end.** The loader refuses to open it by default. Settings, thresholds and prompt were fixed on train and dev, and only notebook 05 scores test. Nothing was changed afterwards.
- **Uncertainty:** 95 % intervals from a bootstrap over reports, paired when two models are compared.

## Limitations

- **A person still has to review the output.** No model reaches zero leaks.
- **The personal data is synthetic, and the texts are published case reports**, not real hospital records. Much of the data sits in a tidy header (`Nombre:`, `NHC:`), which makes the task easier than real notes would be. Expect worse results on them until tested.
- **Rare types are weak.** With default settings RoBERTa never predicts professions, fax numbers, health centres or the "other" type: they have few or very few training examples.
- **The 1 % budget did not hold exactly.** RoBERTa's high-recall setting masks 1.07 % of the ordinary text on test.
- **Each model was trained once**, so the intervals do not cover the randomness of training.
- **The leak labels are judgement calls** from a single pass, with no second annotator, and the CRF and LLM samples are small (30 each).

## Reproduce it

Everything runs on Google Colab, with data, models and predictions stored in your Google Drive.

1. Open the notebooks in order from Colab (**File → Open notebook → GitHub**). Each one installs what it needs, and the corpus downloads itself.
2. Run them:

| Notebook | What it does | Runtime |
|---|---|---|
| [`01_data`](notebooks/01_data.ipynb) | Explores the corpus and checks the conversion to tokens | CPU |
| [`02_crf`](notebooks/02_crf.ipynb) | Trains and tunes the CRF (about 30 min) | CPU |
| [`03_roberta`](notebooks/03_roberta.ipynb) | Fine-tunes RoBERTa (about 7 min of training) | T4 GPU |
| [`04_llm`](notebooks/04_llm.ipynb) | Runs the local LLM (about 1.5 h per split) | T4 GPU |
| [`05_evaluation`](notebooks/05_evaluation.ipynb) | Scores test, compares the models and studies the leaks | T4 the first time, then CPU |
| [`06_publish`](notebooks/06_publish.ipynb) | Tries the demo and, if you choose to, publishes it with the model on Hugging Face | CPU |

3. Notebooks 02–04 are saved with `PREDICT_TEST = True`, so they also write the test predictions that notebook 05 needs. If you change a model, set it to `False` until its settings are final.

If the repository is private, add a GitHub token to Colab as a secret called `GITHUB_TOKEN`. Retraining RoBERTa on a GPU may give slightly different numbers.

```
├── src/
│   ├── brat.py         # corpus loading, tokens, BIO tags ↔ character spans
│   ├── crf.py          # features, training and decoding
│   ├── roberta.py      # windows, training and decoding
│   ├── llm.py          # prompt, JSON schema and locating the answers in the text
│   ├── reference.py    # published BSC model
│   ├── evaluate.py     # metrics, thresholds and bootstrap, shared by all models
│   ├── annotation.py   # sheet for classifying the leaks
│   └── anonymize.py    # tags and consistent made-up values
├── app/                # Gradio demo, its Space card and the model card
├── notebooks/          # 01 to 06
└── docs/               # figure used in this README
```

## Credits

- **Corpus** (CC BY 4.0): M. Marimon et al., *Automatic De-identification of Medical Texts in Spanish: the MEDDOCAN Track, Corpus, Guidelines, Methods and Evaluation of Results*, IberLEF@SEPLN 2019, pp. 618–638.
- **Models:** `roberta-base-biomedical-clinical-es` (Apache 2.0), `bsc-bio-ehr-es-meddocan` (CC BY 4.0) and Qwen2.5 7B Instruct (Apache 2.0).
