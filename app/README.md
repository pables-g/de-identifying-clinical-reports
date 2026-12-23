---
title: De-identify Spanish clinical reports
emoji: 🩺
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
short_description: Masks personal data in Spanish clinical reports
models:
  - HF_USER/roberta-meddocan-deid
---

# De-identify Spanish clinical reports

Paste a Spanish clinical report: a fine-tuned clinical RoBERTa finds the personal data and masks it, with tags (`[NOMBRE]`) or with consistent made-up values.

**Do not paste real patient data.** This is a public demo of a portfolio project, not a tool for clinical use. No model catches everything, so a person has to review the output.

- Model: [`HF_USER/roberta-meddocan-deid`](https://huggingface.co/HF_USER/roberta-meddocan-deid)
- Code and evaluation: [pables-g/de-identifying-clinical-reports](https://github.com/pables-g/de-identifying-clinical-reports)

The Space runs on ZeroGPU: each visitor has a small daily GPU allowance, larger when signed in to Hugging Face.
