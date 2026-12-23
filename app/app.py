"""Gradio demo: find the personal data in a Spanish clinical report and mask it.

Runs on a Hugging Face Space (ZeroGPU), on any GPU, or on CPU. ``MODEL_ID`` is the
fine-tuned model, on the Hub or in a local folder.
"""

import json
import os
from pathlib import Path

try:
    import spaces  # only exists on Hugging Face; has to come before torch

    on_gpu = spaces.GPU(duration=15)
except ImportError:

    def on_gpu(fn):
        return fn


import gradio as gr
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.anonymize import TAGS, deidentify, segments
from src.brat import Document
from src.roberta import encode_docs, predict_window_probs, spans_from_probs, word_probs

MODEL_ID = os.environ["MODEL_ID"]
MAX_CHARS = 20_000

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, add_prefix_space=True)
model = AutoModelForTokenClassification.from_pretrained(MODEL_ID).eval()
model.to("cuda" if torch.cuda.is_available() else "cpu")
LABELS = [model.config.id2label[i] for i in range(model.config.num_labels)]

# The high-recall threshold chosen on dev travels with the model
point = Path(MODEL_ID) / "operating_point.json"
if not point.exists():
    point = hf_hub_download(MODEL_ID, "operating_point.json")
MIN_O_PROB = json.loads(Path(point).read_text())["min_o_prob"]

HIGH_RECALL, DEFAULT = "High recall (recommended)", "Default"
WITH_TAGS, WITH_PSEUDONYMS = "Tags", "Made-up values"

COLORS = {
    "#f4a261": ["NOMBRE_SUJETO_ASISTENCIA", "NOMBRE_PERSONAL_SANITARIO"],
    "#e9c46a": [
        "EDAD_SUJETO_ASISTENCIA", "SEXO_SUJETO_ASISTENCIA", "FAMILIARES_SUJETO_ASISTENCIA",
        "PROFESION", "OTROS_SUJETO_ASISTENCIA",
    ],
    "#8ab6f9": [
        "ID_SUJETO_ASISTENCIA", "ID_ASEGURAMIENTO", "ID_CONTACTO_ASISTENCIAL",
        "ID_TITULACION_PERSONAL_SANITARIO", "ID_EMPLEO_PERSONAL_SANITARIO",
    ],
    "#c3a6e8": ["FECHAS"],
    "#8fd3a8": ["CALLE", "TERRITORIO", "PAIS", "HOSPITAL", "CENTRO_SALUD", "INSTITUCION"],
    "#f2a7b5": ["CORREO_ELECTRONICO", "NUMERO_TELEFONO", "NUMERO_FAX"],
}
COLOR_MAP = {TAGS[label]: color for color, labels in COLORS.items() for label in labels}

# Both reports are invented
EXAMPLES = {
    "Report with a header": """Datos del paciente.
Nombre: Lucía.
Apellidos: Ferrán Ocaña.
NHC: 5830274.
NASS: 41 60283917 52.
Domicilio: Calle del Olmo, 14, 2º B.
Localidad/ Provincia: Sevilla.
CP: 41003.
Datos asistenciales.
Fecha de nacimiento: 14/03/1961.
País: España.
Edad: 57 años Sexo: M.
Fecha de Ingreso: 22/05/2018.
Médico: Andrés Villalba Montes NºCol: 41 41 30586.
Informe clínico del paciente: Mujer de 57 años, maestra jubilada, que consulta por disnea progresiva desde febrero de 2018. Como antecedentes, hipertensión arterial en tratamiento con enalapril. Su madre falleció por un infarto a los 61 años.
En la exploración destacaban edemas en ambos tobillos y una saturación basal del 91 %. La radiografía de tórax mostró cardiomegalia. Se inició tratamiento con furosemida y la Sra. Ferrán fue dada de alta el 29 de mayo, con revisión en junio de 2018.
Remitido por: Dr. Andrés Villalba Montes. Hospital Santa Aurelia. Avenida de los Tilos, 8. 41009 Sevilla. Email: avillalba@example.com""",
    "Free text, no header": """Varón de 43 años, camionero, natural de Oporto y residente en Zamora, que acude a urgencias el 3 de octubre de 2016 acompañado por su esposa por dolor abdominal de doce horas de evolución. Refiere un viaje reciente a Marruecos.
Su hermano, diagnosticado de enfermedad de Crohn, es seguido en el Hospital Virgen del Rocío. La analítica mostró 15.400 leucocitos y una PCR de 120 mg/l. La ecografía, informada por la Dra. Quiroga, confirmó una apendicitis aguda y se realizó una apendicectomía laparoscópica sin incidencias.
El Sr. Tavares fue dado de alta a las 48 horas. En la revisión de noviembre de 2016 estaba asintomático. Teléfono de contacto: 900 555 012.""",
}


@on_gpu
def report_probs(text: str):
    """Words of the report and their class probabilities, as in the evaluation."""
    enc = encode_docs([Document("report", text)], tokenizer)
    return enc, word_probs(enc, predict_window_probs(model, enc, tokenizer))


def mask_report(text: str, setting: str, style: str):
    if not text.strip():
        return [], ""
    if len(text) > MAX_CHARS:
        raise gr.Error(f"The report is too long for this demo (limit: {MAX_CHARS:,} characters).")
    enc, probs = report_probs(text)
    spans = spans_from_probs(
        [Document("report", text)], enc, probs, LABELS,
        min_o_prob=MIN_O_PROB if setting == HIGH_RECALL else None,
    )["report"]
    found = [(piece, label and TAGS.get(label, label)) for piece, label in segments(text, spans)]
    return found, deidentify(text, spans, "tags" if style == WITH_TAGS else "pseudonyms")


with gr.Blocks(title="De-identify Spanish clinical reports", analytics_enabled=False) as demo:
    gr.Markdown(
        "# De-identify Spanish clinical reports\n"
        "A clinical RoBERTa fine-tuned on MEDDOCAN finds the personal data in a report and masks it.\n\n"
        "**Do not paste real patient data.** This is a public demo, and its output always needs human review."
    )
    with gr.Row():
        with gr.Column():
            report = gr.Textbox(
                label="Clinical report, in Spanish", lines=16, max_lines=24,
                value=next(iter(EXAMPLES.values())),
            )
            setting = gr.Radio(
                [HIGH_RECALL, DEFAULT], value=HIGH_RECALL, label="Setting",
                info="High recall leaves fewer leaks and masks about 1 % of the ordinary text.",
            )
            style = gr.Radio(
                [WITH_TAGS, WITH_PSEUDONYMS], value=WITH_TAGS, label="Replace with",
                info="Made-up values are consistent within the report and change on every run. "
                     "Words masked by mistake are also replaced, so tags are safer to review.",
            )
            button = gr.Button("Mask the report", variant="primary")
        with gr.Column():
            found = gr.HighlightedText(label="Personal data found", color_map=COLOR_MAP)
            result = gr.Textbox(label="De-identified report", lines=12, max_lines=24, buttons=["copy"])
    gr.Examples(
        [[text] for text in EXAMPLES.values()], inputs=[report], example_labels=list(EXAMPLES),
        label="Invented examples",
    )
    gr.Markdown(
        "On the 250 test reports, the high-recall setting left 0.11 % of the personal data uncovered. "
        "They have synthetic personal data and a tidy header; expect worse results on real notes. "
        "[Code and evaluation](https://github.com/pables-g/de-identifying-clinical-reports)"
    )
    button.click(mask_report, inputs=[report, setting, style], outputs=[found, result])

if __name__ == "__main__":
    demo.launch()
