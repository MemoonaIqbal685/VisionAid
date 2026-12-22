"""
Vision Aid - Currency Recognition web app (Gradio).
Deployed automatically to Hugging Face Spaces by GitHub Actions.

Needs in the same folder: currency_cnn.onnx, currency_labels.json
"""
import json
import os
import tempfile

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = 0.8   # below this the app says "not recognised" (same rule as the SRS)

URDU = {"10": "دس روپے", "20": "بیس روپے", "50": "پچاس روپے", "100": "سو روپے",
        "500": "پانچ سو روپے", "1000": "ایک ہزار روپے", "5000": "پانچ ہزار روپے"}
NOT_FOUND = {"en": "Note not recognised, please try again",
             "ur": "نوٹ پہچانا نہیں گیا، دوبارہ کوشش کریں"}

META = json.load(open(os.path.join(HERE, "currency_labels.json")))
CLASSES = META["classes"]
SIZE = int(META["img_size"])
MEAN = np.array(META["mean"], dtype=np.float32).reshape(3, 1, 1)
STD = np.array(META["std"], dtype=np.float32).reshape(3, 1, 1)
SESSION = ort.InferenceSession(os.path.join(HERE, "currency_cnn.onnx"),
                               providers=["CPUExecutionProvider"])
INPUT = SESSION.get_inputs()[0].name


def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((x - MEAN) / STD)[None]


def probabilities(img: Image.Image) -> np.ndarray:
    z = SESSION.run(None, {INPUT: preprocess(img)})[0][0]
    p = np.exp(z - z.max())
    return p / p.sum()


def classify(img: Image.Image):
    """Returns (note, confidence). Also checks the mirrored image, because webcams often mirror."""
    p = max(probabilities(img), probabilities(ImageOps.mirror(img)), key=lambda q: q.max())
    i = int(p.argmax())
    return CLASSES[i], float(p[i])


def message(note: str, conf: float, lang: str) -> str:
    if conf < THRESHOLD:
        return NOT_FOUND[lang]
    return URDU[note] if lang == "ur" else f"{note} rupees"


def speak(text: str, lang: str):
    """Online speech with gTTS for the web demo. The final device uses offline pyttsx3."""
    try:
        from gtts import gTTS
        path = os.path.join(tempfile.gettempdir(), "vision_aid_say.mp3")
        gTTS(text, lang=lang).save(path)
        return path
    except Exception as e:
        print("Speech failed:", e)
        return None


def predict(image, language):
    if image is None:
        return "Please take a photo of a note first.", None
    lang = "ur" if language == "Urdu" else "en"
    note, conf = classify(Image.fromarray(image))
    text = message(note, conf, lang)
    shown = f"Rs {note}  (confidence {conf:.2f})" if conf >= THRESHOLD else f"{NOT_FOUND['en']}  (confidence {conf:.2f})"
    return shown, speak(text, lang)


def build_ui():
    import gradio as gr
    return gr.Interface(
        fn=predict,
        inputs=[gr.Image(sources=["upload", "webcam"], type="numpy", label="Photo of the note"),
                gr.Radio(["Urdu", "English"], value="Urdu", label="Voice language")],
        outputs=[gr.Textbox(label="Result"), gr.Audio(autoplay=True, label="Voice")],
        title="Vision Aid: Currency Recognition",
        description="Take a photo of a Pakistani banknote and press Submit. "
                    "The app speaks the value. Model: MobileNetV2 CNN (99.8% test accuracy).",
    )


if __name__ == "__main__":
    build_ui().launch()
