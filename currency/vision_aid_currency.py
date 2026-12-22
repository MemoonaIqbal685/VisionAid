"""
Vision Aid - offline currency recognition with voice output.

Runs fully offline: ONNX Runtime for the CNN, OpenCV for the camera,
pyttsx3 for speech. Works on Windows/Linux laptops and on Raspberry Pi 4.

Files needed in the same folder as this script (download them from Colab, cell 7):
    currency_cnn.onnx
    currency_labels.json

Usage:
    python vision_aid_currency.py                 # laptop webcam, press SPACE to read a note
    python vision_aid_currency.py --camera 1      # use another camera (e.g. phone via DroidCam/Iriun)
    python vision_aid_currency.py --image note.jpg   # test one photo, no camera needed
    python vision_aid_currency.py --gpio 17 --no-window   # Raspberry Pi: push button on GPIO 17

Keys in the preview window:  SPACE = read note,  Q or ESC = quit
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

THRESHOLD = 0.8          # below this the device says "not recognised" (SRS rule)
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- speech
class Speaker:
    """Offline text-to-speech with pyttsx3. Falls back to printing if no voice engine is found."""

    def __init__(self, rate=150, volume=1.0):
        self.engine = None
        try:
            import pyttsx3
            self.engine = pyttsx3.init()
            self.engine.setProperty("rate", rate)
            self.engine.setProperty("volume", volume)
        except Exception as e:  # e.g. eSpeak missing on Linux
            print(f"[speech] pyttsx3 not available ({e}). Text will only be printed.")
            print("[speech] On Raspberry Pi / Linux run:  sudo apt install espeak-ng")

    def say(self, text):
        print(f"[speak] {text}")
        if self.engine:
            self.engine.say(text)
            self.engine.runAndWait()


# ---------------------------------------------------------------- model
class CurrencyClassifier:
    def __init__(self, model_path, labels_path):
        meta = json.load(open(labels_path))
        self.classes = meta["classes"]
        self.size = int(meta["img_size"])
        self.mean = np.array(meta["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(meta["std"], dtype=np.float32).reshape(3, 1, 1)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4          # Raspberry Pi 4 has 4 cores
        self.sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def _prep(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        x = rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
        x = (x - self.mean) / self.std
        return x[None]

    def _probs(self, bgr):
        z = self.sess.run(None, {self.input_name: self._prep(bgr)})[0][0]
        p = np.exp(z - z.max())
        return p / p.sum()

    def classify(self, bgr):
        """Returns (label, confidence, ms). Checks the mirrored image too, because webcams often mirror."""
        t = time.time()
        p = max(self._probs(bgr), self._probs(cv2.flip(bgr, 1)), key=lambda q: q.max())
        i = int(p.argmax())
        return self.classes[i], float(p[i]), (time.time() - t) * 1000


def message(label, conf):
    if conf < THRESHOLD:
        return "Note not recognised. Please try again."
    return f"{label} rupees"


# ---------------------------------------------------------------- modes
def run_image(clf, spk, path):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not read image: {path}")
    label, conf, ms = clf.classify(img)
    print(f"{os.path.basename(path)} -> Rs {label}  (confidence {conf:.2f}, {ms:.0f} ms)")
    spk.say(message(label, conf))


def open_camera(index):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def read_note(cap, clf, spk):
    for _ in range(3):                 # drop old buffered frames so we classify the current view
        cap.grab()
    ok, frame = cap.read()
    if not ok:
        spk.say("Camera error.")
        return None
    label, conf, ms = clf.classify(frame)
    print(f"Rs {label}  confidence {conf:.2f}  ({ms:.0f} ms)")
    spk.say(message(label, conf))
    return f"Rs {label} ({conf:.2f})" if conf >= THRESHOLD else "Not recognised"


def run_camera(clf, spk, index, gpio_pin, show_window):
    cap = open_camera(index)
    if cap is None:
        spk.say("Camera not found.")
        sys.exit(f"Camera {index} could not be opened. Try --camera 1 or check the cable.")

    button = None
    if gpio_pin is not None:
        try:
            from gpiozero import Button
            button = Button(gpio_pin, bounce_time=0.1)
            print(f"Push button ready on GPIO {gpio_pin}.")
        except Exception as e:
            print(f"[gpio] Button not available ({e}). Use the SPACE key instead.")

    spk.say("System ready. Press the button to read a note.")
    last = "Press SPACE to read a note"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue

            pressed = False
            if button is not None and button.is_pressed:
                pressed = True
                while button.is_pressed:      # wait for release so one press = one reading
                    time.sleep(0.02)

            if show_window:
                view = frame.copy()
                cv2.putText(view, last, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
                cv2.putText(view, "SPACE: read note   Q: quit", (10, view.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                cv2.imshow("Vision Aid - Currency", view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    pressed = True
            else:
                time.sleep(0.03)

            if pressed:
                result = read_note(cap, clf, spk)
                if result:
                    last = result
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if show_window:
            cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Vision Aid offline currency recognition")
    ap.add_argument("--model", default=os.path.join(HERE, "currency_cnn.onnx"))
    ap.add_argument("--labels", default=os.path.join(HERE, "currency_labels.json"))
    ap.add_argument("--image", help="classify one image file instead of using the camera")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--gpio", type=int, help="GPIO pin of the push button (Raspberry Pi), e.g. 17")
    ap.add_argument("--no-window", action="store_true", help="no preview window (headless Pi)")
    ap.add_argument("--rate", type=int, default=150, help="speech speed (words per minute)")
    a = ap.parse_args()

    for f in (a.model, a.labels):
        if not os.path.exists(f):
            sys.exit(f"Missing file: {f}\nPut currency_cnn.onnx and currency_labels.json next to this script.")

    clf = CurrencyClassifier(a.model, a.labels)
    spk = Speaker(rate=a.rate)

    if a.image:
        run_image(clf, spk, a.image)
    else:
        run_camera(clf, spk, a.camera, a.gpio, show_window=not a.no_window)


if __name__ == "__main__":
    main()
