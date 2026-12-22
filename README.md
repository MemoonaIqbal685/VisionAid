# Vision Aid

**AI-Based Low-Cost Vision Assistant for Visually Impaired Individuals**

Final Year Project, BS Computer Science, The University of Faisalabad (2026–2027)

| | |
|---|---|
| **Team** | Hamna Hafeez (2023-BSCS-370), Memoona Iqbal (2023-BSCS-162) |
| **Supervisor** | Ms. Khadija Nadeem |

## About

Vision Aid is a wearable, offline assistant for visually impaired people. A single chest-mounted wide-angle camera on a Raspberry Pi 4 watches the path ahead. The frame is split into two zones: the upper zone is checked for obstacles and the lower zone for ground hazards such as potholes and stairs. The device estimates how far away each item is and speaks short alerts through an earphone. When the user presses a button, it reads the value of a Pakistani banknote aloud.

## Modules

| Module | Model | Status |
|---|---|---|
| Obstacle detection (upper zone) | YOLOv8n | Planned (Increment 2) |
| Ground-hazard detection (lower zone) | YOLOv8n | Planned (Increment 3) |
| **Currency recognition** | **MobileNetV2 CNN (transfer learning)** | **Trained: 99.8% test accuracy** |
| Distance estimation | Calibrated weighted box + MiDaS | Planned (Increment 5) |
| Speech alerts | pyttsx3 (offline) | Planned (Increment 6) |

## Currency recognition results

- **Dataset:** [pakistani currency note data](https://universe.roboflow.com/ucp-xi9nf/pakistani-currency-note-data) by UCP on Roboflow Universe (v1, CC BY 4.0). 3,565 images of seven notes (Rs 10, 20, 50, 100, 500, 1,000, 5,000); the Rs 75 commemorative note was left out.
- **Split:** 70 / 15 / 15, grouped so that copies of one photo never appear in more than one split.
- **Model:** MobileNetV2 pretrained on ImageNet, head trained for 5 epochs, then fine-tuned for 15 epochs.
- **Test set (542 images):** accuracy 99.8%, macro precision / recall / F1 0.998. One Rs 500 note was classified as Rs 1,000.
- **Export:** ONNX (about 8.5 MB) for ONNX Runtime on the Raspberry Pi CPU.

## Repository layout

```
vision-aid/
├── app/                          Gradio web app (deployed to Hugging Face Spaces)
├── tests/                        CI tests run by GitHub Actions
├── .github/workflows/deploy.yml  CI/CD pipeline
├── currency/                     currency recognition module
│   ├── Vision_Aid_Currency_CNN.ipynb   training notebook (Google Colab, T4 GPU)
│   ├── vision_aid_currency.py          offline app: camera + ONNX Runtime + pyttsx3
│   └── requirements.txt
├── obstacle-detection/           Increment 2
├── hazard-detection/             Increment 3
├── results/currency/             confusion matrix and training curves
└── docs/diagrams/                SRS and SDS diagrams (SDLC, WBS, architecture, UML, DFD)
```

## Running the currency module

**Train:** open `currency/Vision_Aid_Currency_CNN.ipynb` in Google Colab, choose *Runtime → Change runtime type → T4 GPU*, and run the cells in order.

**Run offline** (laptop or Raspberry Pi), with `currency_cnn.onnx` and `currency_labels.json` from the notebook placed in `currency/`:

```bash
cd currency
pip install -r requirements.txt
python vision_aid_currency.py               # press SPACE to read a note, Q to quit
python vision_aid_currency.py --image note.jpg
python vision_aid_currency.py --gpio 17 --no-window   # Raspberry Pi with a push button
```

On Raspberry Pi OS, install the speech engine first: `sudo apt install espeak-ng`.

## Data and credits

The datasets are not stored in this repository. Download them from Roboflow Universe using the links above. Currency dataset: "pakistani currency note data", UCP, Roboflow Universe, CC BY 4.0.
