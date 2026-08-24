# Real-Time Text Extraction

A computer vision system that detects and reads text from static images and live webcam
streams, using an OpenCV preprocessing pipeline feeding the Tesseract OCR engine.

Words are returned with per-word bounding boxes and confidence scores, drawn back onto the
frame in real time. Multiple scripts (Latin, Devanagari, Gujarati) can be recognized in a
single pass.

---

## Features

- **Live webcam OCR** with an annotated preview and running FPS counter
- **Single-image mode** that prints every detected word with its confidence and writes an
  annotated copy to disk
- **Word-level bounding boxes** via Tesseract's `image_to_data`, rather than a flat text dump
- **Text-region proposals** from contour detection, used as a coarse second signal alongside OCR
- **Confidence filtering** — results below a configurable threshold are discarded
- **Multilingual** — any combination of installed Tesseract language packs, e.g. `eng+hin+guj`
- **Frame skipping** — OCR runs every Nth frame while the display loop stays at full rate,
  keeping the preview responsive


---

## Requirements

- Python 3.7+
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed as a **separate
  system binary** (it is not a pip package)
- A webcam, for live mode

Python packages:

```
opencv-python>=4.5.0
pytesseract>=0.3.8
```

### Installing Tesseract

**Windows** — install the [UB Mannheim build](https://github.com/UB-Mannheim/tesseract/wiki).
The default install path `C:\Program Files\Tesseract-OCR\tesseract.exe` is picked up
automatically by this script.

**macOS** — `brew install tesseract`

**Linux (Debian/Ubuntu)** — `sudo apt install tesseract-ocr`

On macOS and Linux the binary is normally on `PATH`, so no configuration is needed. If your
install lives somewhere unusual, point at it with an environment variable:

```bash
export TESSERACT_CMD=/your/path/to/tesseract     # macOS / Linux
set TESSERACT_CMD=C:\your\path\to\tesseract.exe  # Windows
```

### Extra language packs

English ships with Tesseract. Additional scripts need their trained data files:

- **Windows** — tick the languages you want in the installer, or drop the `.traineddata`
  file into `C:\Program Files\Tesseract-OCR\tessdata\`
- **macOS** — `brew install tesseract-lang`
- **Linux** — `sudo apt install tesseract-ocr-hin tesseract-ocr-guj`

---

## Installation

```bash
git clone https://github.com/<your-username>/realtime-text-extraction.git
cd realtime-text-extraction

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

---

## Usage

```bash
# Live webcam
python realtime.py

# Single image
python realtime.py --image sample.jpg

# Run OCR every 5th frame instead of every 3rd
python realtime.py --every 5

# Use a second camera
python realtime.py --camera 1

# Recognize English, Hindi and Gujarati together
python realtime.py --lang eng+hin+guj
```

### Arguments

| Flag | Default | Description |
| --- | --- | --- |
| `--image` | — | Path to a static image. Omit for webcam mode. |
| `--camera` | `0` | Camera index. |
| `--every` | `3` | Run OCR every Nth frame. Higher = faster preview, staler text. |
| `--lang` | `eng` | Tesseract language codes joined by `+`. |

### Live controls

| Key | Action |
| --- | --- |
| `q` | Quit |
| `s` | Save the current annotated frame as `capture_<timestamp>.png` |

In image mode the annotated result is written to `output.png` in the working directory.

---

## How it works

**1. Preprocessing** (`preprocess`)
Frames are converted to grayscale, then denoised with a median blur — chosen over a Gaussian
because it clears salt-and-pepper sensor noise without softening character edges. Otsu's
method then picks a binarization threshold automatically, which holds up better than a fixed
value as lighting changes.

**2. Region detection** (`find_text_regions`)
The binary image is dilated with a wide horizontal kernel (18×5), merging adjacent characters
into contiguous blobs so each contour approximates a word or line rather than a single glyph.
Contours are filtered by area and by aspect ratio — text blocks are wider than they are tall,
which discards most edges and specks.

**3. Recognition** (`recognize`)
Tesseract's `image_to_data` returns word-level geometry and confidence. Empty strings and
low-confidence results are dropped before anything reaches the display.

**4. Annotation** (`annotate`)
Candidate regions are outlined in gray, recognized words in green with the decoded text
overlaid above each box.

### Tunable constants

Defined at the top of `realtime.py`:

| Constant | Default | Effect |
| --- | --- | --- |
| `MIN_CONFIDENCE` | `60` | Lower it to keep marginal detections; raise it to cut noise. |
| `MIN_REGION_AREA` | `300` | Minimum contour area in px² to be considered a text region. |

---

## Project structure

```
realtime-text-extraction/
├── realtime.py         # Entire pipeline: preprocessing, detection, OCR, display
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Notes and limitations

- Works best on reasonably flat, well-lit, roughly horizontal text. Heavily skewed or curved
  text is not deskewed before OCR.
- OCR is the bottleneck in the pipeline. If the preview feels sluggish, raise `--every`
  before anything else.
- Region proposals and OCR results are independent — the gray boxes are a visual aid, not a
  filter applied to Tesseract's input.
- Adding many languages to `--lang` slows each OCR pass; list only what you need.

---

## License

MIT — see `LICENSE`.
