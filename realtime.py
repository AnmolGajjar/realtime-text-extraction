# -*- coding: utf-8 -*-
"""
Real-Time Computer Vision Text Recognition System
-------------------------------------------------
Extracts and localizes text from static images and live video streams
using an OpenCV preprocessing pipeline and the Tesseract OCR engine.

Usage:
    python realtime.py                     # live webcam
    python realtime.py --image sample.jpg  # single image
    python realtime.py --every 5           # run OCR every 5th frame
"""

import argparse
import os
import time

import cv2
import pytesseract
from pytesseract import Output

# Tesseract binary location. On macOS/Linux the binary is normally on PATH,
# so this is only applied when the path actually exists.
TESSERACT_CMD = os.environ.get(
    "TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
if os.path.exists(TESSERACT_CMD):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

MIN_CONFIDENCE = 60      # discard Tesseract results below this confidence
MIN_REGION_AREA = 300    # ignore contour regions smaller than this (px^2)


def preprocess(image):
    """Grayscale -> noise reduction -> binarization.

    Returns the binary image that both the OCR engine and the contour
    detector operate on.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Noise reduction: median blur clears salt-and-pepper sensor noise
    # without softening character edges the way a Gaussian would.
    denoised = cv2.medianBlur(gray, 3)

    # Otsu's method picks the threshold automatically, which holds up
    # better than a fixed value across changing lighting conditions.
    _, binary = cv2.threshold(
        denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary


def find_text_regions(binary):
    """Locate candidate text blocks via contour detection.

    Dilating with a wide horizontal kernel merges neighbouring characters
    into contiguous blobs, so each contour approximates a line or word
    rather than a single glyph.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (18, 5))
    dilated = cv2.dilate(cv2.bitwise_not(binary), kernel, iterations=1)

    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    regions = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h < MIN_REGION_AREA:
            continue
        # Text blocks are wider than they are tall; this drops most
        # non-text artefacts such as edges and specks.
        if w / float(h) < 1.2:
            continue
        regions.append((x, y, w, h))
    return regions


def recognize(binary, lang="eng"):
    """Run OCR and return per-word text with bounding boxes.

    image_to_data gives word-level geometry and confidence, unlike
    image_to_string which returns a flat blob of text.

    `lang` accepts Tesseract language codes joined by '+', e.g.
    'eng+hin+guj' to recognize Latin, Devanagari and Gujarati scripts
    in a single pass. Each code requires its trained data file.
    """
    data = pytesseract.image_to_data(binary, output_type=Output.DICT, lang=lang)

    words = []
    for i in range(len(data["text"])):
        text = data["text"][i].strip()
        if not text:
            continue
        try:
            confidence = float(data["conf"][i])
        except (ValueError, TypeError):
            continue
        if confidence < MIN_CONFIDENCE:
            continue
        words.append(
            {
                "text": text,
                "confidence": confidence,
                "box": (
                    data["left"][i],
                    data["top"][i],
                    data["width"][i],
                    data["height"][i],
                ),
            }
        )
    return words


def annotate(frame, words, regions=None):
    """Draw detected regions and recognized words onto the frame."""
    if regions:
        for (x, y, w, h) in regions:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (200, 200, 200), 1)

    for word in words:
        x, y, w, h = word["box"]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            word["text"],
            (x, max(y - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return frame


def process_image(path, lang="eng"):
    image = cv2.imread(path)
    if image is None:
        raise SystemExit(f"Could not read image: {path}")

    binary = preprocess(image)
    regions = find_text_regions(binary)
    words = recognize(binary, lang)

    print(f"Detected {len(words)} words across {len(regions)} regions:\n")
    for word in words:
        print(f"  {word['text']:<25} conf={word['confidence']:.0f}")

    annotated = annotate(image.copy(), words, regions)
    out_path = "output.png"
    cv2.imwrite(out_path, annotated)
    print(f"\nAnnotated result written to {out_path}")

    cv2.imshow("Text Recognition", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_video(source=0, ocr_interval=3, lang="eng"):
    """Live capture loop.

    OCR is the bottleneck in this pipeline, so it runs every Nth frame
    while the display loop continues at full rate, reusing the most
    recent detections in between. This keeps the preview responsive.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit("Could not open video source.")

    frame_count = 0
    words, regions = [], []
    last_output = ""
    fps_clock = time.time()
    fps = 0.0

    print("Running. Press 'q' to quit, 's' to save the current frame.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: unable to capture frame.")
            break

        if frame_count % ocr_interval == 0:
            binary = preprocess(frame)
            regions = find_text_regions(binary)
            words = recognize(binary, lang)

            current = " ".join(w["text"] for w in words)
            if current and current != last_output:
                print(f"Extracted: {current}")
                last_output = current

        annotated = annotate(frame.copy(), words, regions)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_clock, 1e-6))
        fps_clock = now
        cv2.putText(
            annotated,
            f"{fps:4.1f} FPS | {len(words)} words",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Real-Time Text Recognition", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            name = f"capture_{int(time.time())}.png"
            cv2.imwrite(name, annotated)
            print(f"Saved {name}")

        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Real-time text recognition using OpenCV and Tesseract."
    )
    parser.add_argument("--image", help="Path to a static image instead of webcam.")
    parser.add_argument(
        "--camera", type=int, default=0, help="Camera index (default: 0)."
    )
    parser.add_argument(
        "--every",
        type=int,
        default=3,
        help="Run OCR every Nth frame (default: 3).",
    )
    parser.add_argument(
        "--lang",
        default="eng",
        help="Tesseract language codes, '+'-joined. e.g. eng+hin+guj",
    )
    args = parser.parse_args()

    if args.image:
        process_image(args.image, args.lang)
    else:
        process_video(args.camera, args.every, args.lang)


if __name__ == "__main__":
    main()
