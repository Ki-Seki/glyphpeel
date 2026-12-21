"""Gemini Nano Banana 3 as a zero-shot text segmenter: the service is asked to repaint an image as its text mask.

    python baselines/run_gemini.py --manifest M.jsonl --out DIR --budget DOLLARS [--image-size 2K]

The API key is read from the environment variable GEMINI_API_KEY. The image is pasted top-left on a black canvas
of the nearest aspect ratio the service offers and sent with the mask prompt (common.MASK_PROMPT); the part of
the returned image that the original occupied is cut out, resized to the original and thresholded at 0.5.

This is a paid service. The calls are recorded by common.PaidCalls with their cost, estimated from the token
counts the service reports, and no call starts once the recorded costs have reached --budget. An image whose call
failed for a reason other than a refusal is asked for again by the next run.
Exit status: 0 when every image has a mask or a refusal on record, 2 when the budget stopped the run, 3 when
images are left without a result.
"""

import base64
import io
import json
import sys
import time

import numpy as np
import requests
from PIL import Image

import common

MODEL = "gemini-nano-banana-3"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
ASPECTS = {
    "1:1": 1.0,
    "2:3": 2 / 3,
    "3:2": 1.5,
    "3:4": 0.75,
    "4:3": 4 / 3,
    "9:16": 9 / 16,
    "16:9": 16 / 9,
    "4:5": 0.8,
    "5:4": 1.25,
    "21:9": 21 / 9,
}
DOLLARS_PER_TOKEN = {"input": 1.5e-6, "text": 7.5e-6, "image": 30.0e-6}
IMAGE_TOKENS = 1680  # charged for a returned image when the service does not report its tokens
NOT_RETRIED = ("safety", "blocked", "prohibited", "invalid_argument")  # in an HTTP 400: the call is not repeated
REFUSED = ("safety", "blocked", "prohibited", "recitation", "image_other")  # in a logged error: never asked again


def request(key, png, aspect, image_size):
    """One call for one canvas. Returns (the JSON answer, "") or (None, what went wrong)."""
    body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(png).decode()}},
                    {"text": common.MASK_PROMPT},
                ],
            }
        ],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {"aspectRatio": aspect, "imageSize": image_size},
        },
    }
    error = ""
    for attempt in range(1, 7):
        try:
            response = requests.post(
                URL, headers={"x-goog-api-key": key, "Content-Type": "application/json"}, json=body, timeout=300
            )
        except Exception as e:
            error = f"exc:{type(e).__name__}:{str(e)[:200]}"
            time.sleep(min(60, 6 * attempt))
            continue
        if response.status_code == 200:
            return response.json(), ""
        error = f"http{response.status_code}:{response.text[:350]}"
        if response.status_code == 400 and any(word in error.lower() for word in NOT_RETRIED):
            break
        time.sleep(min(90, 10 * attempt))
    return None, error


def estimated_cost(usage, got_image):
    """US dollars of one answered call, from its usageMetadata."""
    text, image = usage.get("thoughtsTokenCount", 0), 0
    for part in usage.get("candidatesTokensDetails", []):
        if part.get("modality") == "IMAGE":
            image += part.get("tokenCount", 0)
        else:
            text += part.get("tokenCount", 0)
    if got_image and image == 0:
        image = IMAGE_TOKENS
    return (
        usage.get("promptTokenCount", 0) * DOLLARS_PER_TOKEN["input"]
        + text * DOLLARS_PER_TOKEN["text"]
        + image * DOLLARS_PER_TOKEN["image"]
    )


def segment(key, image, image_size, raw_path):
    """Ask for the mask of one image. Returns (mask or None, the call's record for the log)."""
    start = time.time()
    aspect = min(ASPECTS, key=lambda name: abs(np.log(ASPECTS[name] / (image.width / image.height))))
    canvas, geometry = common.pad_to_aspect(image, ASPECTS[aspect])
    png = io.BytesIO()
    canvas.save(png, "PNG")
    answer, error = request(key, png.getvalue(), aspect, image_size)
    if answer is None:
        return None, {"error": error, "cost_est": 0.0, "seconds": round(time.time() - start, 1)}
    painted = None
    for candidate in answer.get("candidates", []):
        for part in candidate.get("content", {}).get("parts", []):
            data = part.get("inline_data") or part.get("inlineData")
            if data:
                painted = Image.open(io.BytesIO(base64.b64decode(data["data"])))
    usage = answer.get("usageMetadata", {})
    cost = round(estimated_cost(usage, painted is not None), 5)
    if painted is None:
        reason = answer["candidates"][0].get("finishReason", "") if answer.get("candidates") else ""
        return None, {
            "error": f"no_image:{reason}:{json.dumps(answer)[:250]}",
            "usage": usage,
            "cost_est": cost,
            "seconds": round(time.time() - start, 1),
        }
    painted.save(raw_path)
    mask = common.mask_from_generated(painted, geometry)
    return mask, {
        "seconds": round(time.time() - start, 1),
        "usage": usage,
        "cost_est": cost,
        "text_frac": round(float(mask.mean()), 4),
        "aspect": aspect,
        "raw_mode": painted.mode,
        "raw_size": list(painted.size),
    }


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--budget", type=float, required=True, help="no call starts once this many US dollars are spent")
    ap.add_argument("--image-size", default="2K", help="size of the image asked of the service")
    a = ap.parse_args()
    key = common.api_key("GEMINI_API_KEY")
    calls = common.PaidCalls(a, lambda record: any(word in (record.get("error") or "").lower() for word in REFUSED))
    todo = calls.unanswered()
    print(f"{a.out}: {len(todo)} to ask for, ${calls.spent:.2f} of ${a.budget:.2f} spent", flush=True)
    for n, (row, path) in enumerate(todo, 1):
        if calls.spent >= a.budget:
            print(f"budget reached: ${calls.spent:.2f} spent, {len(todo) - n + 1} not asked for", flush=True)
            sys.exit(2)
        image = Image.open(row["image"]).convert("RGB")
        mask, record = segment(key, image, a.image_size, calls.raw_path(row))
        calls.add(row, path, mask, {"model": MODEL, **record})
        if "error" in record or n % 10 == 0 or n == len(todo):
            print(
                f"[{n}/{len(todo)}] {row['id']} {record['seconds']} s, ${calls.spent:.2f} spent "
                f"{record.get('error', '')[:90]}",
                flush=True,
            )
    calls.finish()


if __name__ == "__main__":
    main()
