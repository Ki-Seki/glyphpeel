"""GPT-Image 2.6 Sunburst as a zero-shot text segmenter: the service is asked to repaint an image as its text mask.

    python baselines/run_gpt_image.py --manifest M.jsonl --out DIR --budget DOLLARS

The API key is read from the environment variable OPENAI_API_KEY. The image is pasted top-left on a black canvas
of the nearest output shape (1536x1024, 1024x1536 or 1024x1024) and sent to the image edit endpoint with the mask
prompt (common.MASK_PROMPT), quality high; the part of the returned image that the original occupied is cut out,
resized to the original and thresholded at 0.5.

This is a paid service. The calls are recorded by common.PaidCalls with their cost, estimated from the token
counts the service reports, and no call starts if it could take the recorded costs past --budget. Images whose
call failed for a passing reason are asked for once more at the end of the run.
Exit status: 0 when every image has a mask or a refusal on record, 2 when the budget stopped the run, 3 when the
run stopped on errors (key, quota or billing, or several failed calls in a row) or left images without a result.
"""

import base64
import io
import re
import sys
import time

import requests
from PIL import Image

import common

MODEL = "gpt-image-2.6-sunburst"
URL = "https://api.openai.com/v1/images/edits"
DOLLARS_PER_TOKEN = {"text": 5e-6, "image": 8e-6, "output": 30e-6}
MOST_A_CALL_COSTS = 0.08  # dollars; the dearest call of a 200-image trial cost 0.066
STOP_AFTER = 6  # failed calls in a row, refusals not counted
REFUSED = ("safety", "policy", "moderation")  # in an HTTP 400: the service will not process the image
FATAL = (
    "insufficient_quota",
    "exceeded your current quota",
    "billing",
    "invalid_api_key",
    "incorrect api key",
    "account_deactivated",
)


def request(key, png, size):
    """One call for one canvas. Returns (the JSON answer, "", "") or (None, what went wrong, its kind).

    The kind is "refused" (the content), "fatal" (key, quota, billing: no later call can succeed) or "failed".
    """
    data = {"model": MODEL, "prompt": common.MASK_PROMPT, "size": size, "quality": "high", "n": "1"}
    error = ""
    for attempt in range(1, 5):
        try:
            response = requests.post(
                URL,
                headers={"Authorization": f"Bearer {key}"},
                data=data,
                files={"image": ("image.png", png, "image/png")},
                timeout=600,
            )
        except Exception as e:
            error = f"exc:{type(e).__name__}:{str(e)[:200]}"
            time.sleep(5 * attempt)
            continue
        if response.status_code == 200:
            return response.json(), "", ""
        # the service may quote part of the key in its error message
        error = re.sub(r"sk-[A-Za-z0-9_*.\-]+", "sk-<masked>", f"http{response.status_code}:{response.text[:400]}")
        if response.status_code == 400 and any(word in error.lower() for word in REFUSED):
            return None, error, "refused"
        if response.status_code in (401, 403) or any(word in error.lower() for word in FATAL):
            return None, error, "fatal"
        time.sleep(6 * attempt)
    return None, error, "failed"


def segment(key, image, raw_path):
    """Ask for the mask of one image. Returns (mask or None, the call's record for the log)."""
    start = time.time()
    shape = image.width / image.height
    size = "1536x1024" if shape > 1.25 else "1024x1536" if shape < 0.8 else "1024x1024"
    width, height = map(int, size.split("x"))
    canvas, geometry = common.pad_to_aspect(image, width / height)
    png = io.BytesIO()
    canvas.save(png, "PNG")
    answer, error, kind = request(key, png.getvalue(), size)
    if answer is None:
        return None, {"error": error, "kind": kind, "cost_est": 0.0, "seconds": round(time.time() - start, 1)}
    painted = Image.open(io.BytesIO(base64.b64decode(answer["data"][0]["b64_json"])))
    usage = answer.get("usage", {})
    tokens = usage.get("input_tokens_details", {})
    cost = (
        tokens.get("text_tokens", 0) * DOLLARS_PER_TOKEN["text"]
        + tokens.get("image_tokens", 0) * DOLLARS_PER_TOKEN["image"]
        + usage.get("output_tokens", 0) * DOLLARS_PER_TOKEN["output"]
    )
    painted.save(raw_path)
    mask = common.mask_from_generated(painted, geometry)
    return mask, {
        "seconds": round(time.time() - start, 1),
        "usage": usage,
        "cost_est": round(cost, 5),
        "text_frac": round(float(mask.mean()), 4),
        "size": size,
        "raw_size": list(painted.size),
    }


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--budget", type=float, required=True, help="no call starts that could pass this many US dollars")
    a = ap.parse_args()
    key = common.api_key("OPENAI_API_KEY")
    calls = common.PaidCalls(a, lambda record: record.get("kind") == "refused")
    print(f"{a.out}: {len(calls.unanswered())} to ask for, ${calls.spent:.2f} of ${a.budget:.2f} spent", flush=True)
    failed_in_a_row = 0
    for attempt in (1, 2):  # the second round asks again for the images whose call failed in the first
        todo = calls.unanswered()
        if attempt == 2 and todo:
            print(f"second try: {len(todo)} without a result", flush=True)
        for n, (row, path) in enumerate(todo, 1):
            if calls.spent + MOST_A_CALL_COSTS > a.budget:
                print(f"budget reached: ${calls.spent:.2f} spent, {len(todo) - n + 1} not asked for", flush=True)
                sys.exit(2)
            image = Image.open(row["image"]).convert("RGB")
            mask, record = segment(key, image, calls.raw_path(row))
            calls.add(row, path, mask, {"model": MODEL, **record})
            kind = record.get("kind", "")
            failed_in_a_row = failed_in_a_row + 1 if kind in ("failed", "fatal") else 0
            if kind or n % 10 == 0 or n == len(todo):
                print(
                    f"[{n}/{len(todo)}] {row['id']} {record['seconds']} s, ${calls.spent:.2f} spent {kind} "
                    f"{record.get('error', '')[:110]}".replace("\n", " "),
                    flush=True,
                )
            if kind == "fatal" or failed_in_a_row >= STOP_AFTER:
                print(f"stopped on errors: {kind}, {failed_in_a_row} failed calls in a row", flush=True)
                sys.exit(3)
    calls.finish()


if __name__ == "__main__":
    main()
