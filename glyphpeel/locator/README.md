# Box locator

Stage one of the teacher pipeline: a Qwen3.5 model fine-tuned to output the text boxes of an image. Two sizes, both trained on [`Ki-Seki/text-box-200k`](https://huggingface.co/datasets/Ki-Seki/text-box-200k): [`Ki-Seki/Qwen3.5-2B-Box`](https://huggingface.co/Ki-Seki/Qwen3.5-2B-Box), which the teacher uses, and [`Ki-Seki/Qwen3.5-0.8B-Box`](https://huggingface.co/Ki-Seki/Qwen3.5-0.8B-Box).

```bash
# data: the 100-image test split as image files and a manifest
python -m glyphpeel.locator.data --split test --out data/text-box
# infer: serve a model with vLLM, then get the boxes of every image (--workers 1 to time single images)
vllm serve Ki-Seki/Qwen3.5-2B-Box --dtype bfloat16 --max-model-len 8192 --max-num-seqs 64 --seed 0 --limit-mm-per-prompt '{"image": 1, "video": 0}'
python -m glyphpeel.locator.infer --manifest data/text-box/test.jsonl --out boxes/2b.jsonl --model Ki-Seki/Qwen3.5-2B-Box
# evaluate: box-region mIoU with its 95% interval, and latency; repeat --pred NAME=FILE to compare locators
python -m glyphpeel.locator.evaluate --manifest data/text-box/test.jsonl --pred 2B=boxes/2b.jsonl
# train: one epoch on one GPU; --base Qwen/Qwen3.5-0.8B gives the smaller model
python -m glyphpeel.locator.train --base Qwen/Qwen3.5-2B --out runs/qwen3.5-2b-box
```
