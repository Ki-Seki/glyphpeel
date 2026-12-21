"""Fine-tune a Qwen3.5 vision-language model to output only the text boxes of an image.

    python -m glyphpeel.locator.train --base Qwen/Qwen3.5-2B --out runs/qwen3.5-2b-box [--resume]

Each sample: user = image + PROMPT; assistant = compact JSON list of the boxes on the 0-1000 grid ("[]" when the
image has no text), answered without thinking (the chat template's empty <think></think> block stays in the prompt).
Loss is on the assistant tokens only. Full fine-tune in bf16 with gradient checkpointing on one GPU; a checkpoint is
written every 500 steps (--resume continues from the latest) and the model and processor are saved to --out.

The defaults are the recipe of both released models, from Qwen/Qwen3.5-2B and Qwen/Qwen3.5-0.8B: one epoch over the
train split of Ki-Seki/text-box-200k, batches of 8 with 4 accumulation steps, learning rate 2e-5 with cosine decay.
Their training environment: torch 2.11.0, transformers 5.12.1, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
"""

import argparse
import json

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments

from . import PROMPT
from .data import DATASET, load_rows

MAX_BOXES = 200  # the answer of an image with more boxes stops after its first 200


def target_text(boxes):
    """The answer the model is trained to give: the boxes as compact JSON."""
    return json.dumps(boxes[:MAX_BOXES], separators=(",", ":"))


class Collator:
    """Tokenise image + prompt + answer; labels are -100 everywhere except the answer and its <|im_end|>\\n."""

    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = processor.tokenizer

    def __call__(self, batch):
        texts, images, n_answer = [], [], []
        for row in batch:
            answer = target_text(row["boxes"])
            messages = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]},
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ]
            texts.append(self.processor.apply_chat_template(messages, tokenize=False, enable_thinking=False))
            images.append(row["image"].convert("RGB"))
            # the prompt ends with "</think>\n\n", so the answer tokenises the same alone as inside the full text
            n_answer.append(len(self.tokenizer(answer + "<|im_end|>\n", add_special_tokens=False)["input_ids"]))
        x = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        labels = torch.full_like(x["input_ids"], -100)
        lengths = x["attention_mask"].sum(1)
        for i, (length, n) in enumerate(zip(lengths.tolist(), n_answer)):
            # right padding: the sequence occupies [0, length); its last n tokens are the answer
            labels[i, length - n : length] = x["input_ids"][i, length - n : length]
        x["labels"] = labels
        return x


class AnswerLossTrainer(Trainer):
    """The model's own loss (mean cross-entropy over the micro-batch's answer tokens; Qwen3.5 sets
    accepts_loss_kwargs=False, so the Trainer then divides by the accumulation steps), but the lm_head runs only at the
    positions that predict an answer token. The model's forward makes logits for every position over the 248k-token
    vocabulary, which for a batch of long sequences is a ~24 GiB float tensor and runs out of memory.
    Calls the submodules directly, so this is for single-GPU training (DDP needs its forward to sync gradients)."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        hidden = model.model(**inputs)[0]
        target = labels[:, 1:]
        keep = target.ne(-100)
        logits = model.lm_head(hidden[:, :-1][keep]).float()
        loss = F.cross_entropy(logits, target[keep])
        return (loss, None) if return_outputs else loss


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="model to start from (Hub id or folder)")
    ap.add_argument("--out", required=True, help="run folder: checkpoints, then the final model and processor")
    ap.add_argument("--dataset", default=DATASET, help="Hugging Face dataset with image and boxes columns")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation steps")
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after this many optimizer steps (a trial run)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint-* in --out")
    a = ap.parse_args()
    processor = AutoProcessor.from_pretrained(a.base)
    processor.tokenizer.padding_side = "right"
    model = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    args = TrainingArguments(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        learning_rate=a.lr,
        per_device_train_batch_size=a.bs,
        gradient_accumulation_steps=a.accum,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=20,
        save_steps=500,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=a.workers,
        dataloader_persistent_workers=True,
        seed=0,
    )
    trainer = AnswerLossTrainer(
        model=model, args=args, train_dataset=load_rows("train", a.dataset), data_collator=Collator(processor)
    )
    trainer.train(resume_from_checkpoint=True if a.resume else None)
    trainer.save_model(a.out)
    processor.save_pretrained(a.out)


if __name__ == "__main__":
    main()
