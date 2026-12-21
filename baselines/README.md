# Baselines

Runners of the methods GlyphPeel is compared with. Each takes a manifest and writes one mask per image, `DIR/<id>.png` with 255 = text, the format `python -m glyphpeel.evaluate` scores. No method is given boxes.

The official code and weights are not in this repository: clone each method at the commit below and pass the paths. What a runner does, where its weights come from and the environment it ran in are written at the top of its file.

| Method | Code | Command |
|---|---|---|
| Hi-SAM-H (TextSeg) | [ymy-k/Hi-SAM](https://github.com/ymy-k/Hi-SAM) @ `6900943` | `python baselines/run_hisam.py --manifest $M --out $P/hisam_h_textseg --repo $HISAM --checkpoint $W/sam_tss_h_textseg.pth --model-type vit_h` |
| Hi-SAM-H (HierText) | same | `python baselines/run_hisam.py --manifest $M --out $P/hisam_h_hiertext --repo $HISAM --checkpoint $W/sam_tss_h_hiertext.pth --model-type vit_h` |
| Hi-SAM-H (Total-Text) | same | `python baselines/run_hisam.py --manifest $M --out $P/hisam_h_totaltext --repo $HISAM --checkpoint $W/sam_tss_h_totaltext.pth --model-type vit_h` |
| Hi-SAM-L (HierText), sliding windows | same | `python baselines/run_hisam.py --manifest $M --out $P/hisam_l_sliding --repo $HISAM --checkpoint $W/sam_tss_l_hiertext.pth --model-type vit_l --sliding` |
| Hi-SAM max ensemble | same | `python -m glyphpeel.teacher.hisam --manifest $M --out $P/hisam_maps --repo $HISAM --l-hiertext $W/sam_tss_l_hiertext.pth --h-textseg $W/sam_tss_h_textseg.pth`, then `python baselines/run_hisam_max.py --manifest $M --out $P/hisam_max_ensemble --prob $P/hisam_maps/l_hiertext_patch $P/hisam_maps/h_textseg` |
| ST-SAM-B (TextSeg) | [leez20/ST-SAM](https://github.com/leez20/ST-SAM) @ `244303c` | `python baselines/run_stsam.py --manifest $M --out $P/stsam_b_textseg --repo $STSAM --checkpoint $W/TextSeg-test_best.pth --segformer $W/b1_best_epoch_weights_TextSeg.pth` |
| ST-SAM-B (ICDAR 2013 FST), on that test set only | same | `python baselines/run_stsam.py --manifest $M --out $P/stsam_b_ic13 --repo $STSAM --checkpoint $W/ICDAR13_FST-test_best.pth --segformer $W/b1_best_epoch_weights_IC13.pth` |
| ConTextV | [Ferenas/ConText](https://github.com/Ferenas/ConText) @ `a40d573` | `python baselines/run_contextv.py --manifest $M --out $P/contextv --repo $CONTEXT --checkpoint $W/contextv.pt --input-size 2048 --prompt-id 00bb9343208cd7f0` |
| UPOCR, sliding windows | [shannanyinxiang/UPOCR](https://github.com/shannanyinxiang/UPOCR) @ `7b140be` | `python baselines/run_upocr.py --manifest $M --out $P/upocr --repo $UPOCR --checkpoint $W/upocr.pth --threshold 0.4` |
| SAM 3, prompts "word" and "letter" | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) @ `eef6839` | `python baselines/run_sam3.py --manifest $M --out $P/sam3 --repo $SAM3 --checkpoint $W/sam3.pt --prompts word,letter --threshold 0.3` |
| WeVisOne-VL-4B, queries "word" and "letter" | [Tencent/WeVisOne-VL](https://github.com/Tencent/WeVisOne-VL) @ `80ecbdd` | `python baselines/run_wevisone.py --manifest $M --out $P/wevisone_vl_4b --repo $WEVISONE --model $W/WeVisOne-VL-4B --queries word,letter --threshold 0.7` |
| Gemini Nano Banana 3 | Gemini API, `gemini-nano-banana-3` | `python baselines/run_gemini.py --manifest $M --out $P/nano_banana_3 --image-size 2K --budget DOLLARS` |
| GPT-Image 2.6 Sunburst | OpenAI API, `gpt-image-2.6-sunburst` | `python baselines/run_gpt_image.py --manifest $M --out $P/gpt_image_26_sunburst --budget DOLLARS` |

Run a command once per test set: `M` is its manifest (`bench/hiertext/test.jsonl`), `P` its prediction folder (`preds/hiertext`), `$W` the folder of the weights; the other variables are the clones.

- The settings of UPOCR, SAM 3 and WeVisOne-VL were chosen on the validation sets, then run once on the test sets.
- Rerun on 32 test images, every local runner returned the paper's masks pixel for pixel. The exception is Hi-SAM on TextLogo3K and COCO-TS, whose stored maps were made before TF32 was switched on: there a rerun moves the Hi-SAM rows and the teacher pipeline by up to 0.04 fgIoU.
- The two API runners cost money and require `--budget`, a cap in US dollars.
