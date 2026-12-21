# Benchmark sets

How the eight benchmarks of [`Ki-Seki/text-stroke-seg-bench`](https://huggingface.co/datasets/Ki-Seki/text-stroke-seg-bench) were built from the official downloads. To evaluate, `python -m glyphpeel.data` is all you need; this folder is for reading the rules and rerunning them. A rebuild gives the sixteen published splits (7,421 images) in every row and column.

## Sets

| Config | Source | Test | Validation | Licence of the source |
|---|---|---|---|---|
| `hiertext` | [HierText](https://github.com/google-research-datasets/hiertext), stroke masks by the [Hi-SAM authors](https://huggingface.co/datasets/myye/Hi-SAM_HierText_pixel) | official test split, 1,634 | 150 drawn from the official validation split | CC BY-SA 4.0; masks tagged Apache-2.0 |
| `was_r` | [WAS-R](https://huggingface.co/datasets/yzlii/WAS) | folder `validation`, the paper's 3,000 test images | 300 drawn from the folder `training` | none stated |
| `textlogo3k` | [TextLogo3K](https://github.com/BeyondYourself/TextLogoLayout) | folder `test`, 300 | 300 drawn from the folder `train` | academic use only |
| `icdar13_fst` | [ICDAR 2013 Focused Scene Text](https://rrc.cvc.uab.es/?ch=2&com=downloads) | official test set, 233 | official training set, 229 | research use after registration |
| `coco_ts` | COCO-TS [re-annotated by the EAFormer authors](https://huggingface.co/datasets/HaiyangYu/TextSegmentation), boxes from [COCO-Text](https://github.com/bgshih/cocotext) | their 100 published test labels | their 100 published training labels | labels tagged Apache-2.0; COCO terms; COCO-Text CC BY 4.0 |
| `mlt_s` | MLT-S from the same re-annotation, images and word quads from [ICDAR 2017 MLT](https://rrc.cvc.uab.es/?ch=8) | their 100 published test labels | their published training labels that come with an image, 95 | labels tagged Apache-2.0; ICDAR research use after registration |
| `crello` | [Crello](https://huggingface.co/datasets/cyberagent/crello), ground truth ours | first 300 usable designs of the test split, in a seeded order | the same from the validation split | CDLA-Permissive-2.0 |
| `mld_ts` | ours: design images from TMDB, Flickr, Internet Archive and Wikimedia Commons | 230 | 50 | per image, in `license` |

The EAFormer authors published about 100 images per folder of COCO-TS and MLT-S, a part of their paper's test splits, so scores on these two sets cannot be compared with their tables.

## Build

Run from the repository root. Each builder writes `bench/<config>/<split>.jsonl` and `bench/<config>/<split>/{images,masks,ignore}/`, the layout `glyphpeel.data` writes. How masks are binarised, where the boxes come from and what is not scored is written at the top of each module.

```bash
python -m benchmark.hiertext    --raw raw/hiertext    --split test --out bench
python -m benchmark.was_r       --raw raw/was/WAS-R   --split test --out bench
python -m benchmark.textlogo3k  --raw raw/textlogo3k  --split test --out bench
python -m benchmark.icdar13_fst --raw raw/icdar13_fst --split test --out bench
python -m benchmark.eaformer coco_ts --raw raw/eaformer --split test --out bench
python -m benchmark.eaformer mlt_s   --raw raw/eaformer --split test --out bench
python -m benchmark.crello render  --raw raw/crello --split test --out work/rendered
python -m benchmark.crello correct --rendered work/rendered --annotations work/annotated --split test --out bench
python -m benchmark.mld_ts --images collected/test.jsonl --annotations work/annotated --split test --out bench
```

For the validation splits pass `--split validation`; `hiertext`, `was_r` and `textlogo3k` then also take `--exclude benchmark/overlap/<config>.txt`, and `mld_ts` takes `collected/validation.jsonl`.

## Downloads

Each builder reads the official files as downloaded, from the folder given as `--raw`.

| `--raw` | Files | From |
|---|---|---|
| `raw/hiertext` | `test.tgz`, `validation.tgz` | `s3://open-images-dataset/ocr/`, no sign-in (see the HierText readme) |
| | `test.jsonl.gz`, `validation.jsonl.gz` | folder `gt` of the HierText repository |
| | `test_gt.zip`, `validation_gt.zip` | `myye/Hi-SAM_HierText_pixel` @ `d90e3d9` |
| `raw/was/WAS-R` | `images.zip`, `binary_mask_label.zip`, `mask_label.zip`, `ocr_label.zip` | `yzlii/WAS` @ `23a8b8a`, folder `WAS-R` |
| `raw/textlogo3k` | `TextLogo3K_v1.zip` | Google Drive folder linked in the TextLogoLayout readme |
| `raw/icdar13_fst` | `Challenge2_{Test,Training}_Task12_Images.zip`, `Challenge2_{Test,Training}_Task2_GT.zip`, `Challenge2_{Test,Training}_Task1_GT.zip` | Robust Reading Competition, challenge 2 (account needed) |
| `raw/eaformer` | `COCO_TS/{images_val,label_val_reann,images_train,label_train_reann}/`, `MLT_S/{validation_images_new,validation_labels_reann,training_images_new,training_labels_reann}/` | `HaiyangYu/TextSegmentation` @ `0839626` |
| | `cocotext.v2.zip` | release `dl` of `bgshih/cocotext` |
| | `ch8_validation_images.zip`, `ch8_validation_localization_transcription_gt_v2.zip`, `ch8_training_localization_transcription_gt_v2.zip` | Robust Reading Competition, challenge 8 (account needed) |
| | `coco_train2014/` | fetched by the builder from `images.cocodataset.org`: the 88 COCO images the re-annotation does not ship |
| `raw/crello` | `data/test-*.parquet`, `data/validation-*.parquet` | `cyberagent/crello` @ `7997e2f` |

The Hugging Face files come with, for example, `hf download cyberagent/crello --repo-type dataset --revision 7997e2f --include "data/test-*" --include "data/validation-*" --local-dir raw/crello`.

## Drawn validation splits

HierText, WAS-R and TextLogo3K draw their validation split from a part of the source that shares content with the test split: the same poster, sign or print appears in both. `overlap/<config>.txt` lists the candidates that overlap with a test image (158 of 1,724, 531 of 4,100 and 373 of 3,170). The builder leaves them out and draws from the rest with a fixed seed.

A candidate is listed when it matches a test image by id or file, by a near-identical thumbnail or text mask, by keypoints inside the text regions, or by its transcription or title.

## Inputs made outside this folder

- **Annotations (`crello`, `mld_ts`).** The annotation tool exports `<id>.png` (0 background, 255 text, 128 not scored) and `<id>.json` (word boxes). Crello started from the rendered masks (`crello render`), MLD-TS from model predictions.
- **Collected images (`mld_ts`).** `--images` lists the collected pictures with their source and licence.
- **Language labels (`langs`).** Two JSON-lines files per split, see `unify.py`.

## Publish

```bash
python -m benchmark.export --data bench --langs labels/first --langs-guess labels/guess --out export
python -m benchmark.export --data bench --langs labels/first --langs-guess labels/guess --verify Ki-Seki/text-stroke-seg-bench
```

The first command writes `export/<config>/<split>-*.parquet` in the published schema. The second compares the built sets with the dataset on the Hub; `--verify export` does the same with the local files.

Requirements: `numpy` and `pillow` for the builders, `pyarrow` for `crello render`, `datasets` 4 or later for `export` and `glyphpeel.data`.
