# Medical Visual Question Answering with LLaVA-Med

EEE 443/543 — Neural Networks | Bilkent University | Spring 2026

## Project overview

This course project investigated parameter-efficient adaptation of LLaVA-Med v1.5 (Mistral-7B) to radiology visual question answering on CT and MRI images. The approach uses low-rank adaptation (LoRA) with 4-bit NF4 quantization (QLoRA-style training), retaining the pretrained visual-language architecture while adapting language-model attention projections. Training focused on closed-ended and multiple-choice questions. Open-ended generation was evaluated separately as an exploratory experiment. ViLT and BLIP were also investigated in the original course project; their implementations are not included here.

**Archive provenance:** This is a November 2026 reconstruction of the May 2026 project, based on historical project records. The original notebook, exact hyperparameters, environment, dataset split indices, adapter weights and prediction files were not recovered. The training and evaluation scripts are newly written, not the original submitted source, and have only been Python syntax-checked, not executed on a GPU. The historical metrics are reported results, not results reproduced by this archive. Do not present this reconstruction as the original submission.

## Historical results

| Experiment | Evaluation subset | Accuracy / metric |
|---|---|---:|
| Zero-shot | Validation, closed + multiple choice (1,120) | 50.82% |
| Small LoRA | Same validation subset | 71.70% |
| Full LoRA | Same validation subset | 79.91% |
| Full LoRA | Final test, closed + multiple choice (1,400) | 81.86% |
| Full LoRA | Closed-ended test | 82.1% |
| Full LoRA | Multiple-choice test | 81.2% |
| Full LoRA | Open-ended test (400) | 0.25% exact match; 6.69% token F1 |
| Full LoRA | Entire final test (1,800) | 63.72% strict exact match |

The historical full training run was reported as 560 steps, one epoch, approximately 20 minutes, and final training loss 0.2575. These are historical observations rather than guarantees. Validation and test scores are reported separately to avoid conflating splits.

## Data

The course RADVQA dataset was distributed through Moodle in Hugging Face Arrow format. Historical records describe 7,200 samples and a final 1,800-sample test set. Each record contains `image`, `question`, `choices`, `answer`, `question_type` and `modality`. The data are not included. Obtain permission before redistributing course data or medical imagery. The reconstructed scripts expect a Hugging Face `DatasetDict` saved via `save_to_disk()` with `train`, `validation`, and `test` splits; adapt the loader if the original Arrow files have a different layout. Preserve original split indices if available; do not tune on test data. Expected question types are `closed`, `multiple_choice`, and `open`. Multiple-choice options must be a list of strings in A–D order or a mapping from letters to text. Answers must be option letters or uniquely matching option text; closed answers must be yes/no.

## Setup

Use a CUDA-enabled Linux environment or Google Colab. The original experiments used Colab and later a GPU workstation. Install the native LLaVA-Med repository using its own instructions: https://github.com/microsoft/LLaVA-Med . The model is https://huggingface.co/microsoft/llava-med-v1.5-mistral-7b . This reconstruction uses the native `llava` APIs, not the standard Hugging Face LLaVA model class. Check the repository's builder signature and available conversation templates before running; versions differ. Install compatible versions of the listed requirements, especially Transformers, PEFT and bitsandbytes. Exact original versions are unknown. Confirm the native builder's 4-bit option uses NF4 in your installed revision.

```bash
pip install -r requirements.txt
python -c "from llava.conversation import conv_templates; print(list(conv_templates))"
```

Replace `YOUR_TEMPLATE` with the appropriate Mistral conversation template from the installed LLaVA-Med revision. Confirm the prompt formatting against the upstream inference example. The reconstruction defaults (rank 16, alpha 32, dropout 0.05, learning rate 2e-4, accumulation 8) are illustrative choices, not recovered historical settings. The native model/Trainer/PEFT interface and image handling may require compatibility changes; perform a small GPU smoke test first.

```bash
python train.py --data data/radvqa --template YOUR_TEMPLATE --output outputs/adapter
python evaluate.py --data data/radvqa --template YOUR_TEMPLATE --output zero_shot.csv
python evaluate.py --data data/radvqa --template YOUR_TEMPLATE --adapter outputs/adapter --output fine_tuned.csv
```

The training script masks prompt tokens from the loss, uses the native image-token and image-processing utilities, and saves a PEFT adapter. Evaluation writes individual predictions and aggregate exact-match and token-F1 metrics by question type and modality. The reconstructed normalization/parser may differ from the historical evaluator. For a like-for-like comparison, run zero-shot and fine-tuned evaluation on the identical split with the same scoring rules.

## Repository contents

- `train.py` — reconstructed QLoRA training pipeline.
- `evaluate.py` — reconstructed inference and metrics.
- `requirements.txt` — dependency list (not a historical lockfile).
- `results/historical_metrics.csv` — historical reported results.
- `fine_tuning.ipynb` — notebook entry point for the scripts.

## Limitations

This is an academic experiment, not a validated clinical decision-support system. Strong constrained-answer accuracy does not imply reliable free-text medical reasoning. The weak historical open-ended performance is a key limitation. No medical data, model weights, credentials or original prediction files are bundled. Upstream code and model licenses and dataset terms apply; no new license is asserted for third-party material.
