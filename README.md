# Medical Visual Question Answering with LLaVA-Med

EEE 443/543 Neural Networks | Bilkent University | Spring 2026

Team project by **Kıvanç Acarbay**, **Emir Gül** and **Özge Acar**.

## Overview

The project tackles visual question answering on CT and MRI images from the course RADVQA dataset (7,200 training samples with closed yes/no, multiple-choice and open-ended questions). The team compared several approaches; this repository contains Kıvanç Acarbay's part: parameter-efficient LoRA fine-tuning of LLaVA-Med v1.5 (Mistral-7B) on the closed-ended and multiple-choice questions. The teammates' baseline models are not included here.

## Notebook

`LLaVA_Med_RadVQA_LoRA_Finetune.ipynb` (Google Colab) covers the full pipeline:

1. Loads the Arrow-format dataset and keeps closed-ended and multiple-choice questions (5,600 samples).
2. Makes a stratified 80/20 train/validation split by question type and modality (4,480 / 1,120).
3. Loads the Hugging Face–converted LLaVA-Med checkpoint (`chaoyinshe/llava-med-v1.5-mistral-7b-hf`).
4. Builds instruction prompts (answer with A/B/C/D or yes/no) and masks the prompt tokens from the loss.
5. Adds LoRA adapters (r = 16, α = 32, dropout 0.05) to the attention and MLP projections; the base model stays frozen.
6. Runs a smoke test, a small 800-sample training run, and optionally the full training run.
7. Measures validation accuracy by generating answers.

The dataset is course material and is not included. Notebook outputs were not saved, and the final test-set evaluation code is not part of this repository.

## Results reported in the project

| Experiment | Evaluation subset | Accuracy / metric |
|---|---|---:|
| Zero-shot | Validation, closed + multiple choice (1,120) | 50.82% |
| Small LoRA | Same validation subset | 71.70% |
| Full LoRA | Same validation subset | 79.91% |
| Full LoRA | Test, closed + multiple choice (1,400) | 81.86% |
| Full LoRA | Closed-ended test | 82.1% |
| Full LoRA | Multiple-choice test | 81.2% |
| Full LoRA | Open-ended test (400) | 0.25% exact match; 6.69% token F1 |

The same numbers are in `results/historical_metrics.csv`. The model was trained only on constrained questions, so its open-ended performance is weak; strong closed-ended accuracy does not imply reliable free-text medical reasoning.

## Limitations

This is an academic course project, not a validated clinical decision-support system. Upstream model licences and the dataset's terms apply.
