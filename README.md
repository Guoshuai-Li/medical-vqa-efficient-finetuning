# Parameter-Efficient Fine-Tuning for Medical Visual Question Answering: An Exploratory Study of LoRA and Retrieval-Augmented Generation

This course project studies parameter-efficient fine-tuning of SmolVLM-500M-Instruct on VQA-RAD using LoRA on one 8 GB laptop GPU. An exploratory comparison tests what happens when the fine-tuned model receives passages from an OpenStax anatomy collection.

**LoRA raised yes/no accuracy from 54.20% to 75.21%, while mean token F1 fell from 0.4175 to 0.3718.** Adding BM25 retrieval lowered both scores relative to LoRA. Many baseline answers began with the expected word but lost credit for an added explanation.

[Results table](results/evaluation_results.csv) · [Predictions and retrieval records](results/predictions.csv) · [Experiment settings](results/experiment_config.json) · [Implementation notes](references.md)

**Privacy note.** The public CSV replaces apparent names in two baseline outputs (`vqarad-train-0120` and `vqarad-train-0121`) with one `[REDACTED]` marker per name token. These are generated statements with no verified connection to a person. All 452 rows are included. Recomputing scores after redaction gave the same per-example scores and aggregate metrics.

## 1. Introduction

The primary question is how LoRA fine-tuning on 800 medical image–question pairs changes the answers of a small general-purpose vision-language model. The main comparison pairs the original checkpoint with the LoRA-adapted model. A secondary, exploratory comparison adds retrieval-augmented generation (RAG) to the same adapter at inference. All three conditions use the same 452 held-out examples, separating yes/no answers from answers that require other words.

## 2. Related Work

[Lau et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6244189/) introduced VQA-RAD with clinician-generated questions about radiology images. The Stanford [Med-Idefics project](https://cs231n.stanford.edu/2024/papers/med-idefics-a-two-stage-fine-tuning-approach-for-enhanced-medica.pdf) informed the paired comparisons and case review. This project uses one [LoRA](https://arxiv.org/abs/2106.09685) fine-tuning stage on a smaller model.

[Lewis et al.](https://arxiv.org/abs/2005.11401) motivated conditioning generation on retrieved text. [MMed-RAG](https://arxiv.org/abs/2410.13085) and [MasonNLP](https://aclanthology.org/2025.clinicalnlp-1.10/) motivated checking whether context helps with the image question. Here, retrieval uses only the question text and a fixed BM25 index.

## 3. Dataset

The [Hugging Face release](https://huggingface.co/datasets/flaviagiammarino/vqa-rad) contains 2,244 pairs across 314 images. **202 of its 203 source test images also appear in the source training split.** The preparation script pooled the rows, hashed EXIF-corrected RGB pixels and dimensions before resizing, then split by image with seed 42. The three resulting partitions share zero image hashes.

| Partition | Images | Pairs | Binary | Non-binary |
|---|---:|---:|---:|---:|
| Training pool | 220 | 1,577 | 829 | 748 |
| ↳ Selected for LoRA | 217 | 800 | 421 | 379 |
| Validation | 31 | 215 | 124 | 91 |
| Test | 63 | 452 | 238 | 214 |

Sampling preserved the training pool's binary proportion to rounding. The 20 smoke-test pairs are a subset of the 800. Binary means the normalized reference is exactly `yes` or `no`. This definition differs from the broader closed-ended category in the original study. The custom split limits comparisons with published scores.

[Data summary](results/data_summary.csv) · [Image split and sampling manifest](results/split_manifest.csv)

## 4. Methodology

**Vision and language.** The official SmolVLM processor and chat template combine a single image with the question. Images retain their aspect ratio with black padding to 512 × 512, producing 64 image tokens. The base prompt asks for a short, direct answer.

**LoRA.** The base model and vision encoder stay frozen. PEFT adds low-rank updates to the query, key, value and output projections in all 32 language layers. The collator checks the decoded reference span and masks all other labels, including image tokens, the prompt, padding and the closing marker. The adapted model has 1,638,400 trainable parameters out of 509,120,704 (0.322%).

**Retrieval.** The [knowledge base](knowledge_base.json) contains 200 English excerpts averaging 100.7 words from 30 modules of the [2022 OpenStax edition](references.md#openstax-text-provenance). Selection was independent of VQA-RAD. The CPU index uses `rank_bm25.BM25Okapi` with k₁ = 1.5 and b = 0.75. Questions and passage text share lowercase English word extraction and a common-word filter. Up to three positive-scoring passages fit within 512 tokenizer tokens. The augmented prompt asks the model to use relevant context and prioritize the image. Zero matches trigger the base prompt.

## 5. Experiments

1. **Baseline** uses the original SmolVLM-500M-Instruct checkpoint.
2. **LoRA** uses the same checkpoint with the final adapter from a fresh 800-pair fit.
3. **LoRA + RAG** reuses that adapter and adds retrieved context at inference for the exploratory comparison.

| Setting | Value |
|---|---|
| Training | 2 epochs, batch size 1, 8 accumulation steps, 200 optimizer updates |
| Optimization | AdamW, initial learning rate 1e-4, linear decay, gradient checkpointing |
| LoRA | Rank 8, alpha 16, dropout 0.05 |
| Hardware | RTX 4060 Laptop GPU, 8,188 MiB, PyTorch 2.7.1+cu126, BF16 |
| Generation | Same batches of up to 16, greedy decoding, 32 new tokens maximum |

All three runs use the same preprocessing and image order. The evaluation script selects references after generation. It lowercases both strings, replaces punctuation and underscores with spaces, and collapses whitespace. Articles and repeated words count.

- **Accuracy** requires a full normalized match on binary answers. Extra explanation can turn a correct opening word into a miss.
- **Token-level F1** uses twice the multiset word overlap divided by the sum of prediction and reference lengths. An empty prediction scores zero. The reported value averages individual non-binary scores. All 452 references were valid.

## 6. Results

| Model | Correct / 238 | Accuracy | Change (pp) | Token F1 (214) | Change in F1 |
|---|---:|---:|---:|---:|---:|
| Baseline | 129 | 54.20% | — | **0.4175** | — |
| LoRA | 179 | **75.21%** | +21.01 | 0.3718 | −0.0458 |
| LoRA + RAG | 139 | 58.40% | −16.81 | 0.2385 | −0.1332 |

Changes use unrounded scores from the preceding row. Accuracy changes are in percentage points.

![Accuracy peaks with LoRA. Token F1 peaks with the baseline.](results/performance_comparison.png)

The formal run took 15 min 30 s including validation. Peak PyTorch allocation was 1,158 MiB. Mean training loss fell from 1.778 to 1.369 across epochs. Validation loss on all 215 pairs fell from 1.057 to 1.027. Only the final adapter was saved. [Training log](results/training_loss.csv)

![Training loss across 200 optimizer steps with validation at steps 100 and 200.](results/training_loss.png)

### Five held-out examples

These examples illustrate different failure modes and recoveries. The IDs retain the **source** split name. All five belong to the project's test set. Questions, references and outputs follow the [prediction file](results/predictions.csv).

| Question and sample ID | Reference | Baseline | LoRA | LoRA + RAG |
|---|---|---|---|---|
| is this a ct image?<br>`vqarad-train-0128` | yes | Yes, this is a computed tomography (ct) image. | yes | yes |
| is the bowel distended?<br>`vqarad-train-0856` | no | Yes. | no | no |
| is this an mri or a ct scan?<br>`vqarad-test-0086` | mri | mri. | ct scan. | mri. |
| blunting of the costophrenic angles indicate what condition?<br>`vqarad-train-0151` | pleural effusion | Congenital diaphragmatic hernia. | pleural effusion. | jaundice |
| what part of the liver is the mass located in?<br>`vqarad-train-0780` | left hepatic lobe | Right lobe | right lobe. | the right hepatic lobe. |

- **0128 and 0856** distinguish a formatting gain from a changed answer. The first baseline already starts with “Yes”. On the second question, LoRA reverses the answer. BM25 found no match for 0856.
- **0086** recovers the reference after retrieving the MRI and CT passages (`m45991-p008`, `m45991-p005`). The baseline also answered correctly.
- **0151** shows a lexical mismatch. All three passages matched only *angles*. They discuss the gallbladder, compact bone and colon. The top passage uses *angles* as a verb. With this context, the model lost a correct LoRA answer.
- **0780** exposes a scoring limitation. Adding *hepatic* increased F1 from 0.400 to 0.571 even though every answer still says *right* and the reference says *left*.

## 7. Discussion

**How much of the binary gain reflects format?** LoRA gained 57 exact matches and lost 7. In 42 of those 57 gains, the baseline already began with the reference word and continued with an explanation. This observation helps interpret the original score. All three runs retained the full-answer rule. On non-binary questions, 35 scores rose and 50 fell.

**When did retrieval help?** BM25 returned context for 394 questions. The 58 fallback predictions matched LoRA exactly. Compared with LoRA, retrieval gained 12 binary matches and lost 52. Non-binary F1 rose on 15 questions and fell on 63. Generic anatomy passages can share vocabulary with a question without identifying the finding in a particular image. The comparison changes both context and instructions, so it cannot isolate their individual effects.

The training set is small, the model has limited capacity and a single image tile may obscure detail. Pixel grouping cannot establish patient independence. Pretraining overlap remains possible. The textbook has limited radiology coverage, and BM25 depends on word choice. Neither metric establishes diagnostic correctness or clinical safety. This educational experiment provides no clinical validation.

## 8. Conclusion

On this image split, LoRA produced the most exact yes/no matches. The original model achieved the highest non-binary word overlap. In the exploratory comparison, the fixed textbook retrieval setup lowered both averages relative to LoRA.

## 9. Reproduction

The recorded run used Windows, Python 3.12.3 and a project virtual environment that reused compatible packages. [experiment_config.json](results/experiment_config.json) records exact commands, revisions, hashes, prompts and resource measurements. The project identifier and checksums in that file describe the original local run, before the release edits to the two Markdown files and the privacy redactions in the predictions CSV. [requirements.txt](requirements.txt) pins the main dependencies.

### Check the saved results on CPU

Use PowerShell in the project root with Python 3.12. In a fresh copy, set up an isolated environment. If the project environment already exists, reuse it and skip installation. The environment variables below apply to this shell only.

```powershell
New-Item -ItemType Directory -Force -Path .\temp\tmp, .\temp\pip | Out-Null
$env:TEMP = (Resolve-Path .\temp\tmp).Path
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = (Resolve-Path .\temp\pip).Path
$env:PYTHONIOENCODING = "utf-8"
python -B -m venv .\temp\venv
$py = ".\temp\venv\Scripts\python.exe"
& $py -m pip install numpy==1.26.4 pandas==2.2.2 matplotlib==3.9.2 Pillow==10.4.0
```

The following commands read the local CSV files. They need no images, weights or network access.

```powershell
$py = ".\temp\venv\Scripts\python.exe"
& $py -B -s -u .\03_evaluation.py --verify-scores
& $py -B -s -u .\03_evaluation.py --plot-loss
& $py -B -s -u .\03_evaluation.py --plot-performance
```

### Repeat training and inference on a CUDA GPU

Use a fresh project copy to preserve the original CSVs and figures. Continue in the same shell after environment setup. The first run needs network access for the pinned data, model and textbook modules. The scripts direct project caches and adapters to `temp/`.

```powershell
& $py -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r .\requirements.txt
& $py -B -s -u .\01_data_preparation.py
& $py -B -s -u .\02_finetune.py --smoke
& $py -B -s -u .\02_finetune.py --formal
& $py -B -s -u .\04_rag.py --build
& $py -B -s -u .\03_evaluation.py --evaluate
& $py -B -s -u .\03_evaluation.py --plot-loss
& $py -B -s -u .\03_evaluation.py --plot-performance
```

The smoke adapter is separate. Formal training starts from the original base and stops if a formal adapter already exists. The included knowledge base also works directly without rebuilding. A new fit can yield different weights and scores. The recorded configuration describes the original run. Keep the new run's `temp/formal/metrics.json` with its adapter for verification. Recreating the adapted model after removing the weights requires retraining.

## 10. References

- [Lau et al., VQA-RAD](https://www.nature.com/articles/sdata2018251) and [Murphy, Med-Idefics](https://cs231n.stanford.edu/2024/papers/med-idefics-a-two-stage-fine-tuning-approach-for-enhanced-medica.pdf)
- [Hu et al., LoRA](https://arxiv.org/abs/2106.09685), [SmolVLM model card](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) and [Hugging Face fine-tuning cookbook](https://huggingface.co/learn/cookbook/fine_tuning_smol_vlm_sft_trl)
- [Lewis et al., RAG](https://arxiv.org/abs/2005.11401), [Xia et al., MMed-RAG](https://arxiv.org/abs/2410.13085) and [Karim and Uzuner, MasonNLP](https://aclanthology.org/2025.clinicalnlp-1.10/)
- [Robertson and Zaragoza, BM25](https://doi.org/10.1561/1500000019) and [rank_bm25](https://github.com/dorianbrown/rank_bm25)
- Betts et al., *Anatomy and Physiology 2e*, OpenStax, Rice University. Selected and reformatted excerpts from the [pinned 2022 source](https://github.com/openstax/osbooks-anatomy-physiology/tree/97c439eee32b58f83e4461966c77e03e8a679c7e) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [credits, changes and code sources](references.md).
