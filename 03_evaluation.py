"""Evaluate three paired VQA conditions, verify saved scores or render the figures."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from importlib import import_module

data = import_module("01_data_preparation")  # Set project-local caches first.

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = data.PLAN["evaluation"]["arms"]
KEYS = ("baseline", "lora", "lora_rag")
PREDICTIONS = data.RESULTS / "predictions.csv"
SUMMARY = data.RESULTS / "evaluation_results.csv"


def token_f1(prediction, reference):
    """Mean scoring uses one multiset overlap per example, counting repeated words."""
    pred = data.normalize_answer(prediction).split()
    ref = data.normalize_answer(reference).split()
    if not ref:
        raise ValueError("Empty references must be excluded before scoring")
    overlap = sum((Counter(pred) & Counter(ref)).values())
    return 2 * overlap / (len(pred) + len(ref))


def score_answer(prediction, reference):
    ref = data.normalize_answer(reference)
    if ref in {"yes", "no"}:
        return int(data.normalize_answer(prediction) == ref)
    return token_f1(prediction, reference)


def score_predictions(frame):
    """Attach one applicable score per prediction and summarize paired differences."""
    expected = pd.read_csv(data.RESULTS / "split_manifest.csv")
    check = ["sample_id", "image_id", "question_type"]
    if not frame[check].equals(expected.loc[expected.split == "test", check].reset_index(drop=True)):
        raise ValueError("Predictions do not match the full test manifest in order")
    refs = frame.reference_answer.map(data.normalize_answer)
    binary = frame.question_type.eq("binary")
    if not refs.isin(["yes", "no"]).equals(binary):
        raise ValueError("Question type disagrees with the normalized reference")
    valid = refs.ne("")
    rows = []
    for arm, key in zip(ARMS, KEYS, strict=True):
        frame[f"{key}_score"] = [
            score_answer(pred, ref) if ref else float("nan")
            for pred, ref in zip(frame[f"{key}_prediction"], refs)
        ]
        scores = frame[f"{key}_score"]
        exact, f1 = scores[valid & binary], scores[valid & ~binary]
        rows.append({"model": arm, "binary_n": len(exact), "binary_correct": int(exact.sum()),
                     "accuracy": exact.mean(), "non_binary_n": len(f1), "token_f1": f1.mean()})
    summary = pd.DataFrame(rows)
    summary["compared_with"] = summary.model.shift(fill_value="none")
    for metric in ("accuracy", "token_f1"):
        summary[f"delta_{metric}"] = summary[metric].diff()
    return summary


def rescore():
    """Check the saved scores without loading model weights or images."""
    frame = pd.read_csv(PREDICTIONS, keep_default_na=False)
    saved = frame[[f"{key}_score" for key in KEYS]].copy()
    summary = score_predictions(frame)
    pd.testing.assert_frame_equal(saved, frame[saved.columns], check_dtype=False, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(pd.read_csv(SUMMARY), summary, check_dtype=False, atol=1e-12, rtol=0)
    print(summary.to_string(index=False))
    return summary


def prepare_test(ft, rag, processor):
    manifest = ft.load_manifest()
    test = manifest[manifest.split == "test"].reset_index(drop=True)
    if set(test.image_id) & set(manifest.loc[manifest.split != "test", "image_id"]):
        raise ValueError("A test image also occurs in training or validation")
    sources = data.load_vqa_rad()
    inputs = {k: v.select_columns(["image", "question"]) for k, v in sources.items()}
    images, records = {}, []
    retriever = rag.MedicalRetriever()
    for row in test.itertuples():
        sample = inputs[row.source_split][row.source_index]
        if data.image_id(sample["image"]) != row.image_id:
            raise ValueError(f"Image mismatch for {row.sample_id}")
        images.setdefault(row.image_id, sample["image"])
        question = data.clean_text(sample["question"])
        prompt, hits = retriever.augment(question, processor.tokenizer)
        context_ids = processor.tokenizer.encode(rag.context_text(hits), add_special_tokens=False)
        records.append({
            "sample_id": row.sample_id, "image_id": row.image_id, "question": question,
            "base_prompt": ft.BASE_PROMPT.format(question=question), "rag_prompt": prompt,
            "rag_doc_count": len(hits), "rag_context_tokens": len(context_ids),
            "rag_hits": json.dumps(hits, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        })
    return pd.DataFrame(records), images, test, sources


def make_batches(frame, size):
    # Keep fallback prompts together so LoRA and LoRA + RAG get identical padding there.
    has_context = frame.rag_doc_count.gt(0)
    batches = []
    for group in (has_context, ~has_context):
        indices = frame.index[group].tolist()
        batches.extend(indices[i:i + size] for i in range(0, len(indices), size))
    return batches


def predict(ft, model, processor, frame, images, batches, arm, prompt_column):
    predictions = [None] * len(frame)
    start = ft.start_measurement()
    count = 0
    for step, indices in enumerate(batches, 1):
        batch = frame.loc[indices]
        answers = ft.generate_answers(model, processor, [images[key] for key in batch.image_id],
                                      batch[prompt_column].tolist())
        for i, answer in zip(indices, answers, strict=True):
            predictions[i] = answer
        count += len(answers)
        if step == 1 or step % 5 == 0 or step == len(batches):
            print(f"{arm}  {count}/{len(frame)}", flush=True)
    if any(answer is None for answer in predictions):
        raise ValueError("Missing model output")
    print(arm, ft.finish_measurement(start), flush=True)
    return predictions


def verify_adapter(adapter, config):
    """Check the original weights or the reloaded weights of a fresh formal run."""
    weights = adapter / "adapter_model.safetensors"
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if digest == config["phase_3"]["sha256"][weights.name]:
        return
    # A repeat fit on a different device can yield different weights.
    report = json.loads((adapter.parent / "metrics.json").read_text(encoding="utf-8"))
    if (report.get("adapter_sha256") != digest
            or report.get("train_examples") != data.DATA["train_examples"]
            or report.get("matching_reloaded_tensors") != 256):
        raise ValueError("Weights do not match a verified formal training run")
    print("Evaluating a new formal run with adapter SHA-256", digest, flush=True)


def evaluate():
    ft = import_module("02_finetune")
    rag = import_module("04_rag")
    config = rag.CONFIG
    adapter = ft.TEMP / "formal" / "adapter"
    verify_adapter(adapter, config)
    script = (data.ROOT / "04_rag.py").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(script).hexdigest() != config["phase_4"]["rag_script_sha256"]:
        raise ValueError("Retrieval code differs from Phase 4")
    if ft.BASE_PROMPT != rag.BASE_PROMPT or rag.RAG_PROMPT != config["phase_4"]["retrieval"]["rag_prompt"]:
        raise ValueError("The evaluation prompts have changed")

    print("Start", datetime.now().astimezone().isoformat(timespec="seconds"), flush=True)
    ft.set_seed(data.PLAN["seed"])
    processor = ft.load_processor()
    processor.tokenizer.padding_side = "left"
    frame, images, test, sources = prepare_test(ft, rag, processor)
    batches = make_batches(frame, config["phase_5"]["protocol"]["batch_size"])
    print(f"Test set: {len(frame)} pairs, {len(images)} images, {len(batches)} batches", flush=True)

    # Finish the unmodified baseline before attaching the single frozen adapter.
    model = ft.load_base().eval()
    for arm, key in zip(ARMS, KEYS, strict=True):
        if key == "lora":
            model = ft.PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
            if any(p.requires_grad for p in model.parameters()) or len(ft.adapter_state(model)) != 256:
                raise ValueError("Expected the frozen formal adapter")
        column = "rag_prompt" if key == "lora_rag" else "base_prompt"
        outputs = predict(ft, model, processor, frame, images, batches, arm, column)
        frame[f"{key}_prediction"] = outputs

    # Only access reference answers after all three conditions have generated outputs.
    answers = {k: v.select_columns(["answer"]) for k, v in sources.items()}
    frame["reference_answer"] = [
        data.clean_text(answers[r.source_split][r.source_index]["answer"]) for r in test.itertuples()
    ]
    frame["question_type"] = test.question_type
    summary = score_predictions(frame)
    columns = ["sample_id", "image_id", "question_type", "question", "reference_answer"]
    for key in KEYS:
        columns.extend([f"{key}_prediction", f"{key}_score"])
    columns.extend(["rag_doc_count", "rag_context_tokens", "rag_hits"])
    frame[columns].to_csv(PREDICTIONS, index=False, lineterminator="\n")
    summary.to_csv(SUMMARY, index=False, lineterminator="\n")
    print(summary.to_string(index=False))
    print("Finish", datetime.now().astimezone().isoformat(timespec="seconds"))


def plot_performance():
    """Plot the verified paired scores on two full scales with separate denominators."""
    scores = rescore()
    manifest = pd.read_csv(data.RESULTS / "split_manifest.csv")
    test = manifest.loc[manifest.split == "test"]
    ink, slate = "#172F45", "#475F73"
    colors = ["#6792AE", "#075A78", "#BC4920"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.1))
    fig.subplots_adjust(left=0.09, right=0.975, bottom=0.13, top=0.66, wspace=0.23)
    fig.text(0.09, 0.90, "VQA-RAD test performance", fontsize=19, weight="bold", color=ink)
    fig.text(0.09, 0.835,
             f"SmolVLM-500M-Instruct   /   {len(test)} questions   /   {test.image_id.nunique()} held-out images",
             fontsize=10.5, color=slate)

    panels = [
        ("Accuracy", f"{scores.binary_n.iloc[0]} binary questions", scores.accuracy, ".2%", ".0%"),
        ("Token-level F1", f"{scores.non_binary_n.iloc[0]} non-binary questions", scores.token_f1, ".4f", ".1f"),
    ]
    for ax, (title, cohort, values, label_fmt, tick_fmt) in zip(axes, panels):
        ax.text(0, 1.15, title, transform=ax.transAxes, fontsize=13, color=ink, weight="bold")
        ax.text(0, 1.05, cohort, transform=ax.transAxes, fontsize=10, color=slate)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E9EE", linewidth=0.8)
        bars = ax.bar(scores.model, values, width=0.61, color=colors)
        ax.bar_label(bars, labels=[format(v, label_fmt) for v in values], padding=5,
                     fontsize=11, weight="bold", color=ink,
                     bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ticks = [i / 5 for i in range(6)]
        ax.set_yticks(ticks, [format(v, tick_fmt) for v in ticks])
        ax.set_ylim(0, 1)
        ax.tick_params(axis="y", length=0, colors=slate, pad=7, labelsize=9)
        ax.tick_params(axis="x", length=0, colors=ink, pad=8, labelsize=10)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#B2C4D0")
    fig.savefig(data.RESULTS / "performance_comparison.png", dpi=170, facecolor="white")
    plt.close(fig)


def plot_training_loss():
    log = pd.read_csv(data.RESULTS / "training_loss.csv")
    val = log.dropna(subset=["validation_loss"])
    if len(val) != data.PLAN["training"]["epochs"]:
        raise ValueError("Expected one validation loss per completed epoch")

    fig, ax = plt.subplots(figsize=(10, 5.4))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.74, bottom=0.15)
    ink, slate, orange = "#172F45", "#475F73", "#BC4920"
    fig.text(0.09, 0.91, "LoRA training loss", fontsize=19, weight="bold", color=ink)
    fig.text(0.09, 0.85, "SmolVLM-500M-Instruct   /   VQA-RAD   /   800 training pairs   /   2 epochs",
             fontsize=10.5, color=slate)

    ax.grid(axis="y", color="#E2E9EE", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.plot(log.step, log.train_loss, color="#98BED4", lw=1.1, label="Training by step")
    ax.plot(log.step, log.train_loss.rolling(10).mean(), color="#075A78", lw=2.3,
            label="Trailing 10-step mean")
    for step in val.step.iloc[:-1]:
        ax.axvline(step, color=slate, linestyle="--", lw=0.9, alpha=0.65)
    ax.scatter(val.step, val.validation_loss, zorder=4, s=65, color=orange,
               edgecolors="white", label="Validation at epoch end")
    for point in val.itertuples():
        ax.annotate(f"{point.validation_loss:.3f}", (point.step, point.validation_loss),
                    xytext=(-4, -26), textcoords="offset points", va="top", ha="right", color=orange,
                    fontsize=11, weight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xlim(0, log.step.max() + 2)
    ax.set_ylim(0, max(log.train_loss.max(), val.validation_loss.max()) * 1.12)
    ax.set_xlabel("Optimizer step", color=ink, labelpad=8)
    ax.set_ylabel("Cross-entropy loss", color=ink, labelpad=9)
    ax.tick_params(axis="both", length=0, colors=slate, pad=7)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#B2C4D0")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, ncol=3,
              labelcolor=ink, borderaxespad=0, handlelength=2.1)
    fig.savefig(data.RESULTS / "training_loss.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plot-loss", action="store_true", help="Render the loss curve only")
    mode.add_argument("--plot-performance", action="store_true", help="Verify and plot test performance")
    mode.add_argument("--evaluate", action="store_true", help="Run all three paired test conditions")
    mode.add_argument("--verify-scores", action="store_true", help="Rescore the saved CSV without a GPU")
    args = parser.parse_args()
    if args.evaluate:
        evaluate()
    elif args.verify_scores:
        rescore()
    elif args.plot_performance:
        plot_performance()
    else:
        plot_training_loss()
