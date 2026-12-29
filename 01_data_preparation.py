"""Audit the pinned VQA-RAD release and make an image-disjoint split."""

import hashlib
import json
import os
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PLAN = json.loads((RESULTS / "experiment_config.json").read_text(encoding="utf-8"))["plan"]
DATA = PLAN["dataset"]

# Hub and Datasets read cache settings when they are first imported.
for name, relative_path in PLAN["process_env_relative_paths"].items():
    path = ROOT / relative_path
    path.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(path)
os.environ.update(PLAN["process_env_flags"])

import numpy as np
import pandas as pd
from PIL import ImageOps


def load_vqa_rad():
    """Download only the two pinned Parquet files. Reuse the local cache on reruns."""
    # CSV verification and plotting can run without Hugging Face or PyTorch.
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    files = {}
    for split, info in DATA["source_files"].items():
        files[split] = hf_hub_download(
            DATA["id"], info["path"], repo_type="dataset", revision=DATA["revision"], token=False
        )
        with open(files[split], "rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"Unexpected file content for {split}")
    return load_dataset("parquet", data_files=files)


def clean_text(text):
    return " ".join(text.split()) if isinstance(text, str) else ""


def normalize_answer(text):
    """For binary grouping and later evaluation only. Preserve training answers."""
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


def decode_rgb(image):
    return ImageOps.exif_transpose(image).convert("RGB")


def image_id(image):
    rgb = decode_rgb(image)
    digest = hashlib.sha256(struct.pack(">II", *rgb.size))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def inspect_rows(dataset):
    rows = []
    for source in ("train", "test"):
        split = dataset[source]
        if not {"image", "question", "answer"}.issubset(split.column_names):
            raise ValueError(f"Missing required columns in {source}")
        for index in range(len(split)):
            sample_id = f"vqarad-{source}-{index:04d}"
            try:
                row = split[index]
                if row["image"] is None:
                    raise ValueError("Missing image")
                identifier = image_id(row["image"])
            except (OSError, ValueError, SyntaxError) as error:
                raise ValueError(f"Invalid image in {sample_id}") from error
            question, answer = clean_text(row["question"]), clean_text(row["answer"])
            if not question or not normalize_answer(answer):
                raise ValueError(f"Missing question or answer in {sample_id}")
            binary = normalize_answer(answer) in {"yes", "no"}
            rows.append({
                "sample_id": sample_id, "source_split": source, "source_index": index,
                "image_id": identifier, "question_type": "binary" if binary else "non_binary",
                "question": question, "answer": answer,
            })

    frame = pd.DataFrame(rows)
    if not frame.sample_id.is_unique:
        raise ValueError("Duplicate sample IDs")
    duplicates = frame.duplicated(["image_id", "question", "answer"]).sum()
    conflicts = (frame.groupby(["image_id", "question"]).answer.nunique() > 1).sum()
    print(f"Duplicate image/question/answer rows: {duplicates}, conflicting answers: {conflicts}")
    if duplicates or conflicts:
        raise ValueError("Inspect duplicated or conflicting annotations before splitting")
    # Identical wording on different images is valid and is retained.
    print("Repeated question/answer texts beyond the first:", frame.duplicated(["question", "answer"]).sum())
    return frame


def stratified_ids(frame, size, rng):
    """Round the binary quota once and allocate the remaining places to non-binary."""
    if not 0 < size <= len(frame):
        raise ValueError(f"Cannot select {size} samples from {len(frame)} rows")
    binary = frame.question_type.eq("binary")
    count = round(size * int(binary.sum()) / len(frame))
    selected = rng.choice(frame.index[binary], count, replace=False)
    others = rng.choice(frame.index[~binary], size - count, replace=False)
    return np.concatenate([selected, others])


def assign_splits(frame):
    rng = np.random.default_rng(PLAN["seed"])
    images = sorted(frame.image_id.unique())
    rng.shuffle(images)
    fractions = DATA["image_split_fractions"]
    n_train = round(len(images) * fractions["train"])
    n_val = round(len(images) * fractions["validation"])
    groups = {
        "train": images[:n_train],
        "validation": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:],
    }
    frame["split"] = frame.image_id.map({key: group for group, ids in groups.items() for key in ids})
    if frame.split.isna().any() or frame.groupby("image_id").split.nunique().max() != 1:
        raise ValueError("Incomplete split or image leakage")

    train = frame[frame.split == "train"]
    selected = stratified_ids(train, DATA["train_examples"], rng)
    frame["selected_train"] = frame.index.isin(selected)
    smoke = stratified_ids(frame[frame.selected_train], DATA["smoke_examples"], rng)
    frame["selected_smoke"] = frame.index.isin(smoke)
    return frame


def summarize(frame):
    def counts(name, subset):
        binary = int(subset.question_type.eq("binary").sum())
        return {
            "subset": name, "images": subset.image_id.nunique(), "qa_pairs": len(subset),
            "binary": binary, "non_binary": len(subset) - binary,
            "binary_pct": round(100 * binary / len(subset), 2),
        }

    source_train = frame[frame.source_split == "train"]
    source_test = frame[frame.source_split == "test"]
    shared = set(source_train.image_id) & set(source_test.image_id)
    print("Original train/test shared images:", len(shared))
    print("Original test rows on shared images:", int(source_test.image_id.isin(shared).sum()))
    rows = [counts("all", frame), counts("original_train", source_train), counts("original_test", source_test)]
    for split in ("train", "validation", "test"):
        rows.append(counts(split, frame[frame.split == split]))
    rows.append(counts("selected_train", frame[frame.selected_train]))
    rows.append(counts("selected_smoke", frame[frame.selected_smoke]))
    return pd.DataFrame(rows)


def main():
    frame = assign_splits(inspect_rows(load_vqa_rad()))
    summary = summarize(frame)
    print(summary.to_string(index=False))
    # Rebuild examples from the pinned source rows without exporting images or QA text.
    manifest = frame.drop(columns=["question", "answer"])
    manifest.to_csv(RESULTS / "split_manifest.csv", index=False, lineterminator="\n")
    summary.to_csv(RESULTS / "data_summary.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
