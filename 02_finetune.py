"""Run the 20-example smoke test or a fresh 800-example VQA-RAD LoRA fit."""

import argparse
import gc
import hashlib
import json
import math
import re
from importlib import import_module
from time import perf_counter

# Configure project-local caches before importing Transformers or PyTorch.
data = import_module("01_data_preparation")

import pandas as pd
import torch
from datasets import concatenate_datasets
from peft import LoraConfig, PeftModel
from PIL import ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed
from trl import SFTConfig, SFTTrainer

PLAN = data.PLAN
MODEL = PLAN["model"]
TRAIN = PLAN["training"]
TEMP = data.ROOT / "temp"
BASE_PROMPT = (
    "Answer the medical question based on the image.\n"
    "Provide a short and direct answer.\n\nQuestion: {question}"
)


def load_manifest():
    path = data.RESULTS / "split_manifest.csv"
    config = json.loads((data.RESULTS / "experiment_config.json").read_text(encoding="utf-8"))
    manifest = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(manifest).hexdigest() != config["phase_1"]["verification"]["sha256"][path.name]:
        raise ValueError("The manifest does not match the verified Phase 1 split")
    frame = pd.read_csv(path)
    if not frame.loc[frame.selected_train, "split"].eq("train").all():
        raise ValueError("Training selection outside the training split")
    if not frame.loc[frame.selected_smoke, "selected_train"].all():
        raise ValueError("Smoke selection outside the training selection")
    return frame


def select_rows(dataset, rows):
    """Source indices refer to the original Hub splits, not the experiment splits."""
    parts = [dataset[name].select(group.source_index.tolist())
             for name, group in rows.groupby("source_split", sort=False)]
    return concatenate_datasets(parts)


def load_processor():
    processor = AutoProcessor.from_pretrained(MODEL["id"], revision=MODEL["revision"], use_fast=True)
    processor.image_processor.do_image_splitting = False
    processor.image_processor.size = {"longest_edge": 512}
    processor.tokenizer.padding_side = "right"
    return processor


def load_base():
    return AutoModelForImageTextToText.from_pretrained(
        MODEL["id"], revision=MODEL["revision"], use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation=MODEL["attention"],
    ).to("cuda")


def prepare_image(image):
    return ImageOps.pad(data.decode_rgb(image), (512, 512), color="black")


def render(processor, prompt, answer=None):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    if answer is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=answer is None)


def encode(processor, texts, images):
    return processor(text=texts, images=images, padding=True, add_special_tokens=False, return_tensors="pt")


@torch.inference_mode()
def generate_answers(model, processor, images, prompts):
    """Greedy decoding for one image per prompt, without reference answers."""
    model.eval()
    texts = [render(processor, prompt) for prompt in prompts]
    inputs = encode(processor, texts, [[prepare_image(image)] for image in images])
    if not inputs["attention_mask"][:, -1].all():
        raise ValueError("Decoder-only generation requires left padding for unequal prompts")
    if not inputs["input_ids"].eq(processor.image_token_id).sum(1).eq(processor.image_seq_len).all():
        raise ValueError("Expected one image tile per prompt")
    inputs = inputs.to(device="cuda", dtype=torch.bfloat16)
    generated = model.generate(
        **inputs, do_sample=PLAN["evaluation"]["do_sample"],
        max_new_tokens=PLAN["evaluation"]["max_new_tokens"], num_beams=1, use_cache=True,
    )
    new_ids = generated[:, inputs["input_ids"].shape[1]:]
    return [processor.decode(ids, skip_special_tokens=True).strip() for ids in new_ids]


def generate_answer(model, processor, image, prompt):
    return generate_answers(model, processor, [image], [prompt])[0]


class AnswerCollator:
    """Supervise only the assistant answer, excluding both the prompt and the closing marker."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, examples):
        p = self.processor
        prompts = [BASE_PROMPT.format(question=data.clean_text(x["question"])) for x in examples]
        answers = [data.clean_text(x["answer"]) for x in examples]
        images = [[prepare_image(x["image"])] for x in examples]
        prefix = encode(p, [render(p, q) for q in prompts], images)
        batch = encode(p, [render(p, q, a) for q, a in zip(prompts, answers)], images)
        labels = torch.full_like(batch["input_ids"], -100)
        for i, answer in enumerate(answers):
            # Count after image expansion, then check that tokenization preserved the prefix.
            start = int(prefix["attention_mask"][i].sum())
            ids = batch["input_ids"][i]
            if not torch.equal(ids[:start], prefix["input_ids"][i, :start]):
                raise ValueError("Prompt and answer token boundaries do not align")
            end = ids.tolist().index(p.tokenizer.eos_token_id, start)
            span = ids[start:end]
            if not answer or p.decode(span, clean_up_tokenization_spaces=False).strip() != answer:
                raise ValueError("Supervised tokens do not decode to the clean reference")
            labels[i, start:end] = span
        batch["labels"] = labels
        return batch


def check_masks(collator, samples):
    # Use one padded CPU batch to exercise padding even though training uses batch size 1.
    batch = collator([samples[i] for i in range(len(samples))])
    ids, mask = batch["input_ids"], batch["labels"].ne(-100)
    p = collator.processor
    padding = batch["attention_mask"].eq(0)
    special = torch.isin(ids, torch.tensor(p.tokenizer.all_special_ids))
    if mask[padding | special].any() or not mask.any(dim=1).all():
        raise ValueError("An answer is missing or a special token contributes to loss")
    if not ids.eq(p.image_token_id).sum(dim=1).eq(p.image_seq_len).all():
        raise ValueError("Expected exactly one image tile per sample")
    return {"samples": len(samples), "supervised_tokens": int(mask.sum()),
            "image_tokens": int(ids.eq(p.image_token_id).sum()), "padding_tokens": int(padding.sum())}


def make_trainer(base, processor, collator, train, validation, output_dir):
    base.config.use_cache = False
    adapter = LoraConfig(
        task_type="CAUSAL_LM", target_modules=TRAIN["target_modules_regex"],
        r=TRAIN["r"], lora_alpha=TRAIN["alpha"], lora_dropout=TRAIN["dropout"], bias=TRAIN["bias"],
    )
    args = SFTConfig(
        output_dir=str(output_dir), seed=PLAN["seed"], data_seed=PLAN["seed"],
        num_train_epochs=TRAIN["epochs"], learning_rate=TRAIN["learning_rate"],
        per_device_train_batch_size=TRAIN["train_batch_size"],
        per_device_eval_batch_size=TRAIN["eval_batch_size"],
        gradient_accumulation_steps=TRAIN["gradient_accumulation_steps"],
        bf16=True, optim="adamw_torch", gradient_checkpointing=TRAIN["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": TRAIN["use_reentrant"]},
        max_length=TRAIN["max_length"], packing=TRAIN["packing"],
        dataset_kwargs={"skip_prepare_dataset": True}, remove_unused_columns=False,
        dataloader_num_workers=TRAIN["dataloader_num_workers"], label_names=["labels"],
        logging_steps=1, logging_nan_inf_filter=False, eval_strategy=TRAIN["eval_strategy"],
        prediction_loss_only=True, save_strategy=TRAIN["save_strategy"], report_to="none",
        push_to_hub=False, disable_tqdm=True,
    )
    return SFTTrainer(
        model=base, args=args, train_dataset=train, eval_dataset=validation,
        processing_class=processor, data_collator=collator, peft_config=adapter,
    )


def adapter_state(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if ".lora_" in name}


def check_trainable(model):
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    expected = r"base_model\.model\." + TRAIN["target_modules_regex"] + r"\.lora_[AB]\.default\.weight"
    if len(trainable) != 2 * 32 * 4 or any(not re.fullmatch(expected, name) for name in trainable):
        raise ValueError("Expected LoRA A/B matrices only on the 128 text attention projections")
    count, total = model.get_nb_trainable_parameters()
    return {"total": total, "trainable": count, "percent": 100 * count / total}


def start_measurement():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return perf_counter()


def finish_measurement(start):
    torch.cuda.synchronize()
    return {
        "seconds": round(perf_counter() - start, 3),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 2),
    }


def loss_table(steps, evaluations):
    """Keep one row per update. Validation loss is observed only at epoch ends."""
    table = pd.DataFrame(steps)[["step", "epoch", "loss", "grad_norm", "learning_rate"]]
    table = table.rename(columns={"loss": "train_loss"})
    table["validation_loss"] = table.step.map({x["step"]: x["eval_loss"] for x in evaluations})
    return table


def run_training(smoke):
    folder = TEMP / ("smoke" if smoke else "formal")
    adapter_dir = folder / "adapter"
    if not smoke and (adapter_dir / "adapter_model.safetensors").exists():
        raise FileExistsError("A formal adapter already exists. Refusing to overwrite it.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("A CUDA GPU with native BF16 support is required for this configuration")
    set_seed(PLAN["seed"])
    frame = load_manifest()
    dataset = data.load_vqa_rad()
    rows = frame[frame.selected_smoke if smoke else frame.selected_train]
    samples = select_rows(dataset, rows)
    validation = select_rows(dataset, frame[frame.split == "validation"])
    if len(samples) != data.DATA["smoke_examples" if smoke else "train_examples"]:
        raise ValueError("Unexpected sample count")

    processor = load_processor()
    collator = AnswerCollator(processor)
    report = {"gpu": torch.cuda.get_device_name(), "train_examples": len(samples),
              "train_images": int(rows.image_id.nunique())}
    print("Run:", folder.name, report, flush=True)
    if smoke:
        report["mask_check"] = check_masks(collator, samples)
        first = samples[0]
        prompt = BASE_PROMPT.format(question=data.clean_text(first["question"]))

    # Each mode starts from the pinned base. The smoke adapter is never a training input.
    started = start_measurement()
    base = load_base()
    report["base_parameters"] = sum(p.numel() for p in base.parameters())
    if smoke:
        prediction = generate_answer(base, processor, first["image"], prompt)
        report["load_and_inference"] = finish_measurement(started)
        report["example"] = {"sample_id": rows.iloc[0].sample_id, "base_prediction": prediction}
        print("Before training:", prediction, flush=True)

    trainer = make_trainer(base, processor, collator, samples, validation, folder)
    report["parameters"] = check_trainable(trainer.model)
    initial = adapter_state(trainer.model)
    # PEFT's default initialization makes every LoRA update B @ A zero.
    zero_b = sum(v.count_nonzero().item() == 0 for k, v in initial.items() if ".lora_B." in k)
    if zero_b != 128:
        raise RuntimeError("Expected 128 freshly initialized zero LoRA B matrices")
    report["zero_initialized_b_matrices"] = zero_b
    print("LoRA parameters:", report["parameters"], "Zero B matrices:", zero_b, flush=True)
    started = start_measurement()
    result = trainer.train(resume_from_checkpoint=False)
    report["train_including_validation"] = finish_measurement(started)
    history = trainer.state.log_history
    steps = [x for x in history if "loss" in x]
    losses = [x["loss"] for x in steps]
    norms = [x["grad_norm"] for x in steps]
    evaluations = [x for x in history if "eval_loss" in x]
    val_losses = [x["eval_loss"] for x in evaluations]
    batch = TRAIN["train_batch_size"] * TRAIN["gradient_accumulation_steps"]
    expected_steps = TRAIN["epochs"] * math.ceil(len(samples) / batch)
    if result.global_step != expected_steps or len(steps) != expected_steps or len(val_losses) != TRAIN["epochs"]:
        raise RuntimeError("Incomplete training or validation")
    if not all(math.isfinite(x) for x in losses + norms + val_losses) or max(norms) <= 0:
        raise RuntimeError("Invalid loss or gradient norm")
    trained = adapter_state(trainer.model)
    changed = sum(not torch.equal(value, initial[key]) for key, value in trained.items())
    if not changed or not all(torch.isfinite(value).all() for value in trained.values()):
        raise RuntimeError("LoRA updates are missing or non-finite")
    report.update({
        "steps": result.global_step, "mean_train_loss": result.training_loss,
        "changed_adapter_tensors": changed,
        "validation_examples_per_epoch": len(validation), "validation_losses": val_losses,
        "gradient_checkpointing": base.is_gradient_checkpointing,
    })

    trainer.model.save_pretrained(adapter_dir, safe_serialization=True, save_embedding_layers=False)
    if smoke:
        report.update({"step_losses": losses, "gradient_norms": norms})
        answer = generate_answer(trainer.model, processor, first["image"], prompt)
    else:
        table = loss_table(steps, evaluations)
        table.to_csv(data.RESULTS / "training_loss.csv", index=False, lineterminator="\n")
        report["epoch_train_loss"] = table.groupby(table.epoch.apply(math.ceil)).train_loss.mean().tolist()
        report["validation_seconds"] = [x["eval_runtime"] for x in evaluations]
        report["validation_steps"] = [x["step"] for x in evaluations]
        report["gradient_norm_range"] = [min(norms), max(norms)]

    del trainer, base
    gc.collect()
    started = start_measurement()
    reloaded = PeftModel.from_pretrained(load_base(), adapter_dir, is_trainable=False)
    restored = adapter_state(reloaded)
    if trained.keys() != restored.keys() or any(not torch.equal(trained[k], restored[k]) for k in trained):
        raise RuntimeError("Reloaded weights differ from the trained adapter")
    if smoke:
        repeated = generate_answer(reloaded, processor, first["image"], prompt)
        report["reload_and_inference"] = finish_measurement(started)
        if not answer or answer != repeated:
            raise RuntimeError("Generation failed the reload check")
        report["example"].update({"lora_prediction": answer, "reloaded_prediction": repeated})
    report["matching_reloaded_tensors"] = len(restored)
    report["adapter_sha256"] = hashlib.sha256((adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest()
    metrics = json.dumps(report, indent=2, ensure_ascii=False)
    (folder / "metrics.json").write_text(metrics + "\n", encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Use only the 20 smoke examples")
    mode.add_argument("--formal", action="store_true", help="Train a fresh adapter on all 800 selected examples")
    run_training(parser.parse_args().smoke)
