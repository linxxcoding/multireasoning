from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from typing import Any

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoConfig,
    AutoProcessor,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

from .json_utils import atomic_write_json, ensure_dir
from .time_utils import is_timestamp_compact, now_timestamp_compact
from .vlm_infer import build_prompt, set_hf_mirror_env


@dataclass(frozen=True)
class TrainExample:
    image: Any
    prompt: str
    answer: str


def _load_train_split(parquet_path: str):
    return load_dataset("parquet", data_files={"train": parquet_path})["train"]


def _task_default_pixels(task: str) -> int:
    if task == "visual_openqa":
        return 200704
    return 501760


def _build_examples(ds, prompt_version: str) -> list[TrainExample]:
    items: list[TrainExample] = []
    for ex in ds:
        items.append(
            TrainExample(
                image=ex["image"],
                prompt=build_prompt(
                    prompt_version=prompt_version,
                    task="openqa",
                    language=ex.get("language", "unknown") or "unknown",
                    subject=ex.get("subject", "unknown") or "unknown",
                ),
                answer=str(ex.get("answer", "") or "").strip(),
            )
        )
    return items


class OpenQaQwenCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features: list[TrainExample]) -> dict[str, torch.Tensor]:
        full_texts: list[str] = []
        prompt_texts: list[str] = []
        images: list[Any] = []

        for item in features:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": item.image},
                        {"type": "text", "text": item.prompt},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": item.answer}],
                },
            ]
            prompt_messages = [messages[0]]
            full_texts.append(
                self.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
            prompt_texts.append(
                self.processor.apply_chat_template(
                    prompt_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            images.append(item.image)

        model_inputs = self.processor(
            text=full_texts,
            images=images,
            return_tensors="pt",
            padding=True,
        )
        prompt_inputs = self.processor(
            text=prompt_texts,
            images=images,
            return_tensors="pt",
            padding=True,
        )

        labels = model_inputs["input_ids"].clone()
        prompt_lengths = prompt_inputs["attention_mask"].sum(dim=1).tolist()
        for idx, prompt_len in enumerate(prompt_lengths):
            labels[idx, : int(prompt_len)] = -100
            labels[idx, model_inputs["attention_mask"][idx] == 0] = -100

        model_inputs["labels"] = labels
        return model_inputs


def _trainable_summary(model) -> dict[str, int]:
    total = 0
    trainable = 0
    for param in model.parameters():
        count = param.numel()
        total += count
        if param.requires_grad:
            trainable += count
    return {
        "num_parameters_total": total,
        "num_parameters_trainable": trainable,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a QLoRA adapter for ImageCLEF 2026 OpenQA.")
    ap.add_argument("--task", required=True, choices=["visual_openqa", "textual_openqa"])
    ap.add_argument("--train_parquet", required=True)
    ap.add_argument("--model_id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--out_root", default="outputs")
    ap.add_argument("--timestamp", default="")
    ap.add_argument("--run_name", default="")
    ap.add_argument("--prompt_version", default="prompt_fix_v1")
    ap.add_argument("--torch_dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--local_files_only", action="store_true")
    ap.add_argument("--max_pixels", type=int, default=0)
    ap.add_argument("--min_pixels", type=int, default=0)
    ap.add_argument("--max_train_samples", type=int, default=0)
    ap.add_argument("--num_train_epochs", type=float, default=2.0)
    ap.add_argument("--learning_rate", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--per_device_train_batch_size", type=int, default=1)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=8)
    ap.add_argument("--logging_steps", type=int, default=5)
    ap.add_argument("--save_strategy", default="epoch", choices=["no", "steps", "epoch"])
    ap.add_argument("--save_steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument(
        "--target_modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    args = ap.parse_args()

    timestamp = args.timestamp.strip() or now_timestamp_compact()
    if not is_timestamp_compact(timestamp):
        raise ValueError("timestamp must match YYYYMMDD_HHMMSS")
    run_name = args.run_name.strip() or f"{args.task}_qlora"
    output_dir = os.path.join(args.out_root, args.task, f"{timestamp}_{run_name}")
    ensure_dir(output_dir)

    set_hf_mirror_env()

    pixels = args.max_pixels or _task_default_pixels(args.task)
    processor = AutoProcessor.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
        max_pixels=pixels,
        min_pixels=args.min_pixels or None,
    )
    config = AutoConfig.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )

    if config.__class__.__name__ != "Qwen2_5_VLConfig":
        raise ValueError("This training script currently supports Qwen2.5-VL only.")

    from transformers.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

    compute_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.torch_dtype]
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        device_map="auto",
        trust_remote_code=True,
        config=config,
        local_files_only=args.local_files_only,
        quantization_config=quant_config,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model.enable_input_require_grads()

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=args.target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)

    ds = _load_train_split(args.train_parquet)
    if args.max_train_samples and args.max_train_samples > 0:
        ds = ds.select(range(min(args.max_train_samples, len(ds))))
    train_examples = _build_examples(ds, prompt_version=args.prompt_version)

    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=2,
        fp16=(args.torch_dtype == "float16"),
        bf16=(args.torch_dtype == "bfloat16"),
        dataloader_num_workers=0,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        report_to=[],
        optim="adamw_torch",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_examples,
        data_collator=OpenQaQwenCollator(processor),
    )
    train_result = trainer.train()

    adapter_dir = os.path.join(output_dir, "adapter")
    ensure_dir(adapter_dir)
    trainer.save_model(adapter_dir)
    processor.save_pretrained(adapter_dir)

    summary = {
        "task": args.task,
        "timestamp": timestamp,
        "run_name": run_name,
        "model_id": args.model_id,
        "train_parquet": os.path.abspath(args.train_parquet),
        "prompt_version": args.prompt_version,
        "max_pixels": pixels,
        "num_train_samples": len(train_examples),
        "training_args": {
            "num_train_epochs": args.num_train_epochs,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "torch_dtype": args.torch_dtype,
            "seed": args.seed,
        },
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": args.target_modules,
        },
        "quantization": {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": args.torch_dtype,
        },
        "trainable_summary": _trainable_summary(model),
        "adapter_dir": os.path.abspath(adapter_dir),
    }
    atomic_write_json(os.path.join(output_dir, "train_summary.json"), summary)
    atomic_write_json(
        os.path.join(output_dir, "train_metrics.json"),
        train_result.metrics,
    )
    with open(os.path.join(output_dir, "train_config.txt"), "w", encoding="utf-8") as f:
        for key, value in summary.items():
            if isinstance(value, dict):
                f.write(f"{key}={json.dumps(value, ensure_ascii=False)}\n")
            else:
                f.write(f"{key}={value}\n")
        f.write(f"train_metrics={json.dumps(train_result.metrics, ensure_ascii=False)}\n")

    print(os.path.abspath(adapter_dir))


if __name__ == "__main__":
    main()
