"""Build and return a configured SFTTrainer."""

from __future__ import annotations

from types import SimpleNamespace

import torch


def build_model_and_tokenizer(model_cfg: SimpleNamespace, lora_cfg: SimpleNamespace):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    dtype = getattr(torch, model_cfg.torch_dtype)

    bnb_config = None
    if lora_cfg.mode == "qlora":
        bnb_compute = getattr(torch, lora_cfg.qlora.bnb_4bit_compute_dtype)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=lora_cfg.qlora.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=bnb_compute,
            bnb_4bit_use_double_quant=lora_cfg.qlora.bnb_4bit_use_double_quant,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg.model_name,
        torch_dtype=dtype,
        device_map=model_cfg.device_map,
        quantization_config=bnb_config,
    )
    model.config.use_cache = False  # required with gradient checkpointing

    tokenizer = AutoTokenizer.from_pretrained(model_cfg.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    return model, tokenizer


def build_lora_config(lora_cfg: SimpleNamespace):
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        bias=lora_cfg.bias,
        task_type=TaskType.CAUSAL_LM,
        target_modules=list(lora_cfg.target_modules),
    )


def build_sft_trainer(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    lora_cfg: SimpleNamespace,
    training_cfg: SimpleNamespace,
    output_dir: str,
):
    from trl import SFTConfig, SFTTrainer

    sft_config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=training_cfg.num_train_epochs,
        per_device_train_batch_size=training_cfg.per_device_train_batch_size,
        per_device_eval_batch_size=training_cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=training_cfg.gradient_accumulation_steps,
        gradient_checkpointing=training_cfg.gradient_checkpointing,
        learning_rate=training_cfg.learning_rate,
        lr_scheduler_type=training_cfg.lr_scheduler_type,
        warmup_steps=training_cfg.warmup_steps,
        optim=training_cfg.optim,
        weight_decay=training_cfg.weight_decay,
        max_seq_length=training_cfg.max_seq_length,
        dataset_text_field=training_cfg.dataset_text_field,
        packing=training_cfg.packing,
        bf16=training_cfg.bf16,
        logging_steps=training_cfg.logging_steps,
        eval_steps=training_cfg.eval_steps,
        save_steps=training_cfg.save_steps,
        save_total_limit=training_cfg.save_total_limit,
        load_best_model_at_end=training_cfg.load_best_model_at_end,
        metric_for_best_model=training_cfg.metric_for_best_model,
        report_to="tensorboard",
        logging_dir=str(output_dir) + "/logs/tensorboard",
    )

    lora_config = build_lora_config(lora_cfg)

    return SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
    )
