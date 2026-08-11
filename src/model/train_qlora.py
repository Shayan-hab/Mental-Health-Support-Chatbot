import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from src.core.config import model_settings, settings

def main():
    print("Starting QLoRA Training script...")
    
    model_id = model_settings["model"]["base_model_id"]
    lora_cfg = model_settings["lora"]
    
    # 1. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=settings.hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    # 2. BitsAndBytes Config for 4-bit loading
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    
    # 3. Load Model
    print(f"Loading model {model_id} in 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        token=settings.hf_token
    )
    model.config.use_cache = False
    
    # 4. Prepare for LoRA
    model = prepare_model_for_kbit_training(model)
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"]
    )
    model = get_peft_model(model, peft_config)
    
    # 5. Load Dataset (Empathetic Dialogues)
    print("Loading empathetic_dialogues dataset...")
    dataset = load_dataset("empathetic_dialogues")
    train_dataset = dataset["train"].select(range(5000)) # Subset for speed on local laptop
    
    def format_prompt(example):
        # A simple conversational format
        return f"User: {example['prompt']}\nAssistant: {example['utterance']}"
    
    # 6. Training Arguments optimized for low memory
    training_args = TrainingArguments(
        output_dir="./results",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        optim="paged_adamw_32bit",
        save_steps=100,
        logging_steps=10,
        learning_rate=2e-4,
        max_grad_norm=0.3,
        max_steps=200, # Very short for demonstration
        warmup_ratio=0.03,
        fp16=False,
        bf16=True, # Use bfloat16 if supported, else False
    )
    
    # 7. Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        peft_config=peft_config,
        dataset_text_field="prompt", # We will format on the fly if using formatting_func
        formatting_func=lambda x: [format_prompt(item) for item in x] if isinstance(x, list) else [format_prompt(x)],
        max_seq_length=256,
        tokenizer=tokenizer,
        args=training_args,
    )
    
    # 8. Train
    print("Starting training...")
    trainer.train()
    
    # 9. Save
    output_dir = "./mental_health_adapter"
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

if __name__ == "__main__":
    main()
