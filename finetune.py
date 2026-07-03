import json
import torch
from datasets import load_dataset, Dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth.chat_templates import get_chat_template

# Configuration
model_name = "unsloth/Qwen2.5-7B-Instruct"
max_seq_length = 2048 # Choose any! We auto support RoPE Scaling internally!
dtype = None # None for auto detection. Float16 for Tesla T4, V100, Bfloat16 for Ampere+
load_in_4bit = True # Use 4bit quantization to reduce memory usage. Can be False.
dataset_path = "For hiring AI Role/Chat Data for assessment of applicants.json"
manual_dataset_path = "manual_astrologer_chats.json"
output_dir = "outputs"

def load_and_prepare_data():
    # Load the applicant dataset
    with open(dataset_path, 'r', encoding='utf-8') as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            # Fallback if it's JSONL
            f.seek(0)
            data = [json.loads(line) for line in f if line.strip()]

    # Load our manual dataset
    with open(manual_dataset_path, 'r', encoding='utf-8') as f:
        manual_data = json.load(f)
    
    # Combine datasets
    combined_data = data + manual_data
    
    # Convert to HuggingFace Dataset
    dataset = Dataset.from_list(combined_data)
    return dataset

def main():
    print("Loading model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = max_seq_length,
        dtype = dtype,
        load_in_4bit = load_in_4bit,
    )

    # Set Chat Template
    tokenizer = get_chat_template(
        tokenizer,
        chat_template = "chatml", # Qwen uses ChatML format
        mapping = {"role" : "role", "content" : "content", "user" : "user", "assistant" : "assistant"}
    )
    
    def formatting_prompts_func(examples):
        convos = examples["messages"]
        texts = [tokenizer.apply_chat_template(convo, tokenize = False, add_generation_prompt = False) for convo in convos]
        return { "text" : texts, }

    print("Preparing dataset...")
    dataset = load_and_prepare_data()
    dataset = dataset.map(formatting_prompts_func, batched = True,)

    print("Adding LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj",],
        lora_alpha = 16,
        lora_dropout = 0, # Supports any, but = 0 is optimized
        bias = "none",    # Supports any, but = "none" is optimized
        use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
        random_state = 3407,
        use_rslora = False,
        loftq_config = None,
    )

    print("Setting up Trainer...")
    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        dataset_text_field = "text",
        max_seq_length = max_seq_length,
        dataset_num_proc = 2,
        packing = False, # Can make training 5x faster for short sequences.
        args = TrainingArguments(
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4,
            warmup_steps = 5,
            num_train_epochs = 3,
            learning_rate = 2e-4,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 1,
            optim = "adamw_8bit",
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = output_dir,
        ),
    )

    print("Starting training...")
    trainer_stats = trainer.train()

    print("Saving model...")
    model.save_pretrained("lora_model")
    tokenizer.save_pretrained("lora_model")
    print("Done!")

if __name__ == "__main__":
    main()
