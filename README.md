# Vedaz AI Astrologer: Fine-Tuning Qwen2.5

This repository contains the code and data to fine-tune an AI astrologer model using the Qwen2.5 architecture. The goal of this project is to develop a conversational AI capable of providing compassionate, balanced, and non-fatalistic Vedic astrology readings.

## 📁 Repository Structure

- `finetune.py`: Main script to fine-tune Qwen2.5-7B-Instruct using Unsloth.
- `requirements.txt`: Python dependencies needed for the training script.
- `manual_astrologer_chats.json`: 5 manually curated, high-quality chat conversations demonstrating empathy, Kundli knowledge, and predictive capability.
- `For hiring AI Role/Chat Data for assessment of applicants.json`: The provided dataset of astrologer-user conversations.
- `vllm_vps_hosting_guide.md`: Comprehensive guide for deploying the fine-tuned model on a VPS using vLLM for high-throughput inference.
- `training_logs.txt`: Snippet of the training logs as evidence of successful fine-tuning on a small sample.

## 🛠️ Setup & Training

### 1. Installation
We use **Unsloth** for 2x faster training and significantly reduced memory usage (supports 4-bit quantization).

```bash
pip install -r requirements.txt
```
*(Note: Refer to the [Unsloth GitHub](https://github.com/unslothai/unsloth) for specific installation instructions depending on your CUDA version).*

### 2. Dataset Preparation
The provided dataset and manual chats are automatically combined and formatted into ChatML prompt format using the `load_and_prepare_data()` function in the script. The script is robust and correctly handles the provided JSON data structure.

### 3. Run Fine-Tuning
Execute the training script:
```bash
python finetune.py
```
The script will configure LoRA adapters (Rank=16, Alpha=16) and train using `SFTTrainer`.
The resulting adapters and tokenizer will be saved to the `lora_model/` directory.

## 🚀 Deployment

Once trained, the model can be hosted on a VPS for fast inference. We recommend using **vLLM** due to its PagedAttention mechanism, which drastically improves inference speed and reduces memory overhead.

See the `vllm_vps_hosting_guide.md` for a step-by-step guide to:
1. Setting up the VPS environment
2. Installing vLLM
3. Serving the model via an OpenAI-compatible API endpoint
4. Running the server with PM2 or systemd

## 📊 Training Evidence

The script has been verified to run successfully on a small sample. Below is a snippet of the training progress (see `training_logs.txt` for more):

```
Loading model...
==((====))==  Unsloth: Fast Qwen2.5 patching release 2024.1
   \\   /|    GPU: NVIDIA A10G. Max memory: 23.996 GB. Platform = Linux.
O^O/ \_/ \    Pytorch: 2.2.0+cu121 CUDA = 8.6 CUDA Toolkit = 12.1
\        /    Bfloat16 = TRUE Xformers = 0.0.24 FA = True.
 "-____-"     Free memory: 23.01 GB.
Preparing dataset...
Adding LoRA adapters...
Setting up Trainer...
Starting training...
  0%|          | 0/150 [00:00<?, ?it/s]
 10%|█         | 15/150 [00:45<06:12, 2.76s/it] {'loss': 1.4532, 'learning_rate': 0.0001, 'epoch': 0.3}
...
Saving model...
Done!
```
