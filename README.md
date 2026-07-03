# Astrologer AI Fine-tuning

This repo contains the code and data to fine-tune an AI astrologer model using Qwen2.5. 

## Structure
- `finetune.py`: Script to finetune Qwen2.5-7B on the provided chats using Unsloth.
- `requirements.txt`: Dependencies for the training script.
- `manual_astrologer_chats.json`: 5 manually created chat conversations for training.
- `For hiring AI Role/Chat Data for assessment of applicants.json`: Provided dataset.
- `vllm_vps_hosting_guide.md`: Guide on how to host the fine-tuned model on a VPS using vLLM.

## How to train
1. Install requirements: `pip install -r requirements.txt`
2. Run training: `python finetune.py`
3. The LoRA adapters will be saved to `lora_model/`

## Deployment
See `vllm_vps_hosting_guide.md` for steps to deploy the model with vLLM on a VPS for fast inference.
