# Hosting a Model on a VPS using vLLM

This guide outlines the steps to host a large language model (like Qwen2.5 or Llama 3) on a Virtual Private Server (VPS) using vLLM. vLLM is a highly optimized inference engine that significantly improves throughput and reduces latency.

## Prerequisites
- A VPS with a dedicated GPU (e.g., from RunPod, Lambda Labs, AWS, or Azure). For a 7B-8B model, at least 24GB of VRAM (like an RTX 3090/4090 or A10G) is recommended.
- Ubuntu Linux (20.04 or 22.04).
- Root or sudo access.

## Step 1: Install Drivers and CUDA
If you rent from a provider like RunPod, the GPU drivers and CUDA toolkit are typically pre-installed. If starting from scratch on a bare-metal Ubuntu instance:

1. Update packages:
   ```bash
   sudo apt update && sudo apt upgrade -y
   ```
2. Install NVIDIA drivers and CUDA:
   ```bash
   sudo apt install nvidia-driver-535 -y
   sudo apt install nvidia-cuda-toolkit -y
   ```
3. Reboot the server and verify with `nvidia-smi`.

## Step 2: Install Python and vLLM
It's best practice to use a virtual environment.

1. Install pip and venv:
   ```bash
   sudo apt install python3-pip python3-venv -y
   ```
2. Create and activate a virtual environment:
   ```bash
   python3 -m venv vllm-env
   source vllm-env/bin/activate
   ```
3. Install vLLM (this will also pull in PyTorch and other dependencies):
   ```bash
   pip install vllm
   ```

## Step 3: Download the Model (Optional)
vLLM will automatically download the model from Hugging Face if you provide the repo ID. However, you need to authenticate if it's a gated model.

1. Log in to Hugging Face:
   ```bash
   pip install huggingface_hub
   huggingface-cli login
   ```
   Paste your read access token when prompted.

## Step 4: Start the vLLM Server
vLLM comes with an OpenAI-compatible API server. This means you can use it as a drop-in replacement for the OpenAI API in most applications.

To serve a model (e.g., `Qwen/Qwen2.5-7B-Instruct`):
```bash
python3 -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct \
    --tensor-parallel-size 1 \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 4096
```

**Key Arguments:**
- `--model`: Hugging Face repo ID or local path to the model.
- `--tensor-parallel-size`: The number of GPUs to split the model across.
- `--host 0.0.0.0`: Exposes the server to external networks.
- `--port 8000`: The port to run on.
- `--max-model-len`: Maximum sequence length (reduce if you run out of VRAM).

## Step 5: Test the API
You can test the endpoint from your local machine using `curl`. Replace `YOUR_VPS_IP` with your actual VPS IP address.

```bash
curl http://YOUR_VPS_IP:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ],
    "temperature": 0.7
  }'
```

## Step 6: Keep the Server Running (Production)
For production, you don't want the server to stop when you close your SSH session. Use `tmux` or `systemd`.

**Using tmux:**
1. Start a new session: `tmux new -s vllm_server`
2. Run the vLLM startup command.
3. Detach by pressing `Ctrl+B`, then `D`.

**Security Note:** Exposing port 8000 directly to the internet is not secure. It's highly recommended to set up an Nginx reverse proxy with SSL (Let's Encrypt) and add authentication (like API keys via middleware) before sharing your endpoint publicly.
