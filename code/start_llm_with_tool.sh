CUDA_VISIBLE_DEVICES=1 python -m vllm.entrypoints.openai.api_server \
    --model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
    --port 8005 \
    --host 0.0.0.0 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes