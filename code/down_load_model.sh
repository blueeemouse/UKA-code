# export HF_ENDPOINT=https://hf-mirror.com 
# hf download Qwen/Qwen2.5-7B --local-dir  /raid5/zhiyangli/model/Qwen2.5-7B
# # eg：huggingface-cli download --resume-download google-bert/bert-base-chinese　--local-dir  ./bert-base-chinese
# export HF_ENDPOINT=https://hf-mirror.com
# export HF_ENDPOINT=https://hf-mirror.com

# hf download sentence-transformers/all-MiniLM-L6-v2 --local-dir /raid5/zhiyangli/model/all-MiniLM-L6-v2 --max-workers 16
modelscope download --model LLM-Research/Meta-Llama-3-70B --local_dir /raid5/zhiyangli/model/Meta-Llama-3-70B