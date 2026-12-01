export HF_ENDPOINT=https://hf-mirror.com 
# huggingface-cli download --repo-type dataset \ --resume-download osunlp/MagicBrush \ --local-dir /back-up/lzy/dataset/MagicBrush \ --use-symlinks False 
# # 下载数据集
# 这种方式，数据集会保存到"/本地路径"中
hf download --repo-type dataset yixuantt/MultiHopRAG --local-dir /raid5/zhiyangli/benchmark/MultiHopRAG