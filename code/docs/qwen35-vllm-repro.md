# Qwen3.5-27B vLLM 环境复现记录

本文记录 Qwen3.5-27B 在本项目中的服务环境、依赖版本、启动配置、MemoryBank/LoCoMo 实验入口，以及实际遇到的问题和解决方案。

记录日期：2026-09-25  
模型：`Qwen/Qwen3.5-27B`  
模型本地路径：`/raid5/zhiyangli/model/Qwen3.5-27B`  
服务端口：`8013`  
当前状态：已成功启动 OpenAI-compatible vLLM 服务；MemoryBank LoCoMo smoke 实验已配置并可运行。

## 1. 环境布局

实际 Python 环境放在统一环境目录：

```text
/raid5/lhz/venv/qwen35-vllm
```

项目内使用软链接：

```text
.venv-qwen35-vllm -> /raid5/lhz/venv/qwen35-vllm
```

这样启动脚本和项目配置不依赖临时的绝对环境路径，同时仍满足统一环境目录的约定。旧环境 `.venv-local-llm` 保留给已有模型，不要把两个环境混用。

基础运行信息：

| 项目 | 实际值 |
| --- | --- |
| Python | 3.11.15 |
| 平台 | Linux x86_64，glibc 2.43 |
| NVIDIA driver | 595.91.07 |
| CUDA toolkit / nvcc | 13.0.88 |
| PyTorch CUDA | 13.0 |
| vLLM 来源 | `https://wheels.vllm.ai/nightly` |
| vLLM 构建 | `0.30.1rc1.dev144+g5ff3bbfb0` |

这里的 nightly 不是通常意义上的稳定版 PyPI vLLM，而是从 vLLM 主线构建的开发版 wheel。之所以采用它，是因为当时稳定环境中的 vLLM/Transformers 尚未识别 Qwen3.5 的 `qwen3_5` 架构。复现时应优先使用下面记录的精确构建；如果 nightly 索引不再保留该 wheel，需要使用本地 wheel 缓存，或从对应 vLLM commit `5ff3bbfb0` 附近的源码重建。

## 2. 模型与并行配置

从模型目录中的 `config.json` 读取到的关键文本模型配置为：

```text
model_type             = qwen3_5
architectures          = Qwen3_5ForConditionalGeneration
hidden_size            = 5120
num_hidden_layers      = 64
num_attention_heads    = 24
num_key_value_heads    = 4
head_dim               = 256
dtype                  = bfloat16
```

当前使用物理 GPU `3,5,6,7`，进程内映射为四张卡，启动参数为 `--tensor-parallel-size 4`。TP=4 可以整除 24 个 attention heads，也可以整除 4 个 KV heads，因此是当前配置的自然选择。模型权重为 11 个 shard，总索引大小约 55.56 GB。

## 3. 创建与安装环境

以下命令是复现环境的推荐入口。若目标机器上的 Python 3.11 路径不同，只需调整 `uv venv` 的 Python 参数。

```bash
cd /home/lhz/code/LLM-KnowledgeArena

uv venv /raid5/lhz/venv/qwen35-vllm --python 3.11

UV_HTTP_TIMEOUT=600 uv pip install \
  --python /raid5/lhz/venv/qwen35-vllm/bin/python \
  -U vllm \
  --torch-backend=auto \
  --extra-index-url https://wheels.vllm.ai/nightly
```

安装后可建立项目软链接：

```bash
ln -sfn /raid5/lhz/venv/qwen35-vllm \
  /home/lhz/code/LLM-KnowledgeArena/.venv-qwen35-vllm
```

项目中同时保留了顶层关键版本清单：[envs/qwen35-vllm-nightly.txt](../envs/qwen35-vllm-nightly.txt)。完整依赖快照见本文第 7 节。

## 4. CUDA / FlashInfer 配置

本环境使用 vLLM wheel 带来的 CUDA 13 运行时。FlashInfer JIT 编译时需要一个可用的 `CUDA_HOME`，并且需要在 CUDA 目录下看到标准的 `lib64` 与 `libcudart.so` 布局。当前启动脚本会自动设置：

```bash
CUDA_HOME=/home/lhz/code/LLM-KnowledgeArena/.venv-qwen35-vllm/lib/python3.11/site-packages/nvidia/cu13
PATH="$CUDA_HOME/bin:$PATH"
LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
```

如果在新机器上 FlashInfer 报 CUDA linker/JIT 相关错误，检查并补齐以下兼容链接（仅在目标链接不存在时执行）：

```bash
CUDA_ROOT=/raid5/lhz/venv/qwen35-vllm/lib/python3.11/site-packages/nvidia/cu13
ln -sfn lib "$CUDA_ROOT/lib64"
ln -sfn libcudart.so.13 "$CUDA_ROOT/lib/libcudart.so"
```

然后确认：

```bash
CUDA_HOME="$CUDA_ROOT" "$CUDA_ROOT/bin/nvcc" --version
```

本机最终使用 `nvcc 13.0.88`，并通过了 FlashInfer JIT 初始化。

## 5. 启动服务

统一启动脚本为：[start_llm_qwen35_27b_4gpu.sh](../start_llm_qwen35_27b_4gpu.sh)。当前内容等价于：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
GPU_IDS=3,5,6,7 ./start_llm_qwen35_27b_4gpu.sh
```

脚本中的关键参数：

```text
served-model-name       = qwen35-27b
tensor-parallel-size    = 4
max-model-len           = 32768
gpu-memory-utilization  = 0.90
reasoning-parser        = qwen3
language-model-only     = enabled
host / port              = 0.0.0.0:8013
```

推荐在 tmux 中运行：

```bash
tmux new-session -d -s qwen35-vllm \
  'cd /home/lhz/code/LLM-KnowledgeArena && GPU_IDS=3,5,6,7 ./start_llm_qwen35_27b_4gpu.sh'
tmux attach -t qwen35-vllm
```

健康检查：

```bash
curl http://localhost:8013/v1/models
```

## 6. 思考模式与项目客户端配置

关闭思考不是通过 `--language-model-only` 实现的。`--language-model-only` 是 vLLM 的模型加载/服务选项，用于当前多模态 checkpoint 只走语言模型路径；关闭 Qwen3.5 的 thinking 是通过 chat template 参数实现的：

```yaml
extra_body:
  chat_template_kwargs:
    enable_thinking: false
```

项目模型配置在 [configs/models/qwen35-27b-vllm.yaml](../configs/models/qwen35-27b-vllm.yaml)。为让该参数同时作用于普通问答客户端和 MemoryBank 内部直接使用的 OpenAI client，本次增加了：

- `LocalVLLMClient.extra_body`，透传到 chat/completions 请求；
- `MemoryBankConfig.memory_llm_extra_body`，透传到 MemoryBank 的 memory LLM 请求。

相关实现位于 [src/ragbench/llm/local_vllm.py](../src/ragbench/llm/local_vllm.py) 和 [src/ragbench/methods/memory/memorybank.py](../src/ragbench/methods/memory/memorybank.py)。

## 7. 完整依赖版本快照

下面是 2026-09-25 从实际环境执行 `uv pip freeze --python /raid5/lhz/venv/qwen35-vllm/bin/python` 得到的完整结果。复现时可先按第 3 节安装，再用同一命令核对；不要只根据少数顶层包版本判断环境是否一致。

```text
agent-detector==2.0.0
aiohappyeyeballs==2.7.1
aiohttp==3.14.3
aiosignal==1.4.0
annotated-doc==0.0.5
annotated-types==0.8.0
anthropic==1.8.0
anyio==4.15.1
apache-tvm-ffi==0.1.11
astor==0.8.1
attrs==26.1.0
blake3==1.0.9
cachetools==7.2.0
cbor2==6.1.4
certifi==2026.7.22
cffi==2.1.1
charset-normalizer==3.5.1
click==8.5.0
cloudpickle==3.1.2
compressed-tensors==0.17.0
cryptography==50.0.1
cuda-bindings==13.4.3
cuda-core==1.2.1
cuda-pathfinder==1.8.2
cuda-python==13.4.1
cuda-tile==1.6.0
cuda-toolkit==13.0.3.0
depyf==0.20.0
detect-installer==0.2.1
dill==0.4.1
dnspython==2.8.0
docstring-parser==0.18.0
einops==0.8.2
email-validator==2.3.0
fastapi==0.136.3
fastapi-cli==0.0.32
fastapi-cloud-cli==0.26.0
fastar==0.12.0
fastsafetensors==0.4.0
filelock==4.0.3
flashinfer-python==0.7.0
frozenlist==1.8.0
fsspec==2026.9.0
googleapis-common-protos==1.75.4
grpcio==1.84.0
h11==0.16.0
hf-xet==1.6.0
httpcore==1.0.9
httpcore2==2.13.1
httptools==0.8.0
httpx==0.28.1
httpx2==2.13.1
huggingface-hub==1.33.0
humming-kernels==0.1.16
idna==3.20
ijson==3.5.1
instanttensor==0.2.0
interegular==0.3.3
jinja2==3.1.6
jiter==0.17.0
jmespath==1.1.0
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
lark==1.2.2
llguidance==1.7.6
llvmlite==0.47.0
lm-format-enforcer==0.11.3
loguru==0.7.3
markdown-it-py==4.2.0
markupsafe==3.0.3
mcp==2.2.0
mcp-types==2.2.0
mdurl==0.1.2
mistral-common==1.12.0
ml-dtypes==0.6.0
model-hosting-container-standards==0.1.16
mpmath==1.3.0
msgspec==0.21.1
multidict==6.9.1
nccl-extensions==0.1.0
nccl4py==0.6.0
networkx==3.6.1
ninja==1.13.2
numba==0.65.0
numpy==2.3.5
nvidia-cublas==13.1.1.3
nvidia-cuda-cccl==13.3.4.3.1
nvidia-cuda-crt==13.0.88
nvidia-cuda-cupti==13.0.85
nvidia-cuda-nvcc==13.0.88
nvidia-cuda-nvdisasm==13.4.92
nvidia-cuda-nvrtc==13.0.88
nvidia-cuda-runtime==13.0.96
nvidia-cudnn-cu13==9.20.0.48
nvidia-cudnn-frontend==1.30.0
nvidia-cufft==12.0.0.61
nvidia-cufile==1.15.1.6
nvidia-curand==10.4.0.35
nvidia-cusolver==12.0.4.66
nvidia-cusparse==12.6.3.3
nvidia-cusparselt-cu13==0.8.1
nvidia-cutlass-dsl==4.7.1
nvidia-cutlass-dsl-libs-base==4.7.1
nvidia-cutlass-dsl-libs-core==4.7.1
nvidia-cutlass-dsl-libs-cu12==4.7.1
nvidia-cutlass-dsl-libs-cu13==4.7.1
nvidia-ml-py==13.610.43
nvidia-nccl-cu13==2.29.7
nvidia-nvjitlink==13.4.92
nvidia-nvshmem-cu13==3.4.5
nvidia-nvtx==13.0.85
nvidia-nvvm==13.0.88
nvtx==0.2.15
openai==3.19.2
openai-harmony==0.0.8
opencv-python-headless==5.0.0.93
opentelemetry-api==1.44.0
opentelemetry-exporter-otlp==1.44.0
opentelemetry-exporter-otlp-proto-common==1.44.0
opentelemetry-exporter-otlp-proto-grpc==1.44.0
opentelemetry-exporter-otlp-proto-http==1.44.0
opentelemetry-proto==1.44.0
opentelemetry-sdk==1.44.0
opentelemetry-semantic-conventions==0.65b0
opentelemetry-semantic-conventions-ai==0.5.1
outlines-core==0.2.14
packaging==26.3
partial-json-parser==0.2.1.1.post7
pillow==12.3.0
prometheus-client==0.26.0
prometheus-fastapi-instrumentator==8.1.0
propcache==0.5.4
protobuf==7.36.2
psutil==7.2.2
py-cpuinfo==9.0.0
pybase64==1.5.0
pycountry==26.2.16
pycparser==3.0
pydantic==2.13.5
pydantic-core==2.46.5
pydantic-extra-types==2.11.1
pydantic-settings==2.15.0
pygments==2.21.0
pyjwt==2.15.0
pynvvideocodec==2.0.4
python-dotenv==1.2.3
python-json-logger==4.2.0
python-multipart==0.0.32
pyyaml==6.0.3
pyzmq==27.2.0
quack-kernels==0.6.5
referencing==0.37.0
regex==2026.9.10
requests==2.34.2
rich==15.0.0
rich-toolkit==0.20.5
rignore==0.8.1
rpds-py==2026.6.3
safetensors==0.8.0
sentencepiece==0.2.2
sentry-sdk==2.70.0
setproctitle==1.3.7
setuptools==84.0.0
shellingham==1.5.4
sniffio==1.3.1
sse-starlette==3.4.11
starlette==1.7.0
supervisor==4.3.0
sympy==1.14.0
tabulate==0.10.0
tiktoken==0.14.0
tilelang==0.1.12
tokenizers==0.23.2
tokenspeed-mla==0.1.8
tokenspeed-triton==3.8.10.post20260920
torch==2.13.0+cu130
torch-c-dlpack-ext==0.1.5
torchaudio==2.11.0+cu130
torchcodec==0.16.0+cu130
torchvision==0.28.0+cu130
tqdm==4.70.1
transformers==5.17.0
triton==3.7.1
truststore==0.10.4
typer==0.27.2
typing-extensions==4.16.0
typing-inspection==0.4.4
urllib3==2.8.0
uvicorn==0.54.0
uvloop==0.22.1
vllm==0.30.1rc1.dev144+g5ff3bbfb0
watchfiles==1.3.0
websockets==17.1
xgrammar==0.2.7
yarl==1.25.1
z3-solver==4.15.4.0
```

## 8. MemoryBank / LoCoMo 实验

实验配置在 [configs/experiments/memorybank_locomo_qwen35_27b.yaml](../configs/experiments/memorybank_locomo_qwen35_27b.yaml)，启动脚本在 [run_memorybank_locomo_qwen35_27b.sh](../run_memorybank_locomo_qwen35_27b.sh)。它使用：

- Qwen3.5-27B：通过 `http://localhost:8013/v1` 提供回答和 memory LLM；
- `all-MiniLM-L6-v2`：本地 embedding，默认放在 GPU 4；
- MemoryBank：LoCoMo，`top_k=10`，seed=42；
- `chat_template_kwargs.enable_thinking=false`：避免 memory 写入和回答阶段输出 thinking 内容。

服务启动后，先运行一个样本 smoke：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
tmux new-session -d -s memorybank-locomo-qwen35 \
  'cd /home/lhz/code/LLM-KnowledgeArena && ./run_memorybank_locomo_qwen35_27b.sh smoke'
```

完整实验：

```bash
./run_memorybank_locomo_qwen35_27b.sh full
```

如果没有空闲 GPU 4，可改用 CPU embedding：

```bash
EMBED_GPU= ./run_memorybank_locomo_qwen35_27b.sh smoke
```

结果目录由配置中的 `output_dir` 指定为：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results
```

## 9. 已遇到的问题与解决方案

### 9.1 旧 vLLM 无法识别 `qwen3_5`

旧环境报错：

```text
The checkpoint you are trying to load has model type `qwen3_5` but Transformers does not recognize this architecture.
```

旧环境为 `.venv-local-llm`，其中 vLLM 为 `0.13.0`、Transformers 为 `4.57.6`。仅升级 Transformers 不足以保证 vLLM 的 Qwen3.5 支持，因此单独创建本环境，使用支持该架构的 vLLM nightly 和 Transformers `5.17.0`。

### 9.2 `--language-model-only` 在旧 API 中不存在

旧 vLLM 报错：

```text
api_server.py: error: unrecognized arguments: --language-model-only
```

这是 CLI 版本不匹配，不是模型错误。旧 vLLM 应删除该参数；当前 nightly 已支持该参数，因此保留在正式启动脚本中。它也不是关闭 thinking 的开关，thinking 仍由 `chat_template_kwargs.enable_thinking=false` 控制。

### 9.3 Engine core 初始化失败

曾出现：

```text
RuntimeError: Engine core initialization failed. See root cause above.
```

这行只是 vLLM 多进程启动失败的汇总信息，真正原因要向上查看 worker 日志。此次根因是新 CUDA/FlashInfer 运行时的路径与动态库布局没有完全符合 JIT 预期。通过固定 `CUDA_HOME` 到 venv 内的 CUDA 13 目录、补齐 `lib64`/`libcudart.so` 兼容链接，并让 `PATH`/`LD_LIBRARY_PATH` 指向该目录后解决。

### 9.4 `language-only` 参数不是官方模型配置项

Qwen3.5 是多模态 checkpoint；本项目只需要文本 LoCoMo 实验。`--language-model-only` 是 vLLM 当前服务端的加载选项，不是 Hugging Face 模型 config 中的字段，也不替代模型的 chat template 设置。复现时要同时确认：vLLM 版本支持该 CLI 参数；请求侧使用 `enable_thinking=false`。

### 9.5 vLLM 默认 generation config 覆盖提示

启动时可能看到模型自带 generation config（例如 `temperature=0.6`、`top_k=20`、`top_p=0.95`）被加载的提示。这不是启动失败。项目请求会显式传递自己的采样参数；如需严格复现实验，应以实验配置和请求日志为准，不要只依据启动提示。

## 10. 复现检查清单

```bash
# 1. 环境与关键版本
/raid5/lhz/venv/qwen35-vllm/bin/python -V
/raid5/lhz/venv/qwen35-vllm/bin/python -c \
  'import torch, transformers, vllm; print(torch.__version__, transformers.__version__, vllm.__version__)'

# 2. CUDA / FlashInfer
/raid5/lhz/venv/qwen35-vllm/bin/nvcc --version

# 3. 模型架构
jq '.model_type, .architectures, .text_config.num_attention_heads, .text_config.num_key_value_heads' \
  /raid5/zhiyangli/model/Qwen3.5-27B/config.json

# 4. 启动后 API
curl http://localhost:8013/v1/models

# 5. 实验
./run_memorybank_locomo_qwen35_27b.sh smoke
```

预期关键输出应包含：`qwen3_5`、`Qwen3_5ForConditionalGeneration`、`24`、`4`、vLLM `0.30.1rc1.dev144+g5ff3bbfb0`，并且 `/v1/models` 返回 served model `qwen35-27b`。
