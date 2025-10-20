# Model Params Tool

本目录提供一套“计算模型参数量”的工具，围绕同一个功能聚合如下文件：
- calc_model_params.py：不用实例化模型，解析 Config 直接计算参数量及内存估算
- stage0_model_config.py：Stage0 的 ModelConfig（Python 版本）
- stage0_model_config.json：Stage0 的 ModelConfig（JSON 版本，vocab_size 需在运行时注入）
- run.sh：一键执行脚本（支持 Python/JSON 两种模式）

依赖：
- Python 3.9+
- 项目已安装完整依赖（requirements.txt）
- 有效分词器目录 tokens/tokens_zh_llama/（用于获取 vocab_size）

环境变量（建议按需设置）：
- TOKEN_DIR=./tokens/tokens_zh_llama/
- TOKENIZERS_TYPE=zh_llama
- PYTHONPATH=.

用法一：使用 Python 版本的 ModelConfig
```bash
PYTHONPATH=. TOKEN_DIR=./tokens/tokens_zh_llama/ \
TOKENIZERS_TYPE=zh_llama \
python scripts/model_params_tool/calc_model_params.py \
  --config_py scripts/model_params_tool/stage0_model_config.py \
  --config_symbol get_config \
  --dtype bf16
```

用法二：使用 JSON 版本的 ModelConfig
说明：JSON 中 vocab_size 为空，需要运行时注入当前分词器的词表大小。
run.sh 已提供自动注入流程（会写入临时文件后再计算）。

```bash
PYTHONPATH=. TOKEN_DIR=./tokens TOKENIZERS_TYPE=zh_llama \
bash scripts/model_params_tool/run.sh json
```

也可用 run.sh 的 python 模式（不经 JSON）：
```bash
PYTHONPATH=. TOKEN_DIR=./tokens TOKENIZERS_TYPE=zh_llama \
bash scripts/model_params_tool/run.sh py
```

输出说明：
- total_params：模型总参数量
- by_component：embedding/attention/mlp/moe/head_norm/lm_head 等组件拆分
- per_layer_average：每层平均参数量
- memory_estimation：基于 dtype 的参数、优化器状态内存估算及总计