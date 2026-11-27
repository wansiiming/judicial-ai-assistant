# 司法 AI 助手：提示工程、RAG、SFT 与 DPO

[![CI](https://github.com/wansiiming/judicial-ai-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/wansiiming/judicial-ai-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

围绕裁判文书和法条问答的四个递进实验：提示工程要素抽取 → RAG 法条检索增强 → QLoRA 指令微调 → DPO 安全偏好对齐。

## 实验内容

| 目录 | 实验 | 主要文件 | 说明 |
| --- | --- | --- | --- |
| 01_提示工程 | 裁判文书要素提取 | `main.py`、`FS_T*.json`、`ZS_T*.json` | 用提示词从文书中抽取要素，对比少样本/零样本 |
| 02_RAG | 法条检索增强问答 | `rag_chain.py`、`data/legal_statutes.json` | LlamaIndex + HuggingFace 向量，Top-3 法条检索，RAG 与裸模型对比 |
| 03_SFT | QLoRA 指令微调 | `lab_03_sft_submit.py` | 4bit QLoRA 微调司法要素抽取模型 |
| 04_DPO | 安全偏好对齐 | `dpo_train.py`、`test_dpo.py` | 用偏好数据做 DPO，对比对齐前后回答 |

## RAG 流程

```text
法条 JSON
  → 文档切分
  → HuggingFace Embedding
  → 向量索引
  → Top-3 检索
  → 拼接提示词
  → 大模型回答
```

`rag_chain.py` 里同时保留了“直接问模型”的基线，方便对比检索增强前后的差异。

## 检索效果评测

`02_RAG/evaluate_retrieval.py` 单独评估检索环节，纯标准库实现字符二元组 TF-IDF 检索，
不依赖 GPU 和模型下载，可复现：

```bash
cd 02_RAG
python evaluate_retrieval.py --samples 200 --topk 5
```

在仓库自带的 303 条法条上实测（179 条有效 query，随机种子固定）：

| 指标 | 结果 |
| --- | --- |
| Recall@1 | 0.8939 |
| Recall@2 | 0.9777 |
| Recall@3 | 0.9888 |
| MRR | 0.9423 |

说明：query 是从法条原文里随机截取的片段，属于检索链路自检，不代表真实提问下的效果；
换成 BGE 向量检索后可以用同一脚本做同口径对比。

## 运行

### 提示工程

```bash
cd 01_提示工程
python main.py
```

### RAG

```bash
cd 02_RAG
pip install -r requirements.txt
python rag_chain.py
```

首次运行会下载 Embedding 模型，建议先配置 HuggingFace 镜像。

### SFT / DPO

需要 GPU 和 LLaMA-Factory / Transformers + PEFT 环境，按脚本顶部注释准备数据路径后运行：

```bash
python lab_03_sft_submit.py
python dpo_train.py
python test_dpo.py
```

## 数据与权重

- 仓库只保留代码和少量示例法条，训练数据、LoRA 适配器、合并后的模型权重未上传
- 实验报告和答辩 PPT 不放进代码仓库，可在简历中单独作为附件
- 运行前请检查脚本里的模型路径，改成自己的本地路径

## 可以写进简历的点

- 用 RAG 把法条检索结果注入提示词，降低模型凭空回答
- 用 QLoRA 在单卡上完成司法要素抽取微调
- 用 DPO 对比偏好对齐前后的安全性和回答质量

## 局限与后续

- 检索目前是字符二元组 TF-IDF，同义表达召回有限；下一步换 BGE 向量检索，
  用 `evaluate_retrieval.py` 的同口径指标对比
- SFT / DPO 只上传了脚本，没有导出训练损失和评测分数，原因是权重与日志体积过大
- 评测集是从法条原文截取的片段，属于链路自检，还不能代表真实提问下的检索质量
