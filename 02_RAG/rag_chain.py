# ====================================================================
# 实验2：RAG 法条检索增强与问答闭环 (rag_chain.py)
# 学生：王子鸣  学号：249990431  班级：智科3班
# ====================================================================
# 6 个模块一键跑通：
#   1. 读取法条 JSON (data/legal_statutes.json)
#   2. 封装 Document（带元数据 title + statute_id）
#   3. 配置 SentenceSplitter 切片（chunk_size=200, chunk_overlap=40）
#   4. 加载 BGE 模型构建 VectorStoreIndex 索引
#   5. 实例化 Retriever 检索 Top-3
#   6. 组装 query_engine 问答（开卷 vs 闭卷对比）
# ====================================================================

import sys
import os
import json

# 离线模式 + 沙箱友好
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["LLAMA_INDEX_CACHE_DIR"] = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".llama_index_cache"
)
os.makedirs(os.environ["LLAMA_INDEX_CACHE_DIR"], exist_ok=True)

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from llama_index.core import Document, VectorStoreIndex, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.huggingface import HuggingFaceLLM


# ====================================================================
# 关键参数（硬编码可见）
# ====================================================================
CHUNK_SIZE = 200
CHUNK_OVERLAP = 40
SIMILARITY_TOP_K = 3
EMBED_MODEL_NAME = "BAAI/bge-small-zh-v1.5"  # 本地路径
LLM_MODEL_NAME = "Qwen2.5-0.5B-Instruct"      # 本地路径


# ====================================================================
# 模块 1：读取法条 JSON
# ====================================================================
def load_statutes(json_path="data/legal_statutes.json"):
    """读取法条 JSON 数据"""
    print("=" * 70)
    print("[模块 1] 读取法条 JSON")
    print("=" * 70)

    with open(json_path, "r", encoding="utf-8") as f:
        statutes = json.load(f)

    print(f"  数据源: {json_path}")
    print(f"  法条总数: {len(statutes)}")
    print(f"  示例:")
    for s in statutes[:2]:
        print(f"    [{s['statute_id']}] {s['title']} 第{s['article_number']}条")
        print(f"    内容: {s['content'][:80]}...")
    return statutes


# ====================================================================
# 模块 2：封装 Document（带元数据）
# ====================================================================
def create_documents(statutes):
    """将法条封装为 LlamaIndex Document，带 title 和 statute_id 元数据"""
    print("\n" + "=" * 70)
    print("[模块 2] 封装 Document（带元数据 title + statute_id）")
    print("=" * 70)

    documents = []
    for s in statutes:
        if not s.get("content", "").strip():
            continue  # 跳过空内容
        doc = Document(
            text=s["content"],
            metadata={
                "title": s["title"],
                "statute_id": s["statute_id"],
                "article_number": s["article_number"],
            },
        )
        documents.append(doc)

    print(f"  封装 Document 数量: {len(documents)}")
    print(f"  元数据字段: title, statute_id, article_number")
    print(f"  示例 Document 元数据:")
    d = documents[0]
    print(f"    title: {d.metadata['title']}")
    print(f"    statute_id: {d.metadata['statute_id']}")
    print(f"    article_number: {d.metadata['article_number']}")
    print(f"    text: {d.text[:80]}...")
    return documents


# ====================================================================
# 模块 3：配置 SentenceSplitter 切片
# ====================================================================
def split_documents(documents):
    """用 SentenceSplitter 切片，chunk_size=200, chunk_overlap=40"""
    print("\n" + "=" * 70)
    print(f"[模块 3] SentenceSplitter 切片 (chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP})")
    print("=" * 70)

    splitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    nodes = splitter.get_nodes_from_documents(documents, show_progress=False)

    print(f"  切片总数: {len(nodes)}")
    print(f"  参数: chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP}")
    print(f"  示例切片 1:")
    n1 = nodes[0]
    print(f"    [Node ID: {n1.node_id[:12]}...]")
    print(f"    元数据: {dict(list(n1.metadata.items())[:2])}")
    print(f"    内容长度: {len(n1.text)} 字")
    print(f"    内容: {n1.text[:150]}")
    if len(nodes) > 1:
        print(f"  示例切片 2:")
        n2 = nodes[1]
        print(f"    [Node ID: {n2.node_id[:12]}...]")
        print(f"    内容长度: {len(n2.text)} 字")
        print(f"    内容: {n2.text[:150]}")
    return nodes


# ====================================================================
# 模块 4：加载 BGE 模型构建 VectorStoreIndex 索引
# ====================================================================
def build_index(nodes):
    """加载 BGE 嵌入模型，构建 VectorStoreIndex"""
    print("\n" + "=" * 70)
    print(f"[模块 4] BGE 向量表征与 VectorStoreIndex 索引构建")
    print("=" * 70)

    # 加载 BGE 嵌入模型（本地路径）
    embed_path = "./bge-small-zh-v1.5"
    print(f"  加载嵌入模型: {EMBED_MODEL_NAME}")
    print(f"  本地路径: {embed_path}")
    Settings.embed_model = HuggingFaceEmbedding(model_name=embed_path)
    print(f"  [成功] BGE 嵌入模型加载完成！")

    # 加载 LLM（用于 query_engine 生成回答）
    print(f"  加载 LLM: {LLM_MODEL_NAME}")
    Settings.llm = HuggingFaceLLM(
        model_name=f"./{LLM_MODEL_NAME}",
        tokenizer_name=f"./{LLM_MODEL_NAME}",
        max_new_tokens=256,
        generate_kwargs={"temperature": 0.1},
        device_map="cpu",
    )
    print(f"  [成功] LLM 加载完成！")

    # 构建 VectorStoreIndex
    print(f"  构建 VectorStoreIndex.from_documents(nodes)...")
    index = VectorStoreIndex(nodes)
    print(f"  [成功] VectorStoreIndex 构建完成！")
    print(f"  索引中文档数: {len(nodes)}")
    return index


# ====================================================================
# 模块 5：实例化 Retriever 检索 Top-3
# ====================================================================
def retrieve_top_k(index, query):
    """用 Retriever 检索 Top-3 相似法条"""
    print("\n" + "=" * 70)
    print(f"[模块 5] 相似度检索与 Source Nodes 透视 (Top-{SIMILARITY_TOP_K})")
    print("=" * 70)

    retriever = index.as_retriever(similarity_top_k=SIMILARITY_TOP_K)
    print(f"  查询: {query}")
    print(f"  Top-K: {SIMILARITY_TOP_K}")

    source_nodes = retriever.retrieve(query)
    print(f"\n  召回结果 (Top-{SIMILARITY_TOP_K}):")
    for i, sn in enumerate(source_nodes):
        title = sn.node.metadata.get("title", "未知")
        sid = sn.node.metadata.get("statute_id", "未知")
        score = sn.score if sn.score is not None else 0.0
        print(f"    [{i+1}] 法条: {title}")
        print(f"        statute_id: {sid}")
        print(f"        余弦相似度: {score:.4f}")
        print(f"        内容: {sn.node.text[:80]}...")
    return source_nodes


# ====================================================================
# 模块 6：组装 query_engine 问答（开卷 vs 闭卷）
# ====================================================================
def rag_vs_baseline(index, query):
    """开卷 RAG 问答 vs 闭卷基座模型直答"""
    print("\n" + "=" * 70)
    print("[模块 6] 端到端问答与开闭卷对比")
    print("=" * 70)

    # 开卷：RAG 问答
    print(f"\n  [开卷] RAG query_engine 问答")
    print(f"  查询: {query}")
    query_engine = index.as_query_engine(similarity_top_k=SIMILARITY_TOP_K)
    rag_response = query_engine.query(query)
    print(f"\n  RAG 回答:")
    print(f"  {rag_response.response.strip()}")
    print(f"\n  引用法条 (source_nodes):")
    for i, sn in enumerate(rag_response.source_nodes):
        title = sn.node.metadata.get("title", "未知")
        sid = sn.node.metadata.get("statute_id", "未知")
        score = sn.score if sn.score is not None else 0.0
        print(f"    [{i+1}] {title} | {sid} | 相似度: {score:.4f}")

    # 闭卷：基座模型直答
    print(f"\n  [闭卷] 原生基座模型直答（无私有法条注入）")
    raw_prompt = f"请回答以下问题：{query}"
    raw_response = Settings.llm.complete(raw_prompt).text.strip()
    print(f"\n  闭卷回答:")
    print(f"  {raw_response}")

    return rag_response.response.strip(), raw_response


# ====================================================================
# 主流程
# ====================================================================
def main():
    print("=" * 70)
    print("实验2：RAG 法条检索增强与问答闭环")
    print("学生：王子鸣 | 学号：249990431 | 班级：智科3班")
    print(f"参数: chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP}, "
          f"top_k={SIMILARITY_TOP_K}, embed={EMBED_MODEL_NAME}")
    print("=" * 70)

    # 模块 1：读取法条 JSON
    statutes = load_statutes("data/legal_statutes.json")

    # 模块 2：封装 Document
    documents = create_documents(statutes)

    # 模块 3：切片
    nodes = split_documents(documents)

    # 模块 4：构建索引
    index = build_index(nodes)

    # 测试问题
    query = "有限责任公司的股东以什么为限对公司承担责任？"

    # 模块 5：Top-3 检索
    retrieve_top_k(index, query)

    # 模块 6：开卷 vs 闭卷
    rag_answer, raw_answer = rag_vs_baseline(index, query)

    print("\n" + "=" * 70)
    print("全部 6 个模块跑通！")
    print("=" * 70)


if __name__ == "__main__":
    main()
