# -*- coding: utf-8 -*-
"""法条检索效果评测：Recall@k 与 MRR。

为什么要单独评：RAG 的效果上限由检索决定，只看“回答像不像”无法定位问题。
这里用仓库自带的 303 条法条，做一次可复现的检索自检：

    - 从每条法条里随机截一段原文作为 query
    - 看检索能否把这条法条排回来

这是很弱的信号（query 本身来自原文），但能验证索引与打分链路是否正常，
也方便和后续换成 BGE 向量检索时的结果做对比。

用法：
    python evaluate_retrieval.py                 # 默认 100 条，Top-5
    python evaluate_retrieval.py --samples 200 --topk 3
    python evaluate_retrieval.py --seed 42
"""
import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "legal_statutes.json"
CLEAN_RE = re.compile(r"[^\u4e00-\u9fa5A-Za-z0-9]")


def tokenize(text, n=2):
    """按字符二元组切词：中文不需要分词也能得到可用的检索粒度。"""
    clean = CLEAN_RE.sub("", text or "")
    return [clean[i:i + n] for i in range(len(clean) - n + 1)] or [clean]


class TfidfIndex:
    """极简 TF-IDF + 余弦相似度索引，只依赖标准库。"""

    def __init__(self, docs):
        self.docs = docs
        self.tokens = [tokenize(d["content"]) for d in docs]
        df = Counter()
        for toks in self.tokens:
            df.update(set(toks))
        n = len(docs)
        # 平滑 IDF，避免高频词权重为 0
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
        self.vectors = [self._vectorize(toks) for toks in self.tokens]

    def _vectorize(self, tokens):
        tf = Counter(tokens)
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    @staticmethod
    def _cosine(a, b):
        # 遍历短向量，减少乘法次数
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(t, 0.0) for t, v in a.items())

    def search(self, query, topk=5):
        qv = self._vectorize(tokenize(query))
        scored = [(self._cosine(qv, vec), i) for i, vec in enumerate(self.vectors)]
        scored.sort(reverse=True)
        return [self.docs[i]["statute_id"] for _, i in scored[:topk]]


def make_queries(docs, samples, seed):
    """从法条原文里截一段当 query，答案就是这条法条本身。"""
    rng = random.Random(seed)
    picked = rng.sample(docs, min(samples, len(docs)))
    queries = []
    for doc in picked:
        content = doc["content"]
        if len(content) < 20:
            continue
        start = rng.randint(0, max(0, len(content) - 20))
        queries.append({"query": content[start:start + 20], "statute_id": doc["statute_id"]})
    return queries


def main():
    parser = argparse.ArgumentParser(description="法条检索评测：Recall@k / MRR")
    parser.add_argument("--samples", type=int, default=100, help="抽样条数，默认 100")
    parser.add_argument("--topk", type=int, default=5, help="检索返回条数，默认 5")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子")
    args = parser.parse_args()

    if not DATA.exists():
        raise SystemExit(f"找不到法条数据：{DATA}")
    docs = json.loads(DATA.read_text(encoding="utf-8"))
    index = TfidfIndex(docs)
    queries = make_queries(docs, args.samples, args.seed)

    hits = 0
    rr_sum = 0.0
    hit_at_k = [0] * (args.topk + 1)
    for item in queries:
        ranked = index.search(item["query"], args.topk)
        if item["statute_id"] in ranked:
            pos = ranked.index(item["statute_id"]) + 1
            hits += 1
            rr_sum += 1.0 / pos
            for k in range(pos, args.topk + 1):
                hit_at_k[k] += 1

    total = len(queries)
    print(f"法条总数：{len(docs)}，评测 query：{total}，Top-{args.topk}")
    for k in range(1, args.topk + 1):
        print(f"Recall@{k}：{hit_at_k[k] / total:.4f}")
    print(f"MRR      ：{rr_sum / total:.4f}" if hits else "MRR      ：0.0000")


if __name__ == "__main__":
    main()
