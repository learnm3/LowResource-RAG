# -*- coding: utf-8 -*-
"""混合检索器：字符 n-gram BM25 + 字符 TF-IDF 余弦。

低资源语言缺少预训练词向量与大规模语料，故不使用任何外部模型；
两路互补：BM25 擅长精确片段匹配，TF-IDF 余弦擅长稀疏形态变体的整体相似。
"""
import math
from collections import Counter

from . import config
from .corpus import grams, normalize


class HybridRetriever:
    def __init__(self, docs, alpha=config.HYBRID_ALPHA, use_char=True):
        self.docs = docs
        self.alpha = alpha
        self.use_char = use_char          # False 时退化为词级 BM25（消融实验用）
        self.doc_grams = [grams(d["text"], 3 if use_char else 10 ** 6) for d in docs]
        # use_char=False 时 n 极大 -> grams() 只保留整词，即词级表示
        self.doc_len = [sum(g.values()) for g in self.doc_grams]
        self.avgdl = sum(self.doc_len) / max(1, len(self.doc_len))
        df = Counter()
        for g in self.doc_grams:
            for k in g:
                df[k] += 1
        self.N = len(docs)
        self.idf = {k: math.log(1 + (self.N - v + 0.5) / (v + 0.5))
                    for k, v in df.items()}
        # 预先算好 L2 归一化的 tf-idf 向量
        self.doc_vec = []
        for g in self.doc_grams:
            v = {}
            for k, tf in g.items():
                v[k] = (1 + math.log(tf)) * self.idf.get(k, 0.0)
            nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            self.doc_vec.append({k: x / nrm for k, x in v.items()})

    # ---------------- BM25 ----------------
    def bm25(self, q):
        qg = grams(q, 3 if self.use_char else 10 ** 6)
        out = []
        for g, dl in zip(self.doc_grams, self.doc_len):
            s = 0.0
            for k, qtf in qg.items():
                tf = g.get(k, 0)
                if not tf:
                    continue
                denom = tf + config.BM25_K1 * (1 - config.BM25_B +
                                               config.BM25_B * dl / self.avgdl)
                s += self.idf.get(k, 0.0) * tf * (config.BM25_K1 + 1) / denom
            out.append(s)
        return out

    # ---------------- TF-IDF 余弦 ----------------
    def cosine(self, q):
        qg = grams(q, 3 if self.use_char else 10 ** 6)
        qv = {}
        for k, tf in qg.items():
            qv[k] = (1 + math.log(tf)) * self.idf.get(k, 0.0)
        nrm = math.sqrt(sum(x * x for x in qv.values())) or 1.0
        qv = {k: x / nrm for k, x in qv.items()}
        return [sum(v.get(k, 0.0) * w for k, w in qv.items()) for v in self.doc_vec]

    @staticmethod
    def _minmax(a):
        lo, hi = min(a), max(a)
        return [(x - lo) / (hi - lo) if hi > lo else 0.0 for x in a]

    def raw_scores(self, q):
        b = self._minmax(self.bm25(q))
        c = self._minmax(self.cosine(q))
        return b, c

    def retrieve(self, q, top_k=config.TOP_K):
        b, c = self.raw_scores(q)
        s = [self.alpha * b[i] + (1 - self.alpha) * c[i] for i in range(len(self.docs))]
        order = sorted(range(len(s)), key=lambda i: (-s[i], i))[:top_k]
        return [{"doc": self.docs[i], "score": s[i], "bm25": b[i], "cosine": c[i],
                 "rank": r + 1} for r, i in enumerate(order)]
