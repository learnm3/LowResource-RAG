# -*- coding: utf-8 -*-
"""检索证据约束下的知识图、实体链接与问题语义引导。

图由事实三元组 (head, rel, tail) 构成；为处理关系方向不确定性，
每条边同时提供正向与反向邻接，反向边在搜索代价中加惩罚。
"""
from . import config
from .corpus import gram_cosine, normalize


class KnowledgeGraph:
    def __init__(self, triples, entities):
        self.triples = triples
        self.entities = entities
        self.adj = {}
        for rid, (h, rel, t) in enumerate(triples):
            self.adj.setdefault(h, []).append((t, rid, rel, True))
            self.adj.setdefault(t, []).append((h, rid, rel, False))
        self.names = {k: v[0] for k, v in entities.items()}
        self.name_items = list(self.names.items())

    def name(self, eid):
        return self.names.get(eid, eid)

    def link(self, question, topn=2):
        """把问题链接到图中实体：字符 n-gram 余弦 + 子串命中加成。"""
        q = normalize(question)
        out = []
        for eid, name in self.name_items:
            s = gram_cosine(q, name)
            if normalize(name) in q:
                s += 0.45                      # 完整实体名出现在问题中
            elif len(name.split()) == 1 and name.lower() in q:
                s += 0.20
            out.append((eid, s))
        out.sort(key=lambda x: (-x[1], x[0]))
        return [(e, s) for e, s in out[:topn] if s > 0.02]

    def expected_relation(self, question):
        """用小规模语义引导词表推断问题期望的末跳关系（低资源下替代 LLM 引导）。"""
        q = normalize(question)
        best, score = None, 0.0
        for rel, hints in config.REL_HINTS.items():
            s = 0.0
            for h in hints:
                hn = normalize(h)
                if hn in q:
                    s = max(s, 1.0)
                else:
                    s = max(s, gram_cosine(q, hn) * 0.8)
            if s > score:
                best, score = rel, s
        return best, score

    def evidence_entities(self, hits):
        """检索召回文档覆盖的实体集合（含文档内关系尾实体）。"""
        s = {}
        for h in hits:
            e = h["doc"]["entity"]
            s[e] = max(s.get(e, 0.0), h["score"])
            for r in h["doc"]["relations"]:
                s[r["tail"]] = max(s.get(r["tail"], 0.0), h["score"] * 0.8)
        return s

    def evidence_rids(self, hits):
        return {r["rid"] for h in hits for r in h["doc"]["relations"]}
