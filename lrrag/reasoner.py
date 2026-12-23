# -*- coding: utf-8 -*-
"""系统编排：检索 -> 证据约束构图 -> A*/MCTS 路径搜索 -> 特征校准 -> 答案/拒答。

同时提供各基线模式与消融模式，供 experiments 下的对比实验统一调用。
"""
import time

from . import config
from .calibration import FeatureCalibrator, extract_features
from .corpus import load_corpus, load_jsonl
from .graph import KnowledgeGraph
from .retriever import HybridRetriever
from .search import PathSearcher, REL_PHRASE

REL_ZH = {
    "mji_mkuu": "首都", "jiji_kubwa": "最大城市", "iko_katika": "位于",
    "inapakana": "毗邻", "rais_kwanza": "首任总统", "rais_sasa": "现任总统",
    "mtu_mashuhuri": "著名人物", "lugha_rasmi": "官方语言", "asili": "起源",
    "makao_makuu": "总部所在地", "mwanachama": "成员国", "mwanzo": "起始地",
}

MODES = ["bm25", "tfidf", "naive", "astar", "mcts", "fused_nocal", "full"]


class Reasoner:
    def __init__(self, data_dir=None, use_char=True, calibrator=None):
        d = data_dir or config.DATA_DIR
        self.docs, self.triples, self.entities = load_corpus(d)
        self.retriever = HybridRetriever(self.docs, use_char=use_char)
        self.graph = KnowledgeGraph(self.triples, self.entities)
        self.searcher = PathSearcher(self.graph)
        self.calibrator = calibrator
        self.rel_conf = 0.0

    # ------------------------------------------------------------------
    def _fill_relations(self, cands):
        for c in cands:
            if not c.get("relations"):
                c["relations"] = [self.triples[r][1] for r in c["path"]]
            c["relations_zh"] = [REL_ZH.get(r, r) for r in c["relations"]]
            c["relations_sw"] = [REL_PHRASE.get(r, r) for r in c["relations"]]
        return cands

    def analyze(self, question):
        """一次完整分析，返回所有中间量（各模式共享，避免重复计算）。"""
        hits = self.retriever.retrieve(question)
        starts = self.graph.link(question)
        expected_rel, rel_conf = self.graph.expected_relation(question)
        evidence = self.graph.evidence_entities(hits)
        ev_rids = self.graph.evidence_rids(hits)
        astar = self._fill_relations(self.searcher.astar(
            question, starts, expected_rel, evidence, ev_rids))
        mcts = self._fill_relations(self.searcher.mcts(
            question, starts, expected_rel, evidence, ev_rids))
        fused = self._fill_relations(PathSearcher.fuse(astar, mcts))
        return {
            "question": question, "hits": hits, "starts": starts,
            "expected_rel": expected_rel, "rel_conf": rel_conf,
            "evidence": evidence, "ev_rids": ev_rids,
            "astar": astar, "mcts": mcts, "fused": fused,
            "link_conf": starts[0][1] if starts else 0.0,
        }

    def _naive(self, a):
        """检索 + 规则抽取（无图路径搜索），作为朴素 RAG 基线。"""
        for h in a["hits"]:
            for r in h["doc"]["relations"]:
                if a["expected_rel"] and r["rel"] == a["expected_rel"]:
                    return {"answer": r["tail"], "path": [r["rid"]],
                            "relations": [r["rel"]], "score": h["score"],
                            "start": r["head"]}
        d = a["hits"][0]["doc"] if a["hits"] else None
        return {"answer": d["entity"] if d else None, "path": [],
                "relations": [], "score": a["hits"][0]["score"] if a["hits"] else 0.0}

    def _from_raw(self, a, key):
        b, c = self.retriever.raw_scores(a["question"])
        raw = b if key == "bm25" else c
        i = max(range(len(raw)), key=lambda k: raw[k])
        return {"answer": self.docs[i]["entity"], "path": [], "relations": [],
                "score": raw[i]}

    def path_nodes(self, a, cand):
        """还原推理路径上的实体显示名，供前端可视化。"""
        # 实体链接返回两个起点（如“乞力马扎罗山”与其所在国“肯尼亚”）。
        # 候选路径必须从其自身的起点还原；否则会把次优起点的合法捷径显示成“?”。
        start = cand.get("start") or (a["starts"][0][0] if a["starts"] else None)
        nodes = [self.graph.name(start)] if start else []
        cur = start
        for rid in cand["path"]:
            e = next((x for x in self.graph.adj.get(cur, []) if x[1] == rid), None)
            if e:
                cur = e[0]
                nodes.append(self.graph.name(cur))
            else:
                nodes.append("?")
        return nodes

    def features_for(self, a, cand):
        return extract_features(
            a["hits"], cand, a["expected_rel"], a["evidence"], a["link_conf"],
            a["astar"][0] if a["astar"] else None,
            a["mcts"][0] if a["mcts"] else None)

    def answer(self, question, mode="full", ctx=None):
        t0 = time.perf_counter()
        a = ctx or self.analyze(question)
        self.rel_conf = a["rel_conf"]
        abstain = False
        if mode in ("bm25", "tfidf"):
            cand = self._from_raw(a, mode)
            conf = cand["score"]
        elif mode == "naive":
            cand = self._naive(a)
            conf = cand["score"]
        elif mode == "astar":
            cand = a["astar"][0] if a["astar"] else {"answer": None, "score": 0,
                                                     "path": [], "relations": []}
            conf = cand["score"]
        elif mode == "mcts":
            cand = a["mcts"][0] if a["mcts"] else {"answer": None, "score": 0,
                                                   "path": [], "relations": []}
            conf = cand["score"]
        else:  # fused_nocal / full
            cand = a["fused"][0] if a["fused"] else {"answer": None, "score": 0,
                                                     "path": [], "relations": []}
            self._fill_relations([cand])
            f = self.features_for(a, cand)
            conf = self.calibrator.predict_proba(f) if (
                mode == "full" and self.calibrator and self.calibrator.trained) \
                else cand["score"]
            if mode == "full" and self.calibrator and self.calibrator.trained:
                abstain = not self.calibrator.accept(f)
        ans = cand["answer"]
        name = self.graph.name(ans) if ans else None
        if abstain or not ans:
            name = config.ABSTAIN_TEXT
            abstain = True
        # 候选列表随模式变化，使 MRR 具备区分度
        if mode in ("bm25", "tfidf"):
            b, c = self.retriever.raw_scores(a["question"])
            raw = b if mode == "bm25" else c
            order = sorted(range(len(raw)), key=lambda i: -raw[i])[:3]
            cands = [{"answer": self.graph.name(self.docs[i]["entity"]),
                      "score": raw[i], "length": 0} for i in order]
        elif mode == "naive":
            nc = cand
            cands = [{"answer": self.graph.name(nc["answer"]) if nc["answer"] else "",
                      "score": nc["score"], "length": len(nc["path"])}]
            for h in a["hits"][:2]:
                cands.append({"answer": self.graph.name(h["doc"]["entity"]),
                              "score": h["score"], "length": 0})
        elif mode == "astar":
            cands = [{"answer": self.graph.name(c["answer"]), "score": c["score"],
                      "length": c["length"]} for c in a["astar"][:3]]
        elif mode == "mcts":
            cands = [{"answer": self.graph.name(c["answer"]), "score": c["score"],
                      "length": c["length"]} for c in a["mcts"][:3]]
        else:
            cands = [{"answer": self.graph.name(c["answer"]), "score": c["score"],
                      "length": c["length"]} for c in a["fused"][:3]]
        out = {
            "question": question, "mode": mode, "answer": name,
            "answer_id": None if abstain else ans, "abstain": abstain,
            "confidence": round(conf, 4),
            "path": cand["path"], "relations": cand.get("relations", []),
            "relations_zh": cand.get("relations_zh", []),
            "path_nodes": self.path_nodes(a, cand),
            "expected_rel": a["expected_rel"],
            "start_entities": [e for e, _ in a["starts"]],
            "evidence": [{"doc_id": h["doc"]["doc_id"], "title": h["doc"]["title"],
                          "title_zh": h["doc"].get("title_zh", ""),
                          "text": h["doc"]["text"], "score": round(h["score"], 4)}
                         for h in a["hits"][:3]],
            "candidates": [{"answer": c["answer"], "score": round(c["score"], 4),
                            "length": c["length"]} for c in cands],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
        return out

    # ------------------------------------------------------------------
    def fit_calibrator(self, train_file=None):
        """用 12 条小样本校准集训练特征校准器。"""
        path = train_file or (config.DATA_DIR + "/qa_train.jsonl")
        rows = load_jsonl(path)
        samples = []
        for r in rows:
            a = self.analyze(r["question"])
            cand = a["fused"][0] if a["fused"] else {"answer": None, "score": 0,
                                                     "path": [], "relations": []}
            self._fill_relations([cand])
            f = self.features_for(a, cand)
            label = 1 if (r["answerable"] and cand["answer"] == r["answer_id"]) else 0
            samples.append((f, label))
        self.calibrator = FeatureCalibrator().fit(samples)
        return self.calibrator, samples
