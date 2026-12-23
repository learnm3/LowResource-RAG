# -*- coding: utf-8 -*-
"""评测指标：EM / token-F1 / MRR / 路径严格匹配 / 路径支撑率 / 幻觉率 / 拒答率 / 延迟。"""
from collections import Counter

from .corpus import normalize


def em(pred, gold):
    return 1.0 if normalize(pred or "") == normalize(gold or "") and gold else 0.0


def f1(pred, gold):
    a, b = normalize(pred or "").split(), normalize(gold or "").split()
    if not a or not b:
        return 0.0
    common = Counter(a) & Counter(b)
    n = sum(common.values())
    if n == 0:
        return 0.0
    return 2 * n / (len(a) + len(b))


def path_accuracy(pred_path, gold_path):
    if not gold_path:
        return None
    return 1.0 if list(pred_path) == list(gold_path) else 0.0


def mrr(candidates, gold_name):
    for i, c in enumerate(candidates):
        if normalize(c["answer"]) == normalize(gold_name):
            return 1.0 / (i + 1)
    return 0.0


def evaluate_rows(rows, results, threshold=None):
    """rows: 测试题；results: 与 rows 等长的 answer() 输出。"""
    n = len(rows)
    rec = {"n": n, "EM": 0.0, "F1": 0.0, "MRR": 0.0, "PathAcc": 0.0,
           "PathSupport": 0.0, "HallucinationRate": 0.0, "AbstainRate": 0.0,
           "HighConfError": 0.0, "Latency_ms": 0.0,
           "Correct": 0, "Abstain": 0, "PathEvaluated": 0}
    for r, out in zip(rows, results):
        gold = r["gold_answer"] if r["answerable"] else None
        p = None if out["abstain"] else out["answer"]
        rec["EM"] += em(p, gold)
        rec["F1"] += f1(p, gold)
        rec["MRR"] += mrr(out["candidates"], gold) if gold else 0.0
        pa = path_accuracy(out["path"], r["gold_path"])
        if pa is not None:
            rec["PathAcc"] += pa
            rec["PathEvaluated"] += 1
            # 严格路径匹配会惩罚语义等价的捷径（例如问题同时提到“肯尼亚山”
            # 和“肯尼亚”时，直接 Kenya→Nairobi 与经山→国→首都的黄金链
            # 都成立）。PathSupport 只要求：答对、未拒答、路径端点确为答案
            # 且每一步都能还原成图中的实体（不出现未知节点）。
            nodes = out.get("path_nodes") or []
            supported = (r["answerable"] and not out["abstain"] and
                         em(out["answer"], gold) == 1.0 and len(nodes) >= 2 and
                         "?" not in nodes and
                         normalize(nodes[-1]) == normalize(out["answer"]))
            rec["PathSupport"] += float(supported)
        rec["Latency_ms"] += out["latency_ms"]
        if out["abstain"]:
            rec["Abstain"] += 1
            # 拒答可回答题不算幻觉，只算保守失败
            if not r["answerable"]:
                pass
        else:
            correct = em(p, gold) == 1.0
            rec["Correct"] += int(correct)
            if not r["answerable"] or not correct:
                rec["HallucinationRate"] += 1.0
                if threshold is not None and out["confidence"] >= threshold:
                    rec["HighConfError"] += 1.0
    for k in ("EM", "F1", "MRR", "HallucinationRate", "AbstainRate",
              "HighConfError", "Latency_ms"):
        rec[k] /= n
    rec["AbstainRate"] = rec["Abstain"] / n
    if rec["PathEvaluated"]:
        rec["PathAcc"] /= rec["PathEvaluated"]
        rec["PathSupport"] /= rec["PathEvaluated"]
    for k in ("EM", "F1", "MRR", "PathAcc", "PathSupport", "HallucinationRate",
              "AbstainRate", "HighConfError", "Latency_ms"):
        rec[k] = round(rec[k], 4)
    return rec
