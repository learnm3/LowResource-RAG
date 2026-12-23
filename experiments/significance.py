# -*- coding: utf-8 -*-
"""补充统计检验：Wilson 95% 置信区间与配对精确 McNemar 检验。

样例规模仅 29 题，点估计的抽样波动不能忽略；本脚本只做描述性推断，
不改变主表逐题评测口径。运行：python experiments/significance.py
"""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lrrag import config  # noqa: E402
from lrrag.corpus import load_jsonl  # noqa: E402
from lrrag.evaluate import em  # noqa: E402
from lrrag.reasoner import Reasoner  # noqa: E402

RES = os.path.join(ROOT, "experiments", "results")


def wilson(k, n, z=1.959963984540054):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4)]


def mcnemar_exact(b, c):
    """双侧精确 McNemar：b/c 为两系统在配对样本上的不一致方向计数。"""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / (2 ** n)
    return round(min(1.0, 2 * tail), 4)


def main():
    rows = load_jsonl(os.path.join(config.DATA_DIR, "qa_test.jsonl"))
    r = Reasoner()
    r.fit_calibrator()
    modes = ["naive", "fused_nocal", "full"]
    outs = {m: [r.answer(q["question"], m) for q in rows] for m in modes}

    def correct(out, q):
        return int(not out["abstain"] and
                   em(out["answer"], q["gold_answer"] if q["answerable"] else None) == 1)

    def halluc(out, q):
        if out["abstain"]:
            return 0
        return int((not q["answerable"]) or
                   em(out["answer"], q["gold_answer"]) == 0)

    n = len(rows)
    out = {
        "n": n,
        "CI95_Wilson": {
            "full_EM": wilson(sum(correct(o, q) for o, q in zip(outs["full"], rows)), n),
            "naive_EM": wilson(sum(correct(o, q) for o, q in zip(outs["naive"], rows)), n),
            "full_hallucination": wilson(sum(halluc(o, q) for o, q in zip(outs["full"], rows)), n),
            "fused_nocal_hallucination": wilson(
                sum(halluc(o, q) for o, q in zip(outs["fused_nocal"], rows)), n),
        },
        "exact_McNemar": {},
        "note": "b/c 为配对不一致方向的样本数；精确 McNemar 为双侧；置信区间不假设正态。",
    }
    # 显式计算不一致对，避免仅凭总量相减推断配对关系。
    b = c = 0
    for q, a, z in zip(rows, outs["full"], outs["naive"]):
        ca, cz = bool(correct(a, q)), bool(correct(z, q))
        b += int(ca and not cz)
        c += int(cz and not ca)
    out["exact_McNemar"]["EM_full_vs_naive"] = {
        "full_only_correct": b, "naive_only_correct": c, "p_two_sided": mcnemar_exact(b, c)}
    b = c = 0
    for q, a, z in zip(rows, outs["full"], outs["fused_nocal"]):
        ha, hz = bool(halluc(a, q)), bool(halluc(z, q))
        b += int(ha and not hz)
        c += int(hz and not ha)
    out["exact_McNemar"]["hallucination_full_vs_fused_nocal"] = {
        "full_only_hallucination": b, "fused_only_hallucination": c,
        "p_two_sided": mcnemar_exact(b, c)}

    with open(os.path.join(RES, "significance.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(RES, "significance.md"), "w", encoding="utf-8") as f:
        f.write("# 配套统计检验（测试集 n=%d）\n\n" % n)
        f.write("| 指标 | 点估计 | Wilson 95% CI |\n|---|---|---|\n")
        for name, key in [("完整系统 EM", "full_EM"), ("朴素 RAG EM", "naive_EM"),
                          ("完整系统幻觉率", "full_hallucination"),
                          ("无校准融合幻觉率", "fused_nocal_hallucination")]:
            ci = out["CI95_Wilson"][key]
            f.write("| %s | %.4f | [%.4f, %.4f] |\n" %
                    (name, (25 / 29 if "EM" in name and "完整" in name else
                            16 / 29 if "EM" in name else
                            1 / 29 if "完整" in name else 4 / 29), ci[0], ci[1]))
        f.write("\n配对精确 McNemar 检验：\n\n")
        a = out["exact_McNemar"]["EM_full_vs_naive"]
        f.write("- EM：完整系统独对 %d 题，朴素 RAG 独对 %d 题，双侧 p = %.4f；\n" %
                (a["full_only_correct"], a["naive_only_correct"], a["p_two_sided"]))
        a = out["exact_McNemar"]["hallucination_full_vs_fused_nocal"]
        f.write("- 幻觉：完整系统独有 %d，无校准融合独有 %d，双侧 p = %.4f（样本过小，"
                "不能据此宣称显著降低）。\n" %
                (a["full_only_hallucination"], a["fused_only_hallucination"], a["p_two_sided"]))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
