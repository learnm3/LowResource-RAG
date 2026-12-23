# -*- coding: utf-8 -*-
"""对比实验 / 消融实验 / 鲁棒性实验 / 分跳数统计。

运行:  python experiments/run_experiments.py
输出:  experiments/results/*.json 与 *.md（论文第 4 章的数据来源）
"""
import json
import os
import platform
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lrrag import config                     # noqa: E402
from lrrag.corpus import load_jsonl          # noqa: E402
from lrrag.evaluate import evaluate_rows     # noqa: E402
from lrrag.reasoner import Reasoner          # noqa: E402

RES = os.path.join(ROOT, "experiments", "results")
os.makedirs(RES, exist_ok=True)

MODES = [
    ("bm25", "字符 n-gram BM25 检索基线"),
    ("tfidf", "字符 TF-IDF 余弦检索基线"),
    ("naive", "混合检索 + 规则抽取（朴素 RAG）"),
    ("astar", "RAG + A* 路径搜索"),
    ("mcts", "RAG + MCTS 路径搜索"),
    ("fused_nocal", "RAG + A*/MCTS 融合（无校准）"),
    ("full", "完整系统（+ 小样本特征校准与拒答）"),
]

METRIC_KEYS = ["EM", "F1", "MRR", "PathAcc", "PathSupport", "HallucinationRate",
               "AbstainRate", "Latency_ms"]
HEADERS = ["EM", "F1", "MRR", "PathAcc", "路径支撑率", "幻觉率", "拒答率", "平均延迟(ms)"]


def jdump(name, obj):
    with open(os.path.join(RES, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def md_table(rows, headers):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def run_modes(r, rows, modes):
    outs = {m: [] for m in modes}
    for q in rows:
        a = r.analyze(q["question"])       # 所有模式共享同一份中间结果，公平且省时
        for m in modes:
            outs[m].append(r.answer(q["question"], m, ctx=a))
    return outs


def metrics_of(r, rows, outs, threshold):
    return {m: evaluate_rows(rows, outs[m], threshold) for m in outs}


def main():
    test = load_jsonl(os.path.join(config.DATA_DIR, "qa_test.jsonl"))
    noisy = load_jsonl(os.path.join(config.DATA_DIR, "qa_test_noisy.jsonl"))

    r = Reasoner()
    calib, cal_samples = r.fit_calibrator()
    calib.save(os.path.join(RES, "calibrator.json"))
    thr = calib.threshold
    print("calibrator threshold =", thr)

    # ---------- 1. 主对比实验 ----------
    modes = [m for m, _ in MODES]
    outs = run_modes(r, test, modes)
    met = metrics_of(r, test, outs, thr)
    # 延迟必须在“每次重新检索+分析”的端到端调用上测量；复用 ctx 的耗时
    # 只代表后处理开销，不能拿来比较各模式的真实响应时间。
    lat_by_mode = {}
    for m in modes:
        lat_by_mode[m] = [r.answer(q["question"], m)["latency_ms"] for q in test]
        met[m]["Latency_ms"] = round(sum(lat_by_mode[m]) / len(lat_by_mode[m]), 4)
    jdump("main_metrics.json", met)
    tab = []
    for m, label in MODES:
        d = met[m]
        tab.append([label] + ["%.4f" % d[k] for k in METRIC_KEYS])
    with open(os.path.join(RES, "main_results.md"), "w", encoding="utf-8") as f:
        f.write("# 主对比实验结果（测试集 n=%d，可回答 %d，不可回答 %d）\n\n" %
                (len(test), sum(1 for x in test if x["answerable"]),
                 sum(1 for x in test if not x["answerable"])))
        f.write(md_table(tab, ["系统"] + HEADERS) + "\n\n")
        f.write("> 幻觉率 = 不可回答题给出具体答案，或可回答题给出错误答案的比例；")
        f.write("拒答率 = 输出「证据不足」的比例；PathAcc 仅在可回答题上计算。\n")
    print("main done")

    # ---------- 2. 消融实验 ----------
    r_word = Reasoner(use_char=False)          # 消融：去掉字符 n-gram，改用词级表示
    cal_word, _ = r_word.fit_calibrator()
    outs_word = run_modes(r_word, test, ["full"])
    met_word = metrics_of(r_word, test, outs_word, cal_word.threshold)
    abl = [
        ("完整系统", met["full"]),
        ("w/o 特征校准与拒答", met["fused_nocal"]),
        ("w/o 路径搜索（仅检索+规则）", met["naive"]),
        ("w/o MCTS（仅 A*）", met["astar"]),
        ("w/o A*（仅 MCTS）", met["mcts"]),
        ("w/o 字符 n-gram（词级表示）", met_word["full"]),
    ]
    jdump("ablation_metrics.json", {k: v for k, v in abl})
    tab = [[k] + ["%.4f" % v[x] for x in METRIC_KEYS] for k, v in abl]
    with open(os.path.join(RES, "ablation.md"), "w", encoding="utf-8") as f:
        f.write("# 消融实验结果\n\n" + md_table(tab, ["配置"] + HEADERS) + "\n")
    print("ablation done")

    # ---------- 3. 鲁棒性实验（字符噪声） ----------
    rob_modes = ["bm25", "naive", "fused_nocal", "full"]
    outs_n = run_modes(r, noisy, rob_modes)
    met_n = metrics_of(r, noisy, outs_n, thr)
    # 同时观察词级消融在字符噪声下的表现，避免仅凭干净测试集上 1–2 题
    # 的差异夸大字符 n-gram 的作用。
    outs_word_n = run_modes(r_word, noisy, ["full"])
    met_n["word_full"] = evaluate_rows(noisy, outs_word_n["full"], cal_word.threshold)
    jdump("robustness_metrics.json", met_n)
    tab = []
    for m in rob_modes + ["word_full"]:
        a = met_word["full"] if m == "word_full" else met[m]
        b = met_n[m]
        label = ("w/o 字符 n-gram（词级，完整系统）" if m == "word_full"
                 else dict(MODES)[m])
        tab.append([label, "%.4f" % a["EM"], "%.4f" % b["EM"],
                    "%.4f" % (a["EM"] - b["EM"]), "%.4f" % b["F1"],
                    "%.4f" % b["HallucinationRate"]])
    with open(os.path.join(RES, "robustness.md"), "w", encoding="utf-8") as f:
        f.write("# 字符噪声鲁棒性实验（每问 2 处字符级扰动，n=%d）\n\n" % len(noisy))
        f.write(md_table(tab, ["系统", "原始 EM", "噪声 EM", "EM 下降",
                               "噪声 F1", "噪声幻觉率"]) + "\n")
    print("robustness done")

    # ---------- 4. 按推理跳数分组 ----------
    by_hops = {}
    for h in [1, 2, 3]:
        sub = [x for x in test if x["hops"] == h]
        if not sub:
            continue
        idx = [i for i, x in enumerate(test) if x["hops"] == h]
        for name, mm in [("naive", "naive"), ("full", "full")]:
            sub_out = [outs[mm][i] for i in idx]
            by_hops.setdefault(h, {})[name] = evaluate_rows(sub, sub_out, thr)
    jdump("by_hops.json", by_hops)
    tab = []
    for h, d in by_hops.items():
        tab.append(["%d 跳" % h, d["naive"]["n"], "%.4f" % d["naive"]["EM"],
                    "%.4f" % d["full"]["EM"], "%.4f" % d["full"]["PathAcc"]])
    with open(os.path.join(RES, "by_hops.md"), "w", encoding="utf-8") as f:
        f.write("# 按推理跳数分组的 EM / 路径准确率\n\n")
        f.write(md_table(tab, ["跳数", "题数", "朴素 RAG EM",
                               "完整系统 EM", "完整系统 PathAcc"]) + "\n")
    print("by_hops done")

    # ---------- 5. 校准器与置信度分布 ----------
    cin = {
        "threshold": thr,
        "weights": dict(zip(calib.to_dict()["feature_names"],
                            [round(w, 4) for w in calib.w])),
        "bias": round(calib.b, 4),
        "n_calibration_samples": len(cal_samples),
        "positive": sum(1 for _, y in cal_samples if y == 1),
        "negative": sum(1 for _, y in cal_samples if y == 0),
    }
    jdump("calibration_info.json", cin)
    with open(os.path.join(RES, "calibration.md"), "w", encoding="utf-8") as f:
        f.write("# 小样本特征校准器\n\n")
        f.write("- 校准样本：%d 条（正例 %d / 负例 %d），自动选取置信阈值 τ = %.2f\n\n" %
                (cin["n_calibration_samples"], cin["positive"], cin["negative"], thr))
        f.write(md_table([[k, "%.4f" % v] for k, v in cin["weights"].items()],
                         ["特征", "逻辑回归权重（标准化后）"]) + "\n")
    print("calibration done")

    # ---------- 6. 逐题明细（供人工评估抽样与错误分析） ----------
    detail = []
    for q, o in zip(test, outs["full"]):
        detail.append({"qid": q["qid"], "question": q["question"],
                       "question_zh": q["question_zh"], "gold": q["gold_answer"],
                       "gold_path": q["gold_path"], "hops": q["hops"],
                       "answerable": q["answerable"], "pred": o["answer"],
                       "abstain": o["abstain"], "confidence": o["confidence"],
                       "path": o["path"], "relations_zh": o["relations_zh"]})
    jdump("per_question_full.json", detail)

    # ---------- 7. 端到端延迟（不复用中间结果，完整跑检索+搜索+校准） ----------
    e2e = [r.answer(q["question"], "full")["latency_ms"] for q in test]
    lat = {"n": len(e2e), "mean_ms": round(sum(e2e) / len(e2e), 2),
           "min_ms": min(e2e), "max_ms": max(e2e),
           "note": "单次完整推理（检索+实体链接+A*+MCTS+校准+答案生成），Python %s 标准库，本机 CPU"
                   % platform.python_version()}
    jdump("latency.json", lat)
    with open(os.path.join(RES, "main_results.md"), "a", encoding="utf-8") as f:
        f.write("\n> 表中「平均延迟」为各模式逐题重新检索与分析的端到端单次调用耗时；")
        f.write("完整系统独立计时平均 %.2f ms（范围 %.2f–%.2f ms），见 `latency.json`。\n" %
                (lat["mean_ms"], lat["min_ms"], lat["max_ms"]))
    print("ALL DONE. threshold=%.2f  full EM=%.4f  hallucination=%.4f  e2e=%.2fms" %
          (thr, met["full"]["EM"], met["full"]["HallucinationRate"], lat["mean_ms"]))


if __name__ == "__main__":
    main()
