# -*- coding: utf-8 -*-
"""生成人工盲评样本与评分表（不编造评分结果）。

运行:  python human_eval/make_blind_samples.py
输出:  blind_samples.json / rating_sheet.csv / answer_key.csv / protocol.md
"""
import csv
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
HERE = os.path.join(ROOT, "human_eval")
from lrrag import config                              # noqa: E402
from lrrag.calibration import FeatureCalibrator      # noqa: E402
from lrrag.corpus import load_jsonl                  # noqa: E402
from lrrag.reasoner import Reasoner                  # noqa: E402

SYSTEMS = [
    ("naive", "朴素 RAG（检索+规则抽取）"),
    ("fused_nocal", "RAG + A*/MCTS 融合（无校准）"),
    ("full", "完整系统（+特征校准与拒答）"),
]
DIMENSIONS = ["正确性", "可解释性(路径可读性)", "语言流畅性", "无幻觉(不编造/敢拒答)"]


def main():
    cal_path = os.path.join(ROOT, "experiments", "results", "calibrator.json")
    cal = FeatureCalibrator.load(cal_path) if os.path.exists(cal_path) else None
    r = Reasoner(calibrator=cal)
    if not r.calibrator or not r.calibrator.trained:
        r.fit_calibrator()

    test = load_jsonl(os.path.join(config.DATA_DIR, "qa_test.jsonl"))
    # 抽样：优先覆盖 2 跳与不可回答题，保证盲评有区分度
    pick = [x for x in test if x["hops"] == 2][:6]
    pick += [x for x in test if not x["answerable"]][:2]
    pick += [x for x in test if x["hops"] == 1][:2]
    rng = random.Random(20260110)

    samples, sheet, key = [], [], []
    for i, q in enumerate(pick):
        ctx = r.analyze(q["question"])
        outs = {m: r.answer(q["question"], m, ctx=ctx) for m, _ in SYSTEMS}
        items = [{"sys": m, "name": n, "answer": outs[m]["answer"],
                  "path": outs[m]["path_nodes"], "relations": outs[m]["relations_zh"],
                  "confidence": outs[m]["confidence"]}
                 for m, n in SYSTEMS]
        rng.shuffle(items)
        labels = ["A", "B", "C"]
        for lb, it in zip(labels, items):
            it["label"] = lb
        samples.append({"sample_id": "S%02d" % (i + 1), "qid": q["qid"],
                        "question": q["question"], "question_zh": q["question_zh"],
                        "gold": q["gold_answer"], "answerable": q["answerable"],
                        "systems": items})
        sheet.append({
            "sample_id": "S%02d" % (i + 1), "question": q["question"],
            "question_zh": q["question_zh"],
            "A_answer": items[0]["answer"], "B_answer": items[1]["answer"],
            "C_answer": items[2]["answer"],
            **{d + "_" + lb: "" for lb in labels for d in DIMENSIONS},
            "备注": "",
        })
        for lb, it in zip(labels, items):
            key.append({"sample_id": "S%02d" % (i + 1), "label": lb,
                        "system": it["sys"], "system_name": it["name"],
                        "answer": it["answer"], "gold": q["gold_answer"] or "(不可回答)"})

    with open(os.path.join(HERE, "blind_samples.json"), "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)
    with open(os.path.join(HERE, "rating_sheet.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0].keys()))
        w.writeheader()
        w.writerows(sheet)
    with open(os.path.join(HERE, "answer_key.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0].keys()))
        w.writeheader()
        w.writerows(key)

    with open(os.path.join(HERE, "protocol.md"), "w", encoding="utf-8") as f:
        f.write("# 人工评估协议（盲评）\n\n")
        f.write("## 目的\n\n自动指标（EM/F1/MRR/PathAcc）无法衡量答案的**可解释性**与")
        f.write("**是否敢于拒答**等主观质量，因此设计人工盲评作为补充（论文第 4.6 节）。\n\n")
        f.write("## 材料\n\n- `blind_samples.json`：%d 个样本，每题 3 个系统输出，已随机打乱为 A/B/C。\n" % len(samples))
        f.write("- `rating_sheet.csv`：评分表（不含系统身份与标准答案）。\n")
        f.write("- `answer_key.csv`：**揭盲表**，评分完成后才打开。\n\n")
        f.write("## 评分维度（1–5 分，5 为最好）\n\n")
        for i, d in enumerate(DIMENSIONS, 1):
            f.write("%d. **%s**\n" % (i, d))
        f.write("\n系统：%s\n\n" % "、".join(n for _, n in SYSTEMS))
        f.write("## 流程\n\n")
        f.write("1. 评分者仅拿到 `rating_sheet.csv`，按问题与 A/B/C 答案独立打分；\n")
        f.write("2. 建议 3 名评分者，报告算术均值与评分者间一致性（Krippendorff α 或简单一致率）；\n")
        f.write("3. 打分完成后打开 `answer_key.csv` 揭盲，按系统聚合各维度均值。\n\n")
        f.write("## 当前状态（如实说明）\n\n")
        f.write("受课程作业条件限制，**本轮未组织多人盲评**，因此不给出人工评分的统计值；")
        f.write("已交付完整协议、盲评样本与空白评分表，可直接用于后续补充实验。")
        f.write("论文第 4.6 节仅报告评估设计与现状，未编造评分结果。\n")
    print("generated %d blind samples" % len(samples))


if __name__ == "__main__":
    main()
