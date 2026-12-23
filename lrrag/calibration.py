# -*- coding: utf-8 -*-
"""小样本特征校准与置信度门控（幻觉抑制）。

仅用少量标注样本（本项目 12 条）学习"当前候选答案是否可信"的线性判别模型，
把检索分数、路径分数、跳数、A*/MCTS 一致性、证据覆盖、关系匹配、实体链接置信度
等异质特征校准为可比较的概率；低于阈值即拒答，从而抑制幻觉。
"""
import json
import math

from . import config

FEATURE_NAMES = [
    "top1_retrieval", "top3_retrieval_mean", "path_score", "length_prior",
    "astar_mcts_agreement", "evidence_hit", "relation_match", "entity_link_conf",
]


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class FeatureCalibrator:
    def __init__(self):
        self.w = [0.0] * len(FEATURE_NAMES)
        self.b = 0.0
        self.mu = [0.0] * len(FEATURE_NAMES)
        self.sd = [1.0] * len(FEATURE_NAMES)
        self.threshold = 0.5
        self.trained = False

    def _std(self, f):
        return [(x - m) / s for x, m, s in zip(f, self.mu, self.sd)]

    def fit(self, samples):
        """samples: [(features:list, label:0/1), ...]"""
        X = [f for f, _ in samples]
        y = [l for _, l in samples]
        n, d = len(X), len(FEATURE_NAMES)
        self.mu = [sum(x[j] for x in X) / n for j in range(d)]
        self.sd = [max(1e-6, math.sqrt(sum((x[j] - self.mu[j]) ** 2
                                          for x in X) / n)) for j in range(d)]
        Z = [self._std(x) for x in X]
        w, b = [0.0] * d, 0.0
        for _ in range(config.EPOCHS):
            gw, gb = [0.0] * d, 0.0
            for z, yi in zip(Z, y):
                p = sigmoid(sum(w[j] * z[j] for j in range(d)) + b)
                err = p - yi
                gb += err
                for j in range(d):
                    gw[j] += err * z[j]
            b -= config.LR * gb / n
            for j in range(d):
                w[j] -= config.LR * (gw[j] / n + config.L2 * w[j] / n)
        self.w, self.b = w, b
        # 阈值：优先取"正例最低分与负例最高分"的最大间隔中点（小样本下更稳健），
        # 间隔不存在时退化为校准集上分类正确率最优的阈值
        probs = [self._p(z) for z in Z]
        pos = [p for p, yi in zip(probs, y) if yi == 1]
        neg = [p for p, yi in zip(probs, y) if yi == 0]
        if pos and neg and min(pos) - max(neg) > 0.05:
            best_t = (min(pos) + max(neg)) / 2.0
        else:
            best_t, best_acc = 0.5, -1.0
            for k in range(5, 96, 5):
                t = k / 100.0
                acc = sum(1 for p, yi in zip(probs, y)
                          if (p >= t) == (yi == 1)) / n
                if acc > best_acc:
                    best_acc, best_t = acc, t
        self.threshold = max(0.25, min(0.75, best_t))
        self.trained = True
        return self

    def _p(self, z):
        return sigmoid(sum(self.w[j] * z[j] for j in range(len(self.w))) + self.b)

    def predict_proba(self, f):
        if not self.trained:
            return 0.5
        return self._p(self._std(f))

    def accept(self, f):
        return self.predict_proba(f) >= self.threshold

    def to_dict(self):
        return {"w": self.w, "b": self.b, "mu": self.mu, "sd": self.sd,
                "threshold": self.threshold, "trained": self.trained,
                "feature_names": FEATURE_NAMES}

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        c = cls()
        for k, v in d.items():
            setattr(c, k, v)
        return c


def extract_features(hits, cand, expected_rel, evidence, link_conf, astar_top, mcts_top):
    """把一次推理的中间量压成 8 维可校准特征，全部落在 [0,1]。"""
    top1 = hits[0]["score"] if hits else 0.0
    top3 = sum(h["score"] for h in hits[:3]) / max(1, len(hits[:3]))
    agreement = 1.0 if (astar_top and mcts_top and
                        astar_top["answer"] == mcts_top["answer"]) else 0.0
    rel_match = 1.0 if (expected_rel and cand["relations"] and
                        cand["relations"][-1] == expected_rel) else 0.0
    if not cand["relations"] and expected_rel and cand["path"]:
        # MCTS 候选未记录关系，按最后一条 rid 还原
        pass
    return [
        top1, top3, min(1.0, cand["score"]), 1.0 - min(1.0, cand["length"] / 3.0),
        agreement, min(1.0, evidence.get(cand["answer"], 0.0)), rel_match,
        min(1.0, link_conf),
    ]
