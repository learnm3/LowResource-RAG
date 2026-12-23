# -*- coding: utf-8 -*-
"""A* 与 MCTS 推理路径搜索。

在检索证据约束的知识图上，搜索从问题实体到答案实体的多跳路径。
- A*：启发式 = 末跳关系语义引导分 + 终点检索证据分，代价含跳数与反向边惩罚；
- MCTS：UCT 选择 + 随机 rollout，奖励为候选路径评分，用于与 A* 互补并产生一致性特征。
"""
import heapq
import itertools
import math
import random

from . import config
from .corpus import gram_cosine, normalize

REL_PHRASE = {
    "mji_mkuu": "mji mkuu", "jiji_kubwa": "jiji kubwa zaidi",
    "iko_katika": "iko nchini", "inapakana": "inapakana na",
    "rais_kwanza": "rais wa kwanza", "rais_sasa": "rais wa sasa",
    "mtu_mashuhuri": "mtu mashuhuri", "lugha_rasmi": "lugha rasmi",
    "asili": "asili", "makao_makuu": "makao makuu",
    "mwanachama": "mwanachama", "mwanzo": "huanzia",
}


class PathSearcher:
    def __init__(self, graph, seed=42):
        self.g = graph
        self.rng = random.Random(seed)
        self._guid = {}
        self._tguid = {}

    def type_guidance(self, question):
        """疑问词 -> 期望答案类型，用于排除语义类型不符的候选。"""
        if question not in self._tguid:
            q = normalize(question)
            g = {}
            for typ, hints in config.TYPE_HINTS.items():
                s = 0.0
                for h in hints:
                    hn = normalize(h)
                    s = max(s, 1.0 if hn in q else gram_cosine(q, hn) * 0.8)
                g[typ] = s
            self._tguid[question] = g
        return self._tguid[question]

    def guidance(self, question):
        """问题 -> 各关系类型的语义引导强度（低资源条件下替代大模型引导）。"""
        if question not in self._guid:
            q = normalize(question)
            g = {}
            for rel, hints in config.REL_HINTS.items():
                s = 0.0
                for h in hints:
                    hn = normalize(h)
                    s = max(s, 1.0 if hn in q else gram_cosine(q, hn) * 0.8)
                g[rel] = s
            self._guid[question] = g
        return self._guid[question]

    # ------------------------------------------------------------------
    # 候选路径评分（供 A* 启发、MCTS 奖励与最终排序共用）
    # ------------------------------------------------------------------
    def candidate_score(self, question, start, answer, path, expected_rel,
                        evidence, evidence_rids, start_conf=1.0):
        """path: [(neighbor, rid, rel, forward), ...]"""
        if not path:
            return 0.0
        # 推理路径不应重复访问节点；答案也不能是起点或中间节点
        visited = [start] + [e[0] for e in path]
        if answer in visited[:-1]:
            return 0.0
        last_rel = path[-1][2]
        rel_score = 1.0 if (expected_rel and last_rel == expected_rel) else \
            (0.35 * gram_cosine(question, REL_PHRASE.get(last_rel, "")))
        if expected_rel and last_rel == expected_rel and not path[-1][3]:
            rel_score *= 0.90          # 末跳是反向边，轻微折扣
        ev = evidence.get(answer, 0.0)                     # 终点被检索证据覆盖程度
        coverage = sum(1 for e in path if e[1] in evidence_rids) / len(path)
        start_support = 1.0 if path[0][1] in evidence_rids else 0.0
        q = normalize(question)
        ans_name = self.g.name(answer)
        in_question = bool(normalize(ans_name) and normalize(ans_name) in q)
        rev = sum(1 for e in path if not e[3])
        length_fit = 1.0 / (1 + 0.18 * abs(len(path) - 2))
        g = self.guidance(question)
        path_guid = sum(1.0 if g.get(e[2], 0.0) >= 0.6 else g.get(e[2], 0.0) * 0.4
                        for e in path) / len(path)
        first_guid = g.get(path[0][2], 0.0)
        tg = self.type_guidance(question)
        atype = self.g.entities.get(answer, ("", "", ""))[2]
        expected_types = {k for k, v in tg.items() if v >= 0.6}
        type_bonus = (0.12 if atype in expected_types else
                      (-0.10 if expected_types else 0.0))
        s = (0.28 * rel_score + 0.15 * start_support + 0.12 * path_guid +
             0.10 * first_guid + 0.10 * ev + 0.05 * coverage +
             0.08 * length_fit + 0.10 * (0.0 if in_question else 1.0) +
             type_bonus - 0.04 * rev)
        if in_question:
            s -= 0.30                  # 答案已在问题中出现，通常为干扰项
        s *= (0.55 + 0.45 * start_conf)   # 起点实体链接置信度作为路径可信度先验
        return max(0.0, min(1.0, s))

    def _mk(self, question, start, node, path, expected_rel, evidence, ev_rids,
            src, start_conf=1.0):
        return {
            "answer": node, "start": start, "path": [e[1] for e in path],
            "relations": [e[2] for e in path], "length": len(path),
            "score": self.candidate_score(question, start, node, path,
                                          expected_rel, evidence, ev_rids, start_conf),
            "source": src,
        }

    # ------------------------------------------------------------------
    # A*
    # ------------------------------------------------------------------
    def astar(self, question, starts, expected_rel, evidence, ev_rids,
              max_depth=config.MAX_DEPTH):
        counter = itertools.count()
        pq, seen, cands = [], {}, {}
        conf = dict(starts)
        for s, link_conf in starts:
            g0 = 0.0
            h0 = self._heuristic(s, [], expected_rel, evidence)
            heapq.heappush(pq, (g0 + h0, next(counter), s, s, [], g0, link_conf))
        expanded = 0
        while pq and expanded < config.ASTAR_MAX_EXPAND:
            f, _, node, start, path, g, link_conf = heapq.heappop(pq)
            key = (node, tuple(e[1] for e in path))
            if key in seen:
                continue
            seen[key] = True
            expanded += 1
            if path:
                c = self._mk(question, start, node, path, expected_rel, evidence,
                             ev_rids, "A*", link_conf)
                ck = (c["answer"], tuple(c["path"]))
                if ck not in cands or c["score"] > cands[ck]["score"]:
                    cands[ck] = c
            if len(path) >= max_depth:
                continue
            visited = {start} | {x[0] for x in path}
            for e in self.g.adj.get(node, []):
                nb, rid, rel, fwd = e
                if nb in visited:               # 禁止回环
                    continue
                ng = g + 1.0 + (0.0 if fwd else config.REV_PENALTY)
                np = path + [e]
                h = self._heuristic(nb, np, expected_rel, evidence)
                heapq.heappush(pq, (ng + h, next(counter), nb, start, np, ng, link_conf))
        return sorted(cands.values(), key=lambda c: -c["score"])

    def _heuristic(self, node, path, expected_rel, evidence):
        """加权 A* 启发式：估计从当前节点到正确答案的剩余代价。"""
        rel_ok = 0.0
        if path and expected_rel and path[-1][2] == expected_rel:
            rel_ok = 1.0
        ev = evidence.get(node, 0.0)
        return 1.2 - 0.55 * rel_ok - 0.45 * ev + 0.12 * len(path)

    # ------------------------------------------------------------------
    # MCTS (UCT)
    # ------------------------------------------------------------------
    def mcts(self, question, starts, expected_rel, evidence, ev_rids,
             iterations=config.MCTS_ITER, max_depth=config.MAX_DEPTH):
        stats = {}      # (start, answer, path_tuple) -> [visits, total_reward]
        node_stat = {}  # (state_key, action_index) -> [visits, total_value]
        rng = self.rng
        conf = dict(starts)

        def actions(node, visited):
            return [e for e in self.g.adj.get(node, []) if e[0] not in visited]

        for start, _ in starts:
            for _ in range(iterations):
                node, path, visited = start, [], {start}
                trail = []
                # ---- selection / expansion (UCT) ----
                while len(path) < max_depth:
                    acts = actions(node, visited)
                    if not acts:
                        break
                    key = (start, node, tuple(e[1] for e in path))
                    total_n = sum(node_stat.get((key, i), [0, 0])[0]
                                  for i in range(len(acts)))
                    best_i, best_u = None, -1e9
                    for i in range(len(acts)):
                        n, v = node_stat.get((key, i), [0, 0.0])
                        u = (1.0 + config.MCTS_C * math.sqrt(math.log(total_n + 1) + 1e-9)
                             if n == 0 else
                             v / n + config.MCTS_C * math.sqrt(math.log(total_n + 1) / n))
                        if u > best_u:
                            best_u, best_i = u, i
                    e = acts[best_i]
                    trail.append((key, best_i))
                    path.append(e)
                    visited.add(e[0])
                    node = e[0]
                    if node_stat.get((key, best_i), [0, 0])[0] == 0:
                        break  # expansion
                # ---- simulation (random rollout)，逐步记录所有前缀路径 ----
                def record(p, nd):
                    if not p:
                        return 0.0
                    rw = self.candidate_score(question, start, nd, p, expected_rel,
                                              evidence, ev_rids, conf.get(start, 1.0))
                    k = (start, nd, tuple(e[1] for e in p))
                    st = stats.setdefault(k, [0, 0.0])
                    st[0] += 1
                    st[1] += rw
                    return rw

                reward = record(path, node)   # selection/expansion 得到的前缀也是候选
                while len(path) < max_depth:
                    acts = actions(node, visited)
                    if not acts:
                        break
                    e = rng.choice(acts)
                    path.append(e)
                    visited.add(e[0])
                    node = e[0]
                    reward = max(reward, record(path, node))
                for k, i in trail:
                    st = node_stat.setdefault((k, i), [0, 0.0])
                    st[0] += 1
                    st[1] += reward
        cands = []
        for (start, ans, pth), (n, tot) in stats.items():
            c = {"answer": ans, "path": list(pth), "relations": [],
                 "length": len(pth), "score": tot / n if n else 0.0,
                 "visits": n, "source": "MCTS", "start": start}
            # 用统一候选评分替代高方差的 rollout 平均奖励
            c["score"] = self._reconstruct_score(question, start, c, expected_rel,
                                                 evidence, ev_rids, conf.get(start, 1.0))
            cands.append(c)
        return sorted(cands, key=lambda c: -c["score"])

    def _reconstruct_score(self, question, start, c, expected_rel, evidence, ev_rids,
                           start_conf=1.0):
        """MCTS 只记录 rid 序列，按 rid 还原边方向后调用统一评分。"""
        path = []
        cur = c.get("start", start)
        for rid in c["path"]:
            e = next((x for x in self.g.adj.get(cur, []) if x[1] == rid), None)
            if e is None:
                e = (self.g.triples[rid][2], rid, self.g.triples[rid][1], True)
            path.append(e)
            cur = e[0]
        return self.candidate_score(question, start, c["answer"], path,
                                    expected_rel, evidence, ev_rids, start_conf)

    # ------------------------------------------------------------------
    # 融合
    # ------------------------------------------------------------------
    @staticmethod
    def fuse(astar, mcts, w_a=0.7, w_m=0.3):
        merged = {}
        for c in astar:
            k = (c["answer"], tuple(c["path"]))
            merged.setdefault(k, dict(c))["_a"] = c["score"]
            merged[k].setdefault("_m", 0.0)
        for c in mcts:
            k = (c["answer"], tuple(c["path"]))
            d = merged.setdefault(k, dict(c))
            d["_m"] = c["score"]
            d.setdefault("_a", 0.0)
        out = []
        for d in merged.values():
            # 以两路中的较高分为主，较低分与一致性只做小幅修正，
            # 避免"两路都出现但分低"的候选压过单路高分候选
            hi, lo = max(d["_a"], d["_m"]), min(d["_a"], d["_m"])
            agree = 1.0 if d["_a"] > 0 and d["_m"] > 0 else 0.0
            d["score"] = min(1.0, w_a * hi + w_m * lo + 0.06 * agree)
            d["agreement"] = agree
            d["source"] = "A*+MCTS" if d["agreement"] else d.get("source", "A*")
            out.append(d)
        return sorted(out, key=lambda c: -c["score"])
