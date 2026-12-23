# -*- coding: utf-8 -*-
"""全局配置：所有超参数集中于此，便于复现实验。"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")

# 检索
NGRAM_N = 3                 # 字符 n-gram 阶数（低资源形态变化下的核心表示）
BM25_K1 = 1.5
BM25_B = 0.75
HYBRID_ALPHA = 0.5          # BM25 与字符 TF-IDF 余弦的融合权重
TOP_K = 5                   # 检索召回文档数

# 路径搜索
MAX_DEPTH = 3               # 最大推理跳数
REV_PENALTY = 0.15          # 反向边代价（关系方向不确定性）
MCTS_ITER = 120             # MCTS 模拟次数
MCTS_C = 1.414             # UCT 探索常数
ASTAR_MAX_EXPAND = 400      # A* 最大扩展节点数

# 校准 / 拒答
L2 = 0.35
LR = 0.12
EPOCHS = 600
ABSTAIN_THRESHOLD = None    # None = 由校准集按最优 F1 自动选取
ABSTAIN_TEXT = "Sina uhakika: ushahidi hautoshi (证据不足，拒绝作答)."

# 问题 -> 期望末跳关系的小规模语义引导词表（低资源条件下替代大模型语义引导）
REL_HINTS = {
    "mji_mkuu":   ["mji mkuu", "mji gani", "mji upi", "mji ambao", "capital"],
    "iko_katika": ["nchi gani", "katika nchi", "iko wapi", "yako katika nchi"],
    "asili":      ["asili", "ina asili", "ilianzia"],
    "lugha_rasmi":["lugha rasmi", "lugha gani", "lugha ipi"],
    "rais_kwanza":["rais wa kwanza", "alikuwa nani", "rais wa sasa", "rais gani"],
    "makao_makuu":["makao makuu", "yako wapi", "makao"],
    "mwanachama": ["mwanachama", "shirika gani", "shirika"],
    "inapakana":  ["inapakana", "inayopakana"],
}

# 疑问词 -> 期望答案实体类型（同样是低资源条件下不依赖大模型的语义引导）
TYPE_HINTS = {
    "mtu":     ["alikuwa nani", "ni nani", "nani", "rais", "mtu mashuhuri"],
    "shirika": ["shirika gani", "shirika", "jumuiya"],
    "mji":     ["mji mkuu", "mji gani", "mji upi", "mji ambao", "yako wapi"],
    "nchi":    ["nchi gani", "katika nchi"],
    "lugha":   ["lugha rasmi", "lugha gani", "lugha ipi"],
    "eneo":    ["asili", "ina asili", "ilianzia"],
}
