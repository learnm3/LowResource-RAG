# -*- coding: utf-8 -*-
"""语料加载与低资源语言文本表示：Unicode 归一化 + 字符 n-gram。

低资源语言（斯瓦希里语）形态丰富、词表覆盖低，词级 one-hot 检索容易因
前缀变化与拼写变体失效；字符 n-gram 能共享词干片段，是本系统的表示基础。
"""
import json
import math
import os
import re
import unicodedata
from collections import Counter

from . import config


def normalize(text):
    """NFKC 归一化、小写、去标点、合并空白。"""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def grams(text, n=config.NGRAM_N):
    """词内字符 n-gram（带 ^ $ 边界）+ 词本身，返回 Counter。

    例: "Dodoma" -> ^do, dod, odo, dom, oma, ma$, dodoma
    """
    c = Counter()
    for w in normalize(text).split():
        if n > 1:
            padded = "^" + w + "$"
            for i in range(len(padded) - n + 1):
                c[padded[i:i + n]] += 1
        c[w] += 1
    return c


def gram_set(text, n=config.NGRAM_N):
    return set(grams(text, n))


def gram_cosine(a, b):
    """字符 n-gram 集合的余弦相似度（二值权重），用于实体链接与语义引导。"""
    ga, gb = gram_set(a), gram_set(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / math.sqrt(len(ga) * len(gb))


def load_jsonl(name):
    with open(name, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(data_dir=None):
    """返回 (docs, triples, entities)。

    docs: 文档知识卡；triples: (head, rel, tail) 列表，顺序即 rid；
    entities: id -> 名称/中文/类型。
    """
    d = data_dir or config.DATA_DIR
    docs = load_jsonl(os.path.join(d, "docs.jsonl"))
    triples = []
    for doc in docs:
        for r in doc["relations"]:
            while len(triples) <= r["rid"]:
                triples.append(None)
            triples[r["rid"]] = (r["head"], r["rel"], r["tail"])
    # entities.json 是权威名称表（含无独立文档的尾实体），避免名称退化为 id
    ep = os.path.join(d, "entities.json")
    if os.path.exists(ep):
        with open(ep, "r", encoding="utf-8") as f:
            entities = {k: tuple(v) for k, v in json.load(f).items()}
    else:
        entities = {}
        for doc in docs:
            entities[doc["entity"]] = (doc["title"], doc.get("title_zh", ""), "")
        for h, rel, t in triples:
            entities.setdefault(t, (t, "", ""))
    return docs, triples, entities
