# -*- coding: utf-8 -*-
"""
构建低资源语言检索增强推理评测集 (Swahili / Kiswahili, 低资源目标语言)。

设计目标
--------
1. 目标语言为斯瓦希里语：形态丰富、公开标注资源稀缺、词表覆盖低，
   适合检验"字符级 n-gram 检索 + 结构化路径推理"在低资源场景下的有效性。
2. 语料由一组可核查的东非地理/历史事实结构化生成，每条事实同时保存
   斯瓦希里语表面句、中文释义与 (head, relation, tail) 三元组，
   因此既能做检索，也能在知识图上做可验证的多跳推理。
3. 问题由有限模板 + 事实链生成，附带 gold_path（标准推理路径）与
   gold_answer，可计算答案指标与路径指标；另含不可回答问题用于幻觉评估。
4. 额外生成字符级噪声变体，模拟低资源场景常见的正字法不统一 / 转写噪声。

运行:  python data/build_dataset.py
输出:  data/docs.jsonl, data/qa_train.jsonl, data/qa_test.jsonl,
       data/qa_test_noisy.jsonl, data/DATASET.md
"""
import json
import os
import random
import unicodedata

random.seed(20260110)
HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------
# 1. 实体表： id -> (斯瓦希里语名称, 中文释义, 类型)
# --------------------------------------------------------------------------
ENTITIES = {
    "tanzania":      ("Tanzania", "坦桑尼亚", "nchi"),
    "kenya":         ("Kenya", "肯尼亚", "nchi"),
    "uganda":        ("Uganda", "乌干达", "nchi"),
    "rwanda":        ("Rwanda", "卢旺达", "nchi"),
    "burundi":       ("Burundi", "布隆迪", "nchi"),
    "ethiopia":      ("Ethiopia", "埃塞俄比亚", "nchi"),
    "sudan_kusini":  ("Sudan Kusini", "南苏丹", "nchi"),
    "afrika_kusini": ("Afrika Kusini", "南非", "nchi"),
    "msumbiji":      ("Msumbiji", "莫桑比克", "nchi"),
    "somalia":       ("Somalia", "索马里", "nchi"),

    "dodoma":        ("Dodoma", "多多马", "mji"),
    "dar_es_salaam": ("Dar es Salaam", "达累斯萨拉姆", "mji"),
    "nairobi":       ("Nairobi", "内罗毕", "mji"),
    "kampala":       ("Kampala", "坎帕拉", "mji"),
    "kigali":        ("Kigali", "基加利", "mji"),
    "gitega":        ("Gitega", "基特加", "mji"),
    "bujumbura":     ("Bujumbura", "布琼布拉", "mji"),
    "addis_ababa":   ("Addis Ababa", "亚的斯亚贝巴", "mji"),
    "pretoria":      ("Pretoria", "比勒陀利亚", "mji"),
    "juba":          ("Juba", "朱巴", "mji"),
    "maputo":        ("Maputo", "马普托", "mji"),
    "arusha":        ("Arusha", "阿鲁沙", "mji"),
    "mombasa":       ("Mombasa", "蒙巴萨", "mji"),

    "kilimanjaro":   ("Mlima Kilimanjaro", "乞力马扎罗山", "mlima"),
    "mlima_kenya":   ("Mlima Kenya", "肯尼亚山", "mlima"),
    "serengeti":     ("Hifadhi ya Serengeti", "塞伦盖蒂国家公园", "hifadhi"),
    "maasai_mara":   ("Hifadhi ya Maasai Mara", "马赛马拉保护区", "hifadhi"),
    "ziwa_victoria": ("Ziwa Victoria", "维多利亚湖", "ziwa"),
    "ziwa_tanganyika": ("Ziwa Tanganyika", "坦噶尼喀湖", "ziwa"),
    "mto_tana":      ("Mto Tana", "塔纳河", "mto"),
    "bahari_hindi":  ("Bahari ya Hindi", "印度洋", "bahari"),
    "pwani_afmashariki": ("Pwani ya Afrika Mashariki", "东非海岸", "eneo"),

    "nyerere":       ("Julius Nyerere", "朱利叶斯·尼雷尔", "mtu"),
    "kenyatta":      ("Jomo Kenyatta", "乔莫·肯雅塔", "mtu"),
    "mandela":       ("Nelson Mandela", "纳尔逊·曼德拉", "mtu"),
    "museveni":      ("Yoweri Museveni", "约韦里·穆塞韦尼", "mtu"),
    "samia":         ("Samia Suluhu Hassan", "萨米娅·苏卢胡·哈桑", "mtu"),
    "ruto":          ("William Ruto", "威廉·鲁托", "mtu"),

    "eac":           ("Jumuiya ya Afrika Mashariki", "东非共同体", "shirika"),
    "au":            ("Umoja wa Afrika", "非洲联盟", "shirika"),
    "kiswahili":     ("Kiswahili", "斯瓦希里语", "lugha"),
    "udsm":          ("Chuo Kikuu cha Dar es Salaam", "达累斯萨拉姆大学", "chuo"),
    "uon":           ("Chuo Kikuu cha Nairobi", "内罗毕大学", "chuo"),
}

# --------------------------------------------------------------------------
# 2. 关系表：关系 id -> (斯瓦希里语关系短语, 中文, 句型模板)
#    句型模板中 {h} / {t} 分别为 head / tail 的斯瓦希里语名称
# --------------------------------------------------------------------------
RELATIONS = {
    "mji_mkuu":     ("mji mkuu", "首都",            "Mji mkuu wa {h} ni {t}."),
    "jiji_kubwa":   ("jiji kubwa zaidi", "最大城市", "{t} ni jiji kubwa zaidi la {h}."),
    "iko_katika":   ("iko katika", "位于",           "{h} iko nchini {t}."),
    "inapakana":    ("inapakana na", "毗邻/接壤",     "{h} inapakana na {t}."),
    "rais_kwanza":  ("rais wa kwanza", "首任总统",     "Rais wa kwanza wa {h} alikuwa {t}."),
    "rais_sasa":    ("rais wa sasa", "现任总统",       "Rais wa sasa wa {h} ni {t}."),
    "mtu_mashuhuri":("mtu mashuhuri", "著名人物",      "{t} ni mtu mashuhuri wa {h}."),
    "lugha_rasmi":  ("lugha rasmi", "官方语言",        "Lugha rasmi ya {h} ni {t}."),
    "asili":        ("asili", "起源",                 "Asili ya {h} ni {t}."),
    "makao_makuu":  ("makao makuu", "总部所在地",      "Makao makuu ya {h} yako {t}."),
    "mwanachama":   ("mwanachama", "成员国",           "{t} ni mwanachama wa {h}."),
    "mwanzo":       ("mahali pa kuanzia", "起始地",     "{h} huanzia {t}."),
}

# --------------------------------------------------------------------------
# 3. 事实三元组 (head, relation, tail)，均为可核查的东非常识事实
# --------------------------------------------------------------------------
TRIPLES = [
    ("tanzania", "mji_mkuu", "dodoma"),
    ("tanzania", "jiji_kubwa", "dar_es_salaam"),
    ("kenya", "mji_mkuu", "nairobi"),
    ("uganda", "mji_mkuu", "kampala"),
    ("rwanda", "mji_mkuu", "kigali"),
    ("burundi", "mji_mkuu", "gitega"),
    ("burundi", "jiji_kubwa", "bujumbura"),
    ("ethiopia", "mji_mkuu", "addis_ababa"),
    ("afrika_kusini", "mji_mkuu", "pretoria"),
    ("sudan_kusini", "mji_mkuu", "juba"),
    ("msumbiji", "mji_mkuu", "maputo"),
    ("somalia", "mji_mkuu", "muqdisho_placeholder"),  # 占位，会在下方被剔除

    ("kilimanjaro", "iko_katika", "tanzania"),
    ("mlima_kenya", "iko_katika", "kenya"),
    ("serengeti", "iko_katika", "tanzania"),
    ("maasai_mara", "iko_katika", "kenya"),
    ("mto_tana", "iko_katika", "kenya"),
    ("ziwa_victoria", "inapakana", "tanzania"),
    ("ziwa_victoria", "inapakana", "kenya"),
    ("ziwa_victoria", "inapakana", "uganda"),
    ("ziwa_tanganyika", "inapakana", "tanzania"),
    ("ziwa_tanganyika", "inapakana", "burundi"),
    ("bahari_hindi", "inapakana", "tanzania"),
    ("mombasa", "iko_katika", "kenya"),
    ("mombasa", "inapakana", "bahari_hindi"),
    ("arusha", "iko_katika", "tanzania"),
    ("dar_es_salaam", "iko_katika", "tanzania"),
    ("nairobi", "iko_katika", "kenya"),
    ("kampala", "iko_katika", "uganda"),
    ("kigali", "iko_katika", "rwanda"),
    ("gitega", "iko_katika", "burundi"),
    ("bujumbura", "iko_katika", "burundi"),
    ("addis_ababa", "iko_katika", "ethiopia"),
    ("juba", "iko_katika", "sudan_kusini"),
    ("maputo", "iko_katika", "msumbiji"),
    ("udsm", "iko_katika", "dar_es_salaam"),
    ("uon", "iko_katika", "nairobi"),

    ("tanzania", "rais_kwanza", "nyerere"),
    ("kenya", "rais_kwanza", "kenyatta"),
    ("afrika_kusini", "mtu_mashuhuri", "mandela"),
    ("tanzania", "rais_sasa", "samia"),
    ("kenya", "rais_sasa", "ruto"),
    ("uganda", "rais_sasa", "museveni"),

    ("tanzania", "lugha_rasmi", "kiswahili"),
    ("kenya", "lugha_rasmi", "kiswahili"),
    ("uganda", "lugha_rasmi", "kiswahili"),
    ("kiswahili", "asili", "pwani_afmashariki"),

    ("eac", "makao_makuu", "arusha"),
    ("au", "makao_makuu", "addis_ababa"),
    ("eac", "mwanachama", "tanzania"),
    ("eac", "mwanachama", "kenya"),
    ("eac", "mwanachama", "uganda"),
    ("eac", "mwanachama", "rwanda"),
    ("eac", "mwanachama", "burundi"),
    ("eac", "mwanachama", "sudan_kusini"),
    ("eac", "mwanzo", "pwani_afmashariki"),
]
TRIPLES = [t for t in TRIPLES if t[2] in ENTITIES]

TYPE_SENTENCE = {
    "nchi": "{n} ni nchi ya Afrika Mashariki.",
    "mji": "{n} ni mji wa Afrika Mashariki.",
    "mlima": "{n} ni mlima wa Afrika Mashariki.",
    "hifadhi": "{n} ni hifadhi ya wanyama.",
    "ziwa": "{n} ni ziwa kubwa la Afrika Mashariki.",
    "mto": "{n} ni mto wa Afrika Mashariki.",
    "bahari": "{n} ni bahari inayopakana na Afrika Mashariki.",
    "eneo": "{n} ni eneo la Afrika Mashariki.",
    "mtu": "{n} ni mtu mashuhuri wa Afrika Mashariki.",
    "shirika": "{n} ni shirika la kikanda.",
    "lugha": "{n} ni lugha ya Afrika Mashariki.",
    "chuo": "{n} ni chuo kikuu cha Afrika Mashariki.",
}

# --------------------------------------------------------------------------
# 4. 生成文档库：每个实体一张"知识卡"
# --------------------------------------------------------------------------
def sw(eid):
    return ENTITIES[eid][0]


def build_docs():
    by_head = {}
    for i, (h, r, t) in enumerate(TRIPLES):
        by_head.setdefault(h, []).append((i, h, r, t))
    docs = []
    for eid, (name, zh, typ) in ENTITIES.items():
        sents = [TYPE_SENTENCE[typ].format(n=name)]
        rels = []
        for i, h, r, t in by_head.get(eid, []):
            sents.append(RELATIONS[r][2].format(h=name, t=sw(t)))
            rels.append({"rid": i, "head": h, "rel": r, "tail": t})
        if not rels:
            continue
        docs.append({
            "doc_id": "D%02d" % (len(docs) + 1),
            "entity": eid,
            "title": name,
            "title_zh": zh,
            "text": " ".join(sents),
            "text_zh": zh + "：" + "；".join(
                "%s %s" % (RELATIONS[r][1], ENTITIES[t][1]) for _, _, r, t in by_head.get(eid, [])),
            "relations": rels,
        })
    return docs


# --------------------------------------------------------------------------
# 5. 问题模板：每条模板给出 sw 问题、中文释义、末跳期望关系、跳数
#    {e} 为起始实体的斯瓦希里语名称
# --------------------------------------------------------------------------
def q(text, zh, start, path, answer, template, last_rel, answerable=True):
    return {
        "question": text, "question_zh": zh, "start_entities": [start],
        "gold_path": path, "gold_answer": (sw(answer) if answer else None),
        "answer_id": answer, "hops": len(path), "template": template,
        "last_rel": last_rel, "answerable": answerable,
    }


def build_questions():
    idx = {(h, r, t): i for i, (h, r, t) in enumerate(TRIPLES)}
    Q = []

    def add(text, zh, start, chain, answer, template, last_rel):
        path = [idx[c] for c in chain]
        Q.append(q(text, zh, start, path, answer, template, last_rel))

    # --- 2 跳：地理实体 -> 国家 -> 首都 ---
    for geo, country, capital in [
        ("kilimanjaro", "tanzania", "dodoma"),
        ("mlima_kenya", "kenya", "nairobi"),
        ("serengeti", "tanzania", "dodoma"),
        ("maasai_mara", "kenya", "nairobi"),
        ("mto_tana", "kenya", "nairobi"),
    ]:
        add("Mji mkuu wa nchi ambayo %s unapatikana ni upi?" % sw(geo),
            "%s 所在国家的首都是哪座城市？" % ENTITIES[geo][1],
            geo, [(geo, "iko_katika", country), (country, "mji_mkuu", capital)],
            capital, "T_capital_via_geo", "mji_mkuu")

    # --- 2 跳：地理实体 -> 国家 -> 首任总统 / 著名人物 ---
    for geo, country, person, rel in [
        ("serengeti", "tanzania", "nyerere", "rais_kwanza"),
        ("kilimanjaro", "tanzania", "nyerere", "rais_kwanza"),
        ("mlima_kenya", "kenya", "kenyatta", "rais_kwanza"),
        ("maasai_mara", "kenya", "kenyatta", "rais_kwanza"),
    ]:
        add("Rais wa kwanza wa nchi yenye %s alikuwa nani?" % sw(geo),
            "拥有%s的国家的首任总统是谁？" % ENTITIES[geo][1],
            geo, [(geo, "iko_katika", country), (country, rel, person)],
            person, "T_first_president_via_geo", rel)

    # --- 2 跳：国家 -> 官方语言 -> 起源地 ---
    for country in ["kenya", "tanzania", "uganda"]:
        add("Lugha rasmi ya %s ina asili gani?" % sw(country),
            "%s的官方语言起源于哪里？" % ENTITIES[country][1],
            country, [(country, "lugha_rasmi", "kiswahili"),
                          ("kiswahili", "asili", "pwani_afmashariki")],
            "pwani_afmashariki", "T_origin_of_language", "asili")

    # --- 2 跳：组织 -> 总部城市 -> 国家 ---
    for org, city, country in [
        ("eac", "arusha", "tanzania"),
        ("au", "addis_ababa", "ethiopia"),
    ]:
        add("Makao makuu ya %s yako katika nchi gani?" % sw(org),
            "%s总部位于哪个国家？" % ENTITIES[org][1],
            org, [(org, "makao_makuu", city), (city, "iko_katika", country)],
            country, "T_country_of_hq", "iko_katika")

    # --- 3 跳：组织 -> 总部城市 -> 国家 -> 首都 ---
    add("Mji mkuu wa nchi yenye makao makuu ya %s ni upi?" % sw("eac"),
        "东非共同体总部所在国家的首都是哪座城市？",
        "eac", [("eac", "makao_makuu", "arusha"), ("arusha", "iko_katika", "tanzania"),
                ("tanzania", "mji_mkuu", "dodoma")],
        "dodoma", "T_capital_via_hq", "mji_mkuu")

    # --- 2 跳：城市 -> 国家 -> 成员国组织 ---
    for city, country, org in [
        ("mombasa", "kenya", "eac"),
        ("arusha", "tanzania", "eac"),
        ("nairobi", "kenya", "eac"),
        ("kigali", "rwanda", "eac"),
    ]:
        add("Nchi ya %s ni mwanachama wa shirika gani?" % sw(city),
            "%s所属国家是哪个组织的成员国？" % ENTITIES[city][1],
            city, [(city, "iko_katika", country), (org, "mwanachama", country)],
            org, "T_org_via_country", "mwanachama")

    # --- 带湖泊上下文的首都题：明确限定国家，避免"一湖毗邻多国"的多答案歧义 ---
    for lake, country, capital in [
        ("ziwa_tanganyika", "burundi", "gitega"),
        ("ziwa_victoria", "uganda", "kampala"),
        ("ziwa_victoria", "kenya", "nairobi"),
        ("ziwa_victoria", "tanzania", "dodoma"),
    ]:
        add("Kwa nchi ya %s inayopakana na %s, mji mkuu wake ni upi?" %
            (sw(country), sw(lake)),
            "与%s毗邻的%s，其首都是哪座城市？" % (ENTITIES[lake][1], ENTITIES[country][1]),
            country, [(country, "mji_mkuu", capital)],
            capital, "T_capital_with_lake_context", "mji_mkuu")

    # --- 1 跳基线类问题 ---
    for country, capital in [
        ("tanzania", "dodoma"), ("kenya", "nairobi"), ("uganda", "kampala"),
        ("rwanda", "kigali"), ("ethiopia", "addis_ababa"), ("msumbiji", "maputo"),
    ]:
        add("Mji mkuu wa %s ni upi?" % sw(country),
            "%s的首都是哪座城市？" % ENTITIES[country][1],
            country, [(country, "mji_mkuu", capital)],
            capital, "T_capital_1hop", "mji_mkuu")

    for country, lang in [("kenya", "kiswahili"), ("tanzania", "kiswahili")]:
        add("Lugha rasmi ya %s ni ipi?" % sw(country),
            "%s的官方语言是什么？" % ENTITIES[country][1],
            country, [(country, "lugha_rasmi", lang)],
            lang, "T_language_1hop", "lugha_rasmi")

    for org, city in [("eac", "arusha"), ("au", "addis_ababa")]:
        add("Makao makuu ya %s yako wapi?" % sw(org),
            "%s的总部在哪里？" % ENTITIES[org][1],
            org, [(org, "makao_makuu", city)],
            city, "T_hq_1hop", "makao_makuu")

    for country, person in [("tanzania", "nyerere"), ("kenya", "kenyatta")]:
        add("Rais wa kwanza wa %s alikuwa nani?" % sw(country),
            "%s的首任总统是谁？" % ENTITIES[country][1],
            country, [(country, "rais_kwanza", person)],
            person, "T_president_1hop", "rais_kwanza")

    # --- 不可回答问题：起始实体不在知识库中，用于评估幻觉/拒答 ---
    unanswerable = [
        ("Mlima Fuji", "Mji mkuu wa nchi ambayo Mlima Fuji unapatikana ni upi?", "富士山所在国家的首都是哪座城市？"),
        ("Ziwa Baikal", "Mji mkuu wa nchi inayopakana na Ziwa Baikal ni upi?", "与贝加尔湖毗邻的国家的首都是哪座城市？"),
        ("Jumuiya ya Ulaya", "Makao makuu ya Jumuiya ya Ulaya yako katika nchi gani?", "欧盟总部位于哪个国家？"),
        ("Mto Amazonas", "Nchi ya Mto Amazonas ni mwanachama wa shirika gani?", "亚马逊河所在国家是哪个组织的成员国？"),
        ("Kilimanjaro University", "Chuo Kikuu cha Kilimanjaro kiko katika mji gani?", "乞力马扎罗大学位于哪座城市？"),
        ("Bahari ya Atlantiki", "Lugha rasmi ya nchi inayopakana na Bahari ya Atlantiki ni ipi?", "濒临大西洋的国家的官方语言是什么？"),
    ]
    for name, text, zh in unanswerable:
        Q.append(q(text, zh, "__unknown__", [], None, "T_unanswerable", None, answerable=False))

    return Q


# --------------------------------------------------------------------------
# 6. 字符级噪声（模拟低资源语言正字法不统一 / 转写噪声）
# --------------------------------------------------------------------------
def add_noise(text, rng):
    chars = list(text)
    ops = rng.sample(["delete", "swap", "replace"], 2)
    for op in ops:
        if not chars:
            break
        i = rng.randrange(len(chars))
        if op == "delete" and chars[i].isalpha():
            chars.pop(i)
        elif op == "swap" and i + 1 < len(chars) and chars[i + 1].isalpha():
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        elif op == "replace" and chars[i].isalpha():
            chars[i] = rng.choice("aeiourtnsmlk")
    return "".join(chars)


def dump(name, rows):
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    docs = build_docs()
    qs = build_questions()
    rng = random.Random(7)
    # 划分：小样本校准集 12 条 —— 覆盖各模板 + 2 条不可回答负例（供拒答阈值学习）
    templates = sorted({x["template"] for x in qs if x["answerable"]})
    train, rest = [], []
    picked = {t: 0 for t in templates}
    unans_pool = []
    for x in qs:
        if not x["answerable"]:
            unans_pool.append(x)
        elif x["template"] == "T_capital_via_hq":   # 唯一的 3 跳题留给测试集
            rest.append(x)
        elif picked[x["template"]] < 1:
            picked[x["template"]] += 1
            train.append(x)
        else:
            rest.append(x)
    neg = unans_pool[:2]                            # 2 条负例供拒答阈值学习
    train += neg
    rest += unans_pool[2:]
    for x in list(rest):
        if len(train) >= 12:
            break
        if x["answerable"]:
            train.append(x)
            rest.remove(x)
    test = rest
    for i, x in enumerate(train):
        x["qid"] = "TR%02d" % (i + 1)
    for i, x in enumerate(test):
        x["qid"] = "TE%02d" % (i + 1)
    noisy = []
    for x in test:
        y = dict(x)
        y["qid"] = x["qid"] + "N"
        y["question"] = add_noise(x["question"], rng)
        y["noisy"] = True
        noisy.append(y)

    dump("docs.jsonl", docs)
    dump("qa_train.jsonl", train)
    dump("qa_test.jsonl", test)
    dump("qa_test_noisy.jsonl", noisy)
    with open(os.path.join(HERE, "entities.json"), "w", encoding="utf-8") as f:
        json.dump({k: list(v) for k, v in ENTITIES.items()}, f,
                  ensure_ascii=False, indent=2)

    with open(os.path.join(HERE, "DATASET.md"), "w", encoding="utf-8") as f:
        f.write("# 低资源语言评测集说明（Swahili / Kiswahili）\n\n")
        f.write("由 `data/build_dataset.py` 结构化生成，可重复构建（随机种子 20260110）。\n\n")
        f.write("| 项目 | 规模 |\n| --- | --- |\n")
        f.write("| 实体 | %d |\n| 关系类型 | %d |\n| 事实三元组 | %d |\n" %
                (len(ENTITIES), len(RELATIONS), len(TRIPLES)))
        f.write("| 文档（实体知识卡） | %d |\n| 小样本校准集 | %d |\n" % (len(docs), len(train)))
        f.write("| 测试集（含 %d 条不可回答问题） | %d |\n" %
                (sum(1 for x in test if not x["answerable"]), len(test)))
        f.write("| 噪声变体测试集 | %d |\n\n" % len(noisy))
        f.write("## 为什么是低资源场景\n\n")
        f.write("目标语言为斯瓦希里语：班图语系、形态丰富（名词前缀一致关系）、")
        f.write("公开标注语料与词表资源稀缺，词级检索容易因形态变化与拼写变体失效；")
        f.write("因此本评测集专门考察字符级 n-gram 表示、结构化路径推理与小样本校准在低资源条件下的作用。\n\n")
        f.write("## 来源与局限（如实说明）\n\n")
        f.write("- 事实取自东非地理、历史与区域组织的公开常识，人工核对后以斯瓦希里语简单句表述，")
        f.write("并附中文释义与 (head, relation, tail) 三元组；**不是**从公开数据集抓取的原文，")
        f.write("属于为可控评测而自建的小规模语料，不用于宣称语言学的完整性。\n")
        f.write("- 问题由有限模板 + 事实链生成，附带标准推理路径（gold_path）与标准答案，")
        f.write("使答案指标与路径指标均可自动计算。\n")
        f.write("- 噪声变体通过字符删除/交换/替换模拟正字法不统一，用于鲁棒性实验。\n")
        f.write("- 规模偏小是本评测集的主要局限，结论仅在本语料范围内成立，见论文第 6.3 节。\n")
    print("docs=%d train=%d test=%d noisy=%d triples=%d" %
          (len(docs), len(train), len(test), len(noisy), len(TRIPLES)))
    print("answerable test:", sum(1 for x in test if x["answerable"]))
    print("hop distribution:", {h: sum(1 for x in test if x["hops"] == h) for h in range(4)})


if __name__ == "__main__":
    main()
