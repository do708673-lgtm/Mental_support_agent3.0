# -*- coding: utf-8 -*-
"""
阶段3 模块①+②：L2 语义抽取层

流水线：原始话语 → ELB 三段分解 → 歪曲识别 → 四元组输出

设计要点：
  1. 歪曲识别 = 阶段1 二分类模型（门控） + contract 规则模板（细粒度类型）
     —— 阶段1 模型只判断"有没有歪曲"，不假装它会 10 分类；
  2. 多标签并存：一句话可命中多类歪曲；
  3. 每条标签必须带证据 span 和 source，这是 L3 贝叶斯更新的输入契约；
  4. ELB 的 E 强度一律留空（suds_self_report=None），模型不代用户打分；
  5. B 为空不臆造，返回 needs_probe=True 触发追问。

输出四元组：(type, span, p, source)
"""

import os
import sys

import contract

# 复用阶段1 的零依赖模型代码
PHASE1_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase1")
sys.path.insert(0, PHASE1_DIR)
from baseline_pure import (  # noqa: E402
    LogisticRegression, build_vocab, compute_idf, load_data, vectorize,
)

MODEL_DATA = os.path.join(PHASE1_DIR, "data", "cogdis_train.txt")


class DistortionModel:
    """包装阶段1 的字符 n-gram + LR 二分类模型。"""

    def __init__(self, train_path=MODEL_DATA, seed=20241202):
        # 固定随机种子：阶段1 的 LR 用 random.shuffle，不固定则每次概率不同，
        # ECE 校准与验收结果不可复现。
        import random
        random.seed(seed)
        samples = load_data(train_path)
        self.vocab = build_vocab(samples)
        self.idf = compute_idf(samples, set(self.vocab))
        self.vocab_idx = {tok: i for i, tok in enumerate(self.vocab)}
        X = [vectorize(t, self.vocab_idx, self.idf) for t, _ in samples]
        y = [lab for _, lab in samples]
        self.model = LogisticRegression(len(self.vocab))
        self.model.fit(X, y)

    def distortion_probability(self, text):
        """返回"该句含认知歪曲"的概率 p ∈ [0,1]。"""
        vec = vectorize(text, self.vocab_idx, self.idf)
        return self.model.predict_proba(vec)


def elb_decompose(text):
    """
    ELB 三段分解（规则基线）。
    按触发词把句子切成情绪/逻辑/行为片段；未命中的段留空，不臆造。
    返回 dict: {emotion, logic, behavior, suds_self_report, needs_probe}
    """
    # 按中文标点切分小句，保留原文片段
    import re
    clauses = [c.strip() for c in re.split(r"[，。！？；、,!?;]", text) if c.strip()]

    result = {"emotion": "", "logic": "", "behavior": "",
              "suds_self_report": None, "needs_probe": False}

    for clause in clauses:
        if not result["emotion"] and any(cue in clause for cue in contract.ELB_CUES["emotion"]):
            result["emotion"] = clause
        if not result["logic"] and any(cue in clause for cue in contract.ELB_CUES["logic"]):
            result["logic"] = clause
        if not result["behavior"] and any(cue in clause for cue in contract.ELB_CUES["behavior"]):
            result["behavior"] = clause

    # 若整句都没命中任何段，至少把原句放进 logic（保证有可分析内容）
    if not result["emotion"] and not result["logic"] and not result["behavior"]:
        result["logic"] = text

    # B 为空 → 触发追问，不编造行为
    result["needs_probe"] = not bool(result["behavior"])
    return result


def classify_types(text):
    """
    细粒度类型打标：规则模板匹配。
    返回 [(type, span)] 列表，可能多标签。
    """
    hits = []
    for dtype, patterns in contract.DISTORTION_PATTERNS.items():
        for pat in patterns:
            if pat in text:
                hits.append((dtype, pat))
                break  # 同一类型只记一次，span 取首个命中词
    return hits


def extract(text, model=None, source="user_statement"):
    """
    L2 主入口。

    参数:
        text: 用户话语（单句）
        model: DistortionModel 实例；None 时内部创建（慢，建议外部复用）
        source: 证据来源 user_statement / guided_probe / model_inferred

    返回:
        {
          "text": ...,
          "elb": {...},
          "distortions": [{"type","span","p","source"}],  # 四元组
          "needs_probe": bool,
          "gated": bool   # 二分类模型是否判定含歪曲
        }
    """
    if model is None:
        model = DistortionModel()

    elb = elb_decompose(text)
    p_gate = model.distortion_probability(text)
    gated = p_gate >= contract.DISTORTION_THRESHOLD

    # 规则命中即输出，不被模型门控一票否决。
    # 概率取 max(门控概率, 规则置信度地板)：
    #   模型认得出 → 用模型概率（有区分度）；
    #   模型认不出但规则明确命中 → 用规则地板（确定性证据）。
    # 12-12 调试：初版串联门控把"这辈子算是完了"这类灾难化漏掉。
    type_hits = classify_types(text)
    distortions = []
    for dtype, span in type_hits:
        import re
        clauses = [c.strip() for c in re.split(r"[，。！？；、,!?;]", text) if c.strip()]
        full_span = next((c for c in clauses if span in c), span)
        p = max(p_gate, contract.RULE_MATCH_CONFIDENCE) if not gated else p_gate
        distortions.append({
            "type": dtype,
            "span": full_span,
            "p": round(p, 4),
            "source": source,
        })

    return {
        "text": text,
        "elb": elb,
        "distortions": distortions,
        "needs_probe": elb["needs_probe"],
        "gated": gated,
        "gate_probability": round(p_gate, 4),
    }


if __name__ == "__main__":
    print("[L2 语义抽取层] 加载阶段1模型...")
    model = DistortionModel()
    tests = [
        "他们肯定都觉得我特别蠢，我以后再也不想发言了。",
        "这次项目汇报搞砸了，我这辈子算是完了。",
        "今天出门走了走，感觉比预期好一点。",
        "每次都是这样，我从来就没把任何一件事做好过。",
    ]
    for t in tests:
        r = extract(t, model)
        print("\n句:", t)
        print("  ELB:", r["elb"])
        print("  门控概率:", r["gate_probability"], "| 需追问:", r["needs_probe"])
        for d in r["distortions"]:
            print(f"  歪曲: [{d['type']}] p={d['p']} span='{d['span']}' source={d['source']}")
