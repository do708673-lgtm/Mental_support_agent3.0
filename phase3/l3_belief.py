# -*- coding: utf-8 -*-
"""
阶段3 模块③：L3 跨情境聚合（CBT 推理灵魂）

两条路径 + 一个闭环：
  路径A 中间信念：规则模板匹配 + 跨情境计数，≥3 个不同情境才升格为假设
  路径B 核心信念：对数域贝叶斯更新 + 证据权重 + KL 正则，输出永远是 hypothesis
  闭环   反证：用户否定 → 降低对应后验（可证伪），不让系统变成偏见放大器

关键红线：
  1. 后验是"系统多相信这个假设"，不是"用户有多无能"——绝不作为结论呈现
  2. 因果箭头是假设，不是事实
  3. 反证必须降后验，不能辩解
"""

import math
from collections import defaultdict

import contract


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-30, min(30, x))))


def _logit(p):
    p = max(1e-6, min(1 - 1e-6, p))
    return math.log(p / (1 - p))


class BeliefUpdater:
    """
    跨会话维护信念假设。每个 user_id 独立一套状态。
    """

    def __init__(self):
        # 中间信念观察: user_id -> rule -> set(contexts)
        self.intermediate_obs = defaultdict(lambda: defaultdict(set))
        # 核心信念: user_id -> belief -> {logit, evidence[], rejected}
        self.core = defaultdict(lambda: defaultdict(
            lambda: {"logit": _logit(contract.CORE_BELIEF_PRIOR),
                     "evidence": [], "rejected": False}
        ))

    # ------------------------------ 路径A：中间信念升格
    def observe_intermediate(self, user_id, rule, context):
        """记录一条中间信念观察。context 是可区分的情境标识。"""
        self.intermediate_obs[user_id][rule].add(context)

    def get_intermediate(self, user_id):
        """返回已升格与未升格的中间信念。"""
        promoted, observing = [], []
        for rule, contexts in self.intermediate_obs[user_id].items():
            item = {"rule": rule, "contexts": len(contexts),
                    "status": contract.BELIEF_STATUS if
                    len(contexts) >= contract.INTERMEDIATE_MIN_CONTEXTS else "observation",
                    "evidence_spans": sorted(contexts)}
            (promoted if item["status"] == contract.BELIEF_STATUS
             else observing).append(item)
        return {"promoted": promoted, "observing": observing}

    # ------------------------------ 路径B：核心信念贝叶斯更新
    def update_core(self, user_id, distortion_type, span, source,
                    posterior_hint=None):
        """
        用一条 L2 歪曲证据更新核心信念后验。

        对数域更新:
            logit_new = logit_old + w · log(P(e|h)/P(e|¬h))
        变分正则（限幅实现，压住单条强证据带飞后验）:
            delta = clip(delta, -λ·MAX_STEP, +λ·MAX_STEP)

        关键教训（12-12 调试）：初版实现为每轮 logit ← (1-λ)·logit + λ·prior，
        相当于每来一条证据就丢弃 λ 比例的既有累积，导致 4 条证据后验仍停在
        0.30，系统永远学不到东西。正则应该约束"单条证据的冲击"，
        而不是抹掉"历史证据的累积"。

        返回受影响的信念列表（每条都是 hypothesis）。
        """
        state = self.core[user_id]
        weight = contract.EVIDENCE_WEIGHT.get(source, 0.4)
        updated = []

        lik_map = contract.LIKELIHOOD.get(distortion_type, {})
        for belief, (p_e_h, p_e_not_h) in lik_map.items():
            s = state[belief]
            lr = math.log(p_e_h / p_e_not_h)
            delta = weight * lr
            # 限幅：λ 越大，单条证据能推动的后验变化越小（防单条情绪带飞）
            max_step = contract.KL_REGULARIZER * contract.MAX_LOGIT_STEP
            delta = max(-max_step, min(max_step, delta))
            s["logit"] += delta
            s["evidence"].append({
                "type": distortion_type, "span": span,
                "source": source, "weight": weight, "delta": round(delta, 4),
            })
            updated.append(self._render_belief(belief, s))

        return updated

    def _render_belief(self, belief, s):
        p = _sigmoid(s["logit"])
        return {
            "content": belief,
            # 显示值封顶（防"确定性"表述），但保留真实后验供反证检验。
            # 12-12 调试：初版只有一个封顶字段，反证让真实后验从 0.97→0.86
            # 时显示仍是 0.85，验收误判为"未下降"。
            "posterior": round(min(p, contract.POSTERIOR_DISPLAY_CAP), 4),
            "posterior_raw": round(p, 4),
            "status": contract.BELIEF_STATUS,   # 永远是 hypothesis
            "evidence": list(s["evidence"]),
            "rejected": s["rejected"],
        }

    def get_core(self, user_id):
        """返回当前所有核心信念假设（按后验降序）。"""
        items = [self._render_belief(b, s) for b, s in self.core[user_id].items()]
        return sorted(items, key=lambda x: -x["posterior"])

    # ------------------------------ 闭环：反证修正
    def apply_rebuttal(self, user_id, text, target_beliefs=None):
        """
        用户否定此前假设 → 降低对应后验。

        反证似然比固定为 <1（削弱），权重按用户主动陈述 1.0 计。
        返回被修正的信念列表。
        """
        if not any(cue in text for cue in contract.REBUTTAL_CUES):
            return []

        state = self.core[user_id]
        affected = target_beliefs or list(state.keys())
        w = contract.EVIDENCE_WEIGHT["user_statement"]
        rebuttal_lr = math.log(0.30 / 0.70)  # 反证似然比 <1
        changed = []
        for belief in affected:
            if belief not in state:
                continue
            s = state[belief]
            s["logit"] += w * rebuttal_lr
            s["evidence"].append({
                "type": "反证", "span": text[:40],
                "source": "user_statement", "weight": w,
            })
            if _sigmoid(s["logit"]) < contract.CORE_BELIEF_PRIOR * 0.6:
                s["rejected"] = True
            changed.append(self._render_belief(belief, s))
        return changed

    # ------------------------------ 中间信念规则提取
    @staticmethod
    def parse_intermediate_rules(text):
        """从文本中提取"如果…就…/我必须…"形式的规则候选。"""
        import re
        rules = []
        # 如果…就…
        for m in re.finditer(r"如果(.{2,20}?)[，,]?就(.{2,20}?)[。！？；,，]|$", text):
            if m.group(1) and m.group(2):
                rules.append(f"如果{m.group(1)}，就{m.group(2)}")
        # 必须 / 只有…才…
        if "必须" in text or "一定要" in text:
            rules.append(text.strip().rstrip("。！"))
        return rules


if __name__ == "__main__":
    updater = BeliefUpdater()

    print("[L3 信念更新] 演示：证据累积 → 正则压制 → 反证回落\n")
    # 三条不同情境的过度概括证据
    cases = [
        ("ctx1", "每次都是这样，我从来没做好过", "user_statement"),
        ("ctx2", "我总是把事情搞砸", "guided_probe"),
        ("ctx3", "我做什么都不行", "user_statement"),
        ("ctx4", "我今晚特别难受，感觉自己一无是处", "model_inferred"),
    ]
    for ctx, span, src in cases:
        updater.update_core("U-DEMO", "过度概括", span, src)
        p = [b for b in updater.get_core("U-DEMO") if b["content"] == "无能"][0]
        print(f"  + [{src:15s}] {span[:20]:22s} → 无能后验 {p['posterior']:.4f} "
              f"(证据 {len(p['evidence'])} 条)")
        # 中间信念升格
        for rule in BeliefUpdater.parse_intermediate_rules(span):
            updater.observe_intermediate("U-DEMO", rule, ctx)

    print("\n  中间信念:", updater.get_intermediate("U-DEMO"))
    print("\n  用户反证: '其实不是，我只是单纯不喜欢这件事'")
    changed = updater.apply_rebuttal("U-DEMO", "其实不是，我只是单纯不喜欢这件事")
    for b in changed:
        print(f"    {b['content']}: 后验 → {b['posterior']:.4f}, rejected={b['rejected']}")
    print("\n  最终输出（全部 hypothesis）:")
    for b in updater.get_core("U-DEMO"):
        print(f"    {b['content']}: p={b['posterior']} status={b['status']} "
              f"证据={len(b['evidence'])} 条")
