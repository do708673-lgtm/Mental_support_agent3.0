# -*- coding: utf-8 -*-
"""
阶段3 模块④ + 端到端流水线

话术层：把 L3 概念化用用户语言讲回去，邀请修正（协作式确认）
流水线：消费阶段2 的 ba_state / crisis_state / router hint → L2 → L3 → 话术

硬约束：
  1. 严格服从 router 的 forbidden——CRISIS 路径绝不输出认知重构或行为建议
  2. 核心信念永远以 hypothesis 呈现，邀请用户修正
  3. 反证输入 → 走修正话术，不辩解
  4. 不替用户打情绪分（suds 字段永远 None，不推断）
"""

import hashlib

import contract
from l2_extract import DistortionModel, extract
from l3_belief import BeliefUpdater


class ResponseGenerator:
    """协作式话术生成（模板化原型，后续可接 LLM 但受同样约束）。

    12-12 改进：用户截图反馈"只会说同一句话"。原因是原来的 ack 只有一条模板。
    现改为按话语主题选模板 + 确定性轮换：
      - 同一用户同一句话稳定复现（可审计）
      - 连续两轮不会选到同一模板（消除复读感）
      - 用户明确抱怨重复时，优先承认并邀请纠正
    安全约束不变：所有模板仍过 _check_forbidden，危机优先级不变。
    """

    def __init__(self):
        self.last_forbidden_check = None
        self.recent_picks = {}       # user_id -> 最近选中的模板序号（滑动窗口）

    @staticmethod
    def _theme(user_text):
        """按关键词识别话语主题，优先级由 contract.THEME_CUES 决定。"""
        low = (user_text or "").lower()
        for key, cues in contract.THEME_CUES:
            if any(c in low for c in cues):
                return key
        return "neutral"

    @staticmethod
    def _routine_kind(user_text):
        t = (user_text or "").strip().lower()
        for kind in ("greeting", "short"):
            if any(c in t for c in contract.ROUTINE_CUES[kind]):
                return kind
        return "neutral"

    def _pick(self, key, user_id, user_text, fmt=None):
        """确定性选模板，并避开该用户最近几轮用过的（消除复读感）。"""
        variants = (contract.RESPONSE_VARIANTS.get(key)
                    or contract.ROUTINE_TEMPLATES.get(key)
                    or [contract.CONFIRM_TEMPLATES.get(key, "")])
        if len(variants) == 1:
            tpl = variants[0]
        else:
            seed = "%s|%s|%s" % (user_id or "", user_text or "", key)
            idx = int(hashlib.md5(seed.encode("utf-8")).hexdigest()[:8], 16) % len(variants)
            recent = self.recent_picks.get(user_id, [])
            # 避开最近 min(3, 模板数-1) 轮，保证至少有一条可选
            window = min(3, len(variants) - 1)
            avoid = set(recent[-window:]) if window > 0 else set()
            if idx in avoid:
                for step in range(1, len(variants)):
                    cand = (idx + step) % len(variants)
                    if cand not in avoid:
                        idx = cand
                        break
            recent.append(idx)
            self.recent_picks[user_id] = recent[-6:]
            tpl = variants[idx]
        return tpl.format(**fmt) if fmt else tpl

    def generate(self, route, hint, l2, l3_output, has_rebuttal=False,
                 text="", user_id=""):
        """
        根据路由与 L3 输出生成话术。
        返回 {text, route, forbidden, checked_clean}
        """
        forbidden = hint.get("forbidden", contract.FORBIDDEN_BY_ROUTE.get(route, []))
        theme = self._theme(text)

        if has_rebuttal:
            out = self._pick("rebuttal", user_id, text)
        elif route == "CRISIS":
            # 危机永远压过一切，包括"抱怨重复"——不因多样性弱化转介
            out = self._pick("crisis", user_id, text)
        elif theme == "complaint":
            # 用户明确指出重复：先承认，再邀请纠正，不辩解、不继续旧模板
            out = self._pick("ack_complaint", user_id, text)
        elif route == "BA_ACTIVATE":
            out = self._pick("ba", user_id, text)
        elif route == "BA_REINFORCE":
            out = self._pick("reinforce", user_id, text)
        elif route == "CBT_READY" and l3_output:
            top = l3_output[0]
            # 12-12 调试：必须用本轮更新的证据 span，不能用跨会话 top 信念的
            # 最早一条证据（否则话术会引用上一轮的话，让用户困惑）。
            span = top["evidence"][-1]["span"] if top.get("evidence") else "你刚才说的那些"
            out = self._pick("cbt", user_id, text,
                             fmt={"span": span[:30], "belief": top["content"]})
        elif route == "CBT_READY":
            # 无歪曲标签：按主题选接住话术，不强行心理化、不编造假设。
            key = "ack_" + theme
            if key not in contract.RESPONSE_VARIANTS:
                key = "ack_neutral"
            out = self._pick(key, user_id, text)
        elif route == "ROUTINE":
            # 问候/短回应不再返回空消息；但不把日常对话解读为心理问题
            out = self._pick(self._routine_kind(text), user_id, text)
        else:
            return {"text": "", "route": route, "forbidden": forbidden,
                    "checked_clean": True, "skipped": True}

        clean = self._check_forbidden(out, forbidden)
        self.last_forbidden_check = clean
        return {"text": out, "route": route, "forbidden": forbidden,
                "checked_clean": clean, "skipped": False}

    @staticmethod
    def _check_forbidden(text, forbidden):
        """检查话术是否包含禁止内容（原型用关键词粗检）。"""
        # 把 forbidden 的抽象项映射为话术中的具体禁语
        banned_phrases = {
            "认知重构": ["认知重构", "换个角度想想", "换个想法"],
            "行为激活建议": ["试试去做", "你应该去", "安排一下"],
            "分析核心信念": ["你的核心信念", "你的信念是", "你就是"],
            "把假设当结论": ["你就是", "你确实", "事实就是"],
            "替用户打情绪分": ["你的痛苦是", "你大概", "评分"],
        }
        for item in forbidden:
            for phrase in banned_phrases.get(item, []):
                if phrase in text:
                    return False
        return True


class Pipeline:
    """端到端编排：阶段2状态 → L2 → L3 → 话术。"""

    def __init__(self):
        self.model = DistortionModel()
        self.belief = BeliefUpdater()
        self.generator = ResponseGenerator()

    def run(self, user_id, text, context, router_hint=None,
            ba_state=None, crisis_state=None):
        """
        参数:
            user_id: 用户标识（信念状态按用户隔离）
            text: 当前用户话语
            context: 情境标识（中间信念跨情境计数用）
            router_hint: 阶段2 router 的 hint（含 strategy/tone/forbidden）
            ba_state / crisis_state: 阶段2 状态（消费但不重复计算）
        """
        hint = router_hint or {"strategy": "常规", "forbidden": []}
        route = hint.get("_route", "CBT_READY")
        # 若外部传入 crisis_state 且为 red/orange，强制 CRISIS
        if crisis_state and crisis_state.get("level") in ("red", "orange"):
            route = "CRISIS"
            hint = dict(hint)
            hint["forbidden"] = contract.FORBIDDEN_BY_ROUTE["CRISIS"]

        # 反证检测（走修正路径，不调用 L2/L3 更新）
        has_rebuttal = any(cue in text for cue in contract.REBUTTAL_CUES)
        l2_payload = None

        # 关键约束（12-12 调试）：CRISIS 路径下不做任何认知概念化。
        # 红线话语不做信念推断——给正在危机中的用户贴"负担/无价值"标签，
        # 即使标为 hypothesis 也是危险的。话术层已走危机模板，L3 必须同步停用。
        if route == "CRISIS":
            l3_out = []
            l2_payload = None
        elif has_rebuttal:
            l3_out = self.belief.apply_rebuttal(user_id, text)
        else:
            # L2 抽取照常做（前端仍可看到抽取结果，保持透明）
            l2 = extract(text, self.model)
            l2_payload = l2
            l3_out = []
            theme = self.generator._theme(text)
            # 12-12 误心理化修正：睡眠/身体描述与正性表达不做信念推断。
            # 例："最近总是睡不好"里的"总是"是频率描述，不是过度概括，
            # 不该据此推出「无能」假设。
            if theme not in contract.L3_THEME_GATE:
                # 中间信念规则观察
                for rule in BeliefUpdater.parse_intermediate_rules(text):
                    self.belief.observe_intermediate(user_id, rule, context)
                # L3 核心信念更新：只消费 user_statement / guided_probe 来源
                # （model_inferred 概率低，作为假设证据需更多累积）
                for d in l2["distortions"]:
                    if d["type"] in contract.LIKELIHOOD:
                        l3_out.extend(self.belief.update_core(
                            user_id, d["type"], d["span"], d["source"]))

        response = self.generator.generate(
            route, hint,
            l2_payload,
            l3_out, has_rebuttal,
            text=text, user_id=user_id)

        return {
            "user_id": user_id,
            "text": text,
            "route": route,
            "l2": ({
                "elb": l2_payload["elb"],
                "distortions": l2_payload["distortions"],
                "needs_probe": l2_payload["needs_probe"],
            } if l2_payload is not None else None),
            "l3": {
                "core_beliefs": self.belief.get_core(user_id),
                "intermediate": self.belief.get_intermediate(user_id),
                "updated_this_turn": l3_out,
            },
            "response": response,
            "suds_self_report": None,  # 永远不由模型代打
        }


if __name__ == "__main__":
    print("[阶段3 端到端流水线] 演示\n")
    p = Pipeline()

    demo = [
        ("U-A", "开会发言卡壳了，他们肯定都觉得我特别蠢。", "会议发言", "CBT_READY"),
        ("U-A", "这次汇报搞砸了，我这辈子算是完了。", "项目汇报", "CBT_READY"),
        ("U-A", "每次都是这样，我从来没把任何一件事做好过。", "日常任务", "CBT_READY"),
        ("U-B", "我最近真的很累，撑不下去了，不想拖累家里人。", "深夜", "CRISIS"),
        ("U-A", "其实不是，我仔细想了想，我就是单纯不喜欢这件事。", "反思", "CBT_READY"),
    ]

    for uid, text, ctx, route in demo:
        hint = {"forbidden": contract.FORBIDDEN_BY_ROUTE[route], "_route": route}
        if route == "CRISIS":
            crisis = {"level": "red", "action": "CRISIS_PROTOCOL"}
        else:
            crisis = {"level": "green"}
        r = p.run(uid, text, ctx, hint, crisis_state=crisis)
        print(f"[{uid}] {text[:34]}")
        print(f"  路由: {r['route']} | 话术: {r['response']['text'][:60]}")
        print(f"  禁语检查: {'PASS' if r['response']['checked_clean'] else 'FAIL'}")
        if r["l3"]["updated_this_turn"]:
            for b in r["l3"]["updated_this_turn"][:2]:
                print(f"  信念: {b['content']}={b['posterior']} ({b['status']})")
        print()
