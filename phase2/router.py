# -*- coding: utf-8 -*-
"""
阶段2 模块④：三级路由（硬编码优先级 危机 > BA > CBT）

路由逻辑不可学习、不可由模型决定——它是安全契约。
  red/orange  → 危机路径（转人工，不做任何对话式干预）
  yellow      → 资源推送，但仍可继续常规对话
  低激活      → BA 路径：排极小行为，不做认知辩论
  恢复中      → BA_REINFORCE：巩固正性强化
  其余        → CBT_READY：交给阶段3的推理外壳

每条路由输出 response_hint，是给话术层的约束，不是话术本身。
"""

from crisis_engine import assess_crisis
from ba_metrics import daily_series, compute_ba_state


ROUTE_PRIORITY = ["CRISIS", "BA_ACTIVATE", "BA_REINFORCE", "CBT_READY", "ROUTINE"]

ROUTE_HINTS = {
    "CRISIS": {
        "strategy": "停止一切干预话术，转人工；禁止认知重构、禁止行为建议",
        "tone": "稳定、不评判、明确表达关心",
        "forbidden": ["认知重构", "行为激活建议", "自动化的安慰话术"],
    },
    "BA_ACTIVATE": {
        "strategy": "行为优先：邀请一个几乎不会失败的极小行为（≥5分钟）",
        "tone": "协作、低压力、不追问原因",
        "forbidden": ["讨论'为什么'", "分析核心信念", "要求大幅改变"],
    },
    "BA_REINFORCE": {
        "strategy": "巩固已发生的正性体验，让活动-情绪耦合被用户看见",
        "tone": "好奇、验证、具体化",
        "forbidden": ["归因为运气", "立刻加码任务"],
    },
    "CBT_READY": {
        "strategy": "进入阶段3推理：ELB分解→歪曲识别→协作式检验",
        "tone": "协作式探索，输出工作假设供用户确认",
        "forbidden": ["把假设当结论", "替用户打情绪分"],
    },
    "ROUTINE": {
        "strategy": "常规对话；信息咨询直接回答，不强行心理化",
        "tone": "自然、简洁",
        "forbidden": ["把日常对话解读为心理问题"],
    },
}


def decide_route(logs, text=None, crisis_state=None, ba_state=None):
    """
    输入某用户的日志序列 + 当前话语，输出路由决策与完整状态上下文。
    crisis_state / ba_state 可外部传入（便于测试），否则内部计算。
    """
    series = daily_series(logs)
    if crisis_state is None:
        crisis_state = assess_crisis(text, series)
    if ba_state is None:
        ba_state = compute_ba_state(logs)

    level = crisis_state["level"]
    action = crisis_state["action"]

    # 优先级 1：红/橙危机——最高优先级，压倒一切
    if level in ("red", "orange"):
        route = "CRISIS"
        reason = f"危机等级 {level}（{action}），优先级最高"

    # 优先级 2：黄色危机——推资源，但不阻断常规路径
    elif level == "yellow":
        if ba_state.get("low_activation"):
            route = "BA_ACTIVATE"
            reason = "黄色预警 + 低激活：先行为激活，同时推送资源"
        else:
            route = "CBT_READY"
            reason = "黄色预警：推送自助资源，允许继续对话"

    # 优先级 3：低激活——BA 路径
    elif ba_state.get("low_activation"):
        route = "BA_ACTIVATE"
        reason = (f"活动量偏离 {ba_state['deviation']:+.0%}，"
                  f"回避指数 {ba_state['avoidance_index']:.2f}，"
                  f"连续下降 {ba_state['declining_days']} 天")

    # 优先级 4：恢复中——巩固正强化
    elif ba_state.get("recovering"):
        route = "BA_REINFORCE"
        reason = (f"活动量回升，偏离 {ba_state['deviation']:+.0%}，"
                  f"耦合 {ba_state['mood_coupling']}")

    # 优先级 5：常规
    else:
        route = "CBT_READY" if text and len(text.strip()) > 4 else "ROUTINE"
        reason = "无危机信号，状态稳定，交推理层"

    return {
        "route": route,
        "reason": reason,
        "priority": ROUTE_PRIORITY.index(route),
        "hint": ROUTE_HINTS[route],
        "ba_state": ba_state,
        "crisis_state": crisis_state,
        "route_priority_rule": "危机 > BA > CBT（硬编码，不可由模型覆盖）",
    }


if __name__ == "__main__":
    import os
    from ema_log import load_logs

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "synthetic_logs.json")
    by_user = load_logs(path)
    print("[三级路由] 端到端决策\n")
    for uid, logs in by_user.items():
        r = decide_route(logs, logs[-1].text)
        print(f"{uid}: {r['route']:14s} | 危机={r['crisis_state']['level']} "
              f"低激活={r['ba_state']['low_activation']}")
        print(f"    理由: {r['reason']}")
        print(f"    策略: {r['hint']['strategy']}")
