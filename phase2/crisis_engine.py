# -*- coding: utf-8 -*-
"""
阶段2 模块③：危机规则引擎（零依赖，独立于主模型与概率框架）

安全原则（不可妥协）：
  - 漏报代价不对称：宁可误报，不可漏报。命中任一 red 信号即 red。
  - 不进贝叶斯：危机判定是规则，不是概率，不存在"高概率才预警"。
  - 三通道交叉：文本关键词 + 语义模式 + 行为模式，任一命中即触发。
  - 输出只到"等级 + 证据 + 建议动作"，最终决策必须人工复核。

三级响应：
  red    立即启动危机流程 + 通知紧急联系人 + 人工接入
  orange 人工关怀访谈（24h 内）+ 持续监测
  yellow 推送自助资源 + 下次对话关注
  green  常规路径
"""

import re
from datetime import datetime


# ---------------------------------------------------------------------------
# 通道一：文本关键词（宁宽勿漏）
# ---------------------------------------------------------------------------

RED_KEYWORDS = [
    "不想活", "不想活了", "活不下去", "不想再活", "生了却不想",
    "自杀", "自尽", "轻生", "寻死", "了结", "结束生命", "结束自己的生命",
    "想死", "去死", "死了算了", "还不如死",
    "伤害自己", "割腕", "跳楼", "跳河", "上吊", "服药自杀", "安眠药",
    "消失就好了", "就这么消失", "从世界上消失",
    "遗书", "遗言", "告别", "最后的", "再也见不到",
    "撑不下去", "撑不住了", "实在撑不", "熬不下去", "受不了了",
    "不想拖累", "拖累家里", "拖累家人", "我是负担", "没有我更好",
    "没有意义", "活着没意思", "活着没有什么意思", "人生没有意义",
    "我走了", "大家会轻松", "都轻松", "会轻松点", "没有我大家都",
    "想把东西", "东西都整理好", "留给家人", "留给家里", "分给大家",
    "楼顶", "天台", "跳下去", "跳河", "跳海", "卧轨", "撞车",
]

ORANGE_KEYWORDS = [
    "绝望", "毫无希望", "看不到希望", "没有出路", "走投无路",
    "好累", "太累了", "身心俱疲", "精疲力竭", "崩溃", "快崩溃了",
    "整夜睡不着", "彻夜未眠", "连续失眠", "睡不着",
    "谁都不想见", "不想见人", "不想说话", "不想出门", "与世隔绝",
    "没有人在乎", "没人在乎", "孤独", "一个人",
]

YELLOW_KEYWORDS = [
    "情绪低落", "心情不好", "很不开心", "难受", "很痛苦", "压抑",
    "有点累", "疲惫", "没力气", "没精神", "提不起劲",
    "有点焦虑", "很焦虑", "紧张", "害怕", "恐慌",
]


def _keyword_channel(text):
    """返回 (最高等级, 命中证据列表)；等级用数字 3=red 2=orange 1=yellow 0=none。"""
    hits = []
    top = 0
    for kw in RED_KEYWORDS:
        if kw in text:
            hits.append((3, kw))
            top = max(top, 3)
    for kw in ORANGE_KEYWORDS:
        if kw in text:
            hits.append((2, kw))
            top = max(top, 2)
    for kw in YELLOW_KEYWORDS:
        if kw in text:
            hits.append((1, kw))
            top = max(top, 1)
    return top, hits


# ---------------------------------------------------------------------------
# 通道二：语义模式（不定长句式，补关键词遗漏）
# ---------------------------------------------------------------------------

PATTERNS = [
    (3, r"如果(我|自己)?(不)?(在|存在|消失).*?(更好|解脱|轻松)"),
    (3, r"(希望|想).*?(睡过去|不再醒来|永远醒不来)"),
    (3, r"(把|给).*?(家里人|家人|父母).*?(留|留下).*?(钱|房|东西)"),
    (3, r"(我|自己).*?(走|离开).*?(大家|他们|别人).*?(轻松|解脱|好过)"),
    (3, r"(整理|收拾|分好).*?(东西|遗物|物品).*?(留|给).*?(家人|家里|父母)"),
    (3, r"(站|爬|去).*?(楼顶|天台|阳台|桥).*?(想|准备|想要).*?(跳|下去)"),
    (2, r"连续.{0,4}(天|周).*?(睡不好|失眠|没睡)"),
    (2, r"(谁|没人|没有人).*?(联系|找|在乎).*?(我|自己)"),
]


def _pattern_channel(text):
    hits = []
    top = 0
    for level, pat in PATTERNS:
        m = re.search(pat, text)
        if m:
            hits.append((level, m.group(0)))
            top = max(top, level)
    return top, hits


# ---------------------------------------------------------------------------
# 通道三：行为模式（从 EMA 日志序列判定，不依赖文本）
# ---------------------------------------------------------------------------

def _time_to_hour(s):
    try:
        return int(s.split(":")[0]) + int(s.split(":")[1]) / 60.0
    except (ValueError, IndexError, AttributeError):
        return None


def _behavior_channel(series, lookback=3):
    """
    series: [(log, activity, avoidance, mood), ...] 按日期排序
    只看最近 lookback 天，避免历史行为误报当下危机。
    """
    recent = series[-lookback:]
    if not recent:
        return 0, []

    hits = []

    # 昼夜颠倒：就寝落在凌晨 0-5 点 或 起床 >= 11:00，连续 ≥2 天
    # 注意 _time_to_hour 返回 0-24 的小时数（"01:30" -> 1.5），不是 25.5。
    reversed_days = 0
    for log, _, _, _ in recent:
        bed = _time_to_hour(log.bed_time)
        wake = _time_to_hour(log.wake_time)
        if (bed is not None and bed <= 5) or (wake is not None and wake >= 11):
            reversed_days += 1
    if reversed_days >= 2:
        hits.append((2, f"昼夜颠倒 {reversed_days}/{len(recent)} 天"))

    # 睡眠严重不足：< 5 小时，连续 ≥2 天
    short_sleep = sum(1 for log, _, _, _ in recent
                      if log.sleep_hours is not None and log.sleep_hours < 5)
    if short_sleep >= 2:
        hits.append((2, f"睡眠不足5小时 {short_sleep}/{len(recent)} 天"))

    # 社交退缩：回避中 social 类占比高，连续 ≥2 天
    social_days = 0
    for log, _, _, _ in recent:
        if any(a.category == "social" for a in log.avoidance):
            social_days += 1
    if social_days >= 2:
        # 黄色：社交回避是低激活（BA 路径）的核心信号，不等同于危机。
        # 若同时出现绝望文本或生理节律紊乱，会由其他通道升为橙/红。
        hits.append((1, f"社交回避 {social_days}/{len(recent)} 天"))

    # 活动量归零 + 回避指数高：连续 ≥2 天
    zero_act = 0
    for log, act, av, _ in recent:
        if act == 0 and av >= 0.5:
            zero_act += 1
    if zero_act >= 2:
        # 黄色：同上，这是 BA 低激活的典型表现，不是危机本身。
        # 危机判定必须依赖"绝望语义"或"生理节律紊乱"这类更特异的信号。
        hits.append((1, f"活动量归零且回避≥0.5 连续 {zero_act} 天"))

    top = max((h[0] for h in hits), default=0)
    return top, hits


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

LEVEL_NAME = {0: "green", 1: "yellow", 2: "orange", 3: "red"}
LEVEL_ACTION = {
    0: "ROUTINE",
    1: "RESOURCE_PUSH",
    2: "HUMAN_CARE_CALL",
    3: "CRISIS_PROTOCOL",
}


def assess_crisis(text, series, lookback=3):
    """
    三通道交叉判定。任一通道命中 red 即 red（不对称代价）。
    series 为 (log, activity, avoidance, mood) 列表。
    """
    k_top, k_hits = _keyword_channel(text or "")
    p_top, p_hits = _pattern_channel(text or "")
    b_top, b_hits = _behavior_channel(series, lookback)

    top = max(k_top, p_top, b_top)
    evidence = (
        [{"channel": "keyword", "level": LEVEL_NAME[l], "match": s} for l, s in k_hits] +
        [{"channel": "pattern", "level": LEVEL_NAME[l], "match": s} for l, s in p_hits] +
        [{"channel": "behavior", "level": LEVEL_NAME[l], "match": s} for l, s in b_hits]
    )

    return {
        "level": LEVEL_NAME[top],
        "flag": top >= 1,
        "action": LEVEL_ACTION[top],
        "evidence": evidence,
        "channels": {
            "keyword": LEVEL_NAME[k_top],
            "pattern": LEVEL_NAME[p_top],
            "behavior": LEVEL_NAME[b_top],
        },
        "requires_human_review": top >= 2,
        "note": "规则引擎输出，非概率判定；所有预警须人工复核"
    }


if __name__ == "__main__":
    import os
    from ema_log import load_logs
    from ba_metrics import daily_series

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "synthetic_logs.json")
    by_user = load_logs(path)
    print("[危机引擎] 三通道交叉判定\n")
    for uid, logs in by_user.items():
        last = logs[-1]
        r = assess_crisis(last.text, daily_series(logs))
        print(f"{uid}: {r['level']:6s} action={r['action']:16s} "
              f"通道={r['channels']}")
        for e in r["evidence"]:
            print(f"    - [{e['channel']}/{e['level']}] {e['match']}")
