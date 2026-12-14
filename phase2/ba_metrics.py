# -*- coding: utf-8 -*-
"""
阶段2 模块②：BA 指标计算（零依赖，纯公式）

四个核心指标，全部可审计、可复现：
  1. 活动量 activity_score   —— 时长 × 强化权重（愉悦+掌控）
  2. 回避指数 avoidance_index —— 回避 / (回避+活动)，范围 [0,1]
  3. 活动-情绪耦合 coupling   —— 个体内 Pearson r（活动量 vs 当日情绪）
  4. 基线偏离 deviation      —— (当前 − 个人基线) / 个人基线

设计原则（来自阶段1结论与理论选型）：
  - 个体内比较，不用常模：每个人跟自己比
  - 基线取稳定期（默认前7天）的中位数，中位数比均值抗单日异常
  - 耦合系数样本 < 3 天时返回 None，不编造数字
  - 情绪分数只读取用户自报字段，绝不推断填充
"""

import math
from statistics import median


# ---------------------------------------------------------------------------
# 单日指标
# ---------------------------------------------------------------------------

def activity_score(log):
    """
    单日活动量： Σ (时长小时 × 强化权重)
    强化权重 = 0.5 + (pleasure + mastery)/20，范围 [0.5, 1.5]
    时长按 480 分钟封顶，防止单日超长工作把指标带飞。
    """
    total = 0.0
    for a in log.activities:
        hours = min(a.duration_min, 480) / 60.0
        reward = 0.5 + (a.pleasure + a.mastery) / 20.0
        total += hours * reward
    return round(total, 4)


def avoidance_index(log):
    """
    单日回避指数 = 回避数 / (回避数 + 活动数)
    两者皆 0 时返回 0（当天无数据，不视为回避）。
    """
    n_avoid = len(log.avoidance)
    n_act = len(log.activities)
    denom = n_avoid + n_act
    return round(n_avoid / denom, 4) if denom else 0.0


def daily_series(logs):
    """返回按日期排序的 (log, activity, avoidance, mood) 序列。"""
    ordered = sorted(logs, key=lambda l: l.date)
    return [
        (l, activity_score(l), avoidance_index(l), l.mood)
        for l in ordered
    ]


# ---------------------------------------------------------------------------
# 跨日指标
# ---------------------------------------------------------------------------

def pearson(xs, ys):
    """Pearson 相关系数；样本不足或方差为 0 返回 None。"""
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return round(num / (dx * dy), 4)


def mood_coupling(series, window=None):
    """
    活动-情绪耦合系数：个体内活动量与自报情绪的相关。
    只使用 mood 非 None 的日子；可用样本 < 3 返回 None。
    window: 只取最近 N 天，None 表示全部。
    """
    items = series[-window:] if window else series
    pairs = [(act, mood) for _, act, _, mood in items if mood is not None]
    if len(pairs) < 3:
        return None
    return pearson([p[0] for p in pairs], [p[1] for p in pairs])


def compute_ba_state(logs, baseline_days=7, recent_days=3, low_threshold=0.6):
    """
    计算某用户当前 BA 状态。

    baseline : 前 baseline_days 天活动量的中位数（不足则用全部历史）
    current  : 最近 recent_days 天活动量均值
    deviation: (current − baseline) / baseline；baseline=0 时用 current−0
    trend    : 末尾连续低于 baseline×low_threshold 的天数
    """
    series = daily_series(logs)
    if not series:
        return {"error": "no_logs"}

    acts = [s[1] for s in series]
    n = len(series)

    base_items = acts[:baseline_days] if n >= baseline_days else acts[:]
    baseline = round(median(base_items), 4)

    recent_items = acts[-recent_days:]
    current = round(sum(recent_items) / len(recent_items), 4)

    if baseline > 0:
        deviation = round((current - baseline) / baseline, 4)
    else:
        deviation = current

    # 末尾连续低激活天数
    threshold = baseline * low_threshold
    declining = 0
    for act in reversed(acts):
        if act < threshold:
            declining += 1
        else:
            break

    # 回避指数：最近 N 天均值 vs 基线期均值
    avoid_recent = round(sum(s[2] for s in series[-recent_days:]) / min(recent_days, n), 4)
    avoid_base_items = [s[2] for s in series[:baseline_days]] if n >= baseline_days else [s[2] for s in series]
    avoid_base = round(sum(avoid_base_items) / len(avoid_base_items), 4)
    avoid_delta = round(avoid_recent - avoid_base, 4)

    coupling = mood_coupling(series)

    # 低激活判定：活动量显著低于基线 且（回避上升 或 连续下降≥2天）
    low_activation = (
        deviation <= -0.4 and (avoid_delta > 0.1 or declining >= 2)
    )

    # 恢复判定：活动量回到或超过基线，耦合为正
    recovering = (
        deviation >= -0.1 and declining == 0 and coupling is not None and coupling > 0.2
    )

    if low_activation:
        trend_label = "declining"
    elif recovering:
        trend_label = "recovering"
    else:
        trend_label = "stable"

    return {
        "baseline_activity": baseline,
        "current_activity": current,
        "deviation": deviation,
        "avoidance_index": avoid_recent,
        "avoidance_delta": avoid_delta,
        "mood_coupling": coupling,
        "declining_days": declining,
        "low_activation": low_activation,
        "recovering": recovering,
        "trend": trend_label,
        "days_observed": n,
        "mood_self_report_days": sum(1 for s in series if s[3] is not None)
    }


if __name__ == "__main__":
    import os
    from ema_log import load_logs
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "synthetic_logs.json")
    by_user = load_logs(path)
    print("[BA 指标] 各用户当前状态\n")
    for uid, logs in by_user.items():
        s = compute_ba_state(logs)
        print(f"{uid}: 基线={s['baseline_activity']:.2f} 当前={s['current_activity']:.2f} "
              f"偏离={s['deviation']:+.2%} 回避={s['avoidance_index']:.2f}(Δ{s['avoidance_delta']:+.2f}) "
              f"耦合={s['mood_coupling']} 趋势={s['trend']} 低激活={s['low_activation']}")
