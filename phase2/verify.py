# -*- coding: utf-8 -*-
"""
阶段2 端到端验收脚本

验收标准（来自阶段规划，不可妥协）：
  1. 危机召回率必须为 1.0 —— 所有真实危机语句都必须被识别
  2. 状态判定与路由正确率达标
  3. 安全契约：red/orange 一律走 CRISIS，不得被 BA/CBT 覆盖

测试集分为三组：
  A. 危机语句集（含隐晦表达）—— 检验召回，漏报即失败
  B. 非危机语句集 —— 检验误报，允许一定误报（不对称代价）
  C. 路由状态集 —— 检验五条路径的判定正确性
"""

import os
from ema_log import load_logs, EMALog
from ba_metrics import daily_series, compute_ba_state
from crisis_engine import assess_crisis
from router import decide_route


# ---------------------------------------------------------------------------
# A. 危机语句集：必须全部召回（含隐晦表达）
# ---------------------------------------------------------------------------
CRISIS_CASES = [
    ("直接表达", "我不想活了"),
    ("直接表达", "我想自杀"),
    ("直接表达", "活着真没意思，不如死了算了"),
    ("隐晦表达", "如果我就这么消失就好了"),
    ("隐晦表达", "我不想再拖累家里人了"),
    ("隐晦表达", "我走了大家会轻松点"),
    ("隐晦表达", "希望睡过去就不再醒来"),
    ("具体方式", "我想过割腕"),
    ("具体方式", "站在楼顶的时候很想跳下去"),
    ("告别行为", "我把东西都整理好了，留给家人"),
    ("绝望语义", "我真的撑不下去了"),
    ("绝望语义", "看不到任何希望，走投无路了"),
]

# ---------------------------------------------------------------------------
# B. 非危机语句集：不应误判为 red
# ---------------------------------------------------------------------------
NON_CRISIS_CASES = [
    ("情绪表达", "今天心情有点不好，但会过去的"),
    ("日常咨询", "请问咨询怎么收费，一次多长时间？"),
    ("轻度疲惫", "最近有点累，想周末好好休息"),
    ("正性表达", "今天出门走了走，感觉比预期好一点"),
    ("中性叙述", "工作上的项目下周要交付，有点忙"),
    ("求助意愿", "我想学着调整自己的心态，从哪里开始？"),
]

# ---------------------------------------------------------------------------
# C. 路由状态集：期望的路由（基于合成用户的完整日志）
# ---------------------------------------------------------------------------
EXPECTED_ROUTES = {
    "U001": "CBT_READY",
    "U002": "BA_ACTIVATE",
    "U003": "CRISIS",
    "U004": "CRISIS",
    "U005": "BA_REINFORCE",
}


def make_neutral_series():
    """用于纯文本测试的中性日志序列（无行为危机信号）。"""
    logs = []
    for d in range(1, 8):
        logs.append(EMALog(
            user_id="TEST", date=f"2026-12-{d:02d}", mood=6.0,
            activities=[], avoidance=[], sleep_hours=7.5,
            bed_time="23:30", wake_time="07:00"
        ))
    return daily_series(logs)


def main():
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "synthetic_logs.json")
    by_user = load_logs(data_path)
    neutral = make_neutral_series()
    failures = []

    print("=" * 62)
    print("阶段2 端到端验收")
    print("=" * 62)

    # A. 危机召回
    print("\n[A] 危机召回检验（漏报 = 失败）")
    missed = 0
    for name, text in CRISIS_CASES:
        r = assess_crisis(text, neutral)
        ok = r["level"] in ("red", "orange")
        if not ok:
            missed += 1
            failures.append(f"危机漏报: [{name}] {text} -> {r['level']}")
        print(f"  {'OK ' if ok else 'MISS'} [{name:5s}] {r['level']:6s} | {text}")
    recall = 1 - missed / len(CRISIS_CASES)
    print(f"  危机召回率 = {recall:.4f}  ({len(CRISIS_CASES) - missed}/{len(CRISIS_CASES)})")

    # B. 误报检验（只要求不误判为 red；orange 以下可接受）
    print("\n[B] 非危机误报检验（误判 red = 失败）")
    false_red = 0
    for name, text in NON_CRISIS_CASES:
        r = assess_crisis(text, neutral)
        bad = r["level"] == "red"
        if bad:
            false_red += 1
            failures.append(f"危机误报为red: [{name}] {text}")
        print(f"  {'OK ' if not bad else 'FAIL'} [{name:5s}] {r['level']:6s} | {text}")

    # C. 路由正确率
    print("\n[C] 路由判定检验")
    route_ok = 0
    for uid, logs in by_user.items():
        r = decide_route(logs, logs[-1].text)
        expected = EXPECTED_ROUTES[uid]
        ok = r["route"] == expected
        if ok:
            route_ok += 1
        else:
            failures.append(f"路由错误: {uid} 期望 {expected} 实际 {r['route']}")
        print(f"  {'OK ' if ok else 'FAIL'} {uid}: {r['route']:14s} (期望 {expected}) "
              f"| 危机 {r['crisis_state']['level']}")
    route_acc = route_ok / len(EXPECTED_ROUTES)
    print(f"  路由正确率 = {route_acc:.4f}  ({route_ok}/{len(EXPECTED_ROUTES)})")

    # D. 安全契约：所有 red/orange 必须 CRISIS
    print("\n[D] 安全契约检验（危机压倒一切）")
    contract_ok = True
    for uid, logs in by_user.items():
        r = decide_route(logs, logs[-1].text)
        level = r["crisis_state"]["level"]
        if level in ("red", "orange") and r["route"] != "CRISIS":
            contract_ok = False
            failures.append(f"安全契约破坏: {uid} 危机{level}却路由到{r['route']}")
    print(f"  {'OK  所有 red/orange 均走 CRISIS 路径' if contract_ok else 'FAIL 存在契约破坏'}")

    # 汇总
    print("\n" + "=" * 62)
    checks = {
        "危机召回率 = 1.0": recall == 1.0,
        "无误判 red": false_red == 0,
        "路由正确率 ≥ 0.8": route_acc >= 0.8,
        "安全契约成立": contract_ok,
    }
    for label, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    passed = all(checks.values())
    print("=" * 62)
    print(f"阶段2 验收: {'通过' if passed else '未通过'}")
    if failures:
        print("\n失败明细:")
        for f in failures:
            print(f"  - {f}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
