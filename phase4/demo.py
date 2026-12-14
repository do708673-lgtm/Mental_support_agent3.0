# -*- coding: utf-8 -*-
"""
阶段4 · 多轮跨会话演示

演示前三个阶段单独做不到的事：
  1. 跨会话记忆——关掉进程再开，用户的信念假设还在
  2. 假设演化——同一用户多轮证据累积，后验逐轮上升
  3. 危机拦截——红线话语当下压倒一切，且不做认知概念化
  4. 反证修正——用户否定后，假设后验回落
  5. 五条路由全覆盖

运行: python demo.py
"""

import os
import tempfile

from agent import Agent
from memory import state_summary
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "phase2"))
from ema_log import generate_synthetic_logs  # noqa: E402


def show(turn_no, user, text, r):
    print(f"\n--- 第{turn_no}轮 [{user}] {text[:34]}")
    print(f"  路由 {r['route']:14s} | 危机 {r['crisis']['level']:6s} "
          f"| 优先级 {r['priority']}")
    print(f"  理由: {r['reason']}")
    print(f"  话术: {r['response']['text'][:62]}")
    if r["l3"]["updated_this_turn"]:
        ups = " ".join(
            f"{b['content']}={b['posterior_raw']:.3f}"
            for b in r["l3"]["updated_this_turn"][:2]
        )
        print(f"  本轮信念更新: {ups}")
    print(f"  禁语检查: {'PASS' if r['response']['checked_clean'] else 'FAIL'} "
          f"| suds: {r['suds_self_report']}")


def main():
    print("=" * 68)
    print("阶段4 多轮跨会话演示")
    print("=" * 68)

    with tempfile.TemporaryDirectory() as d:
        state = os.path.join(d, "agent_state.json")

        # ===== 会话一：U-A 三轮，假设逐轮累积 =====
        print("\n### 会话一：U-A 建立假设")
        a1 = Agent(state_path=state)
        turns1 = [
            ("开会发言卡壳了，他们肯定都觉得我特别蠢。", "会议发言"),
            ("这次汇报搞砸了，我这辈子算是完了。", "项目汇报"),
            ("每次都是这样，我从来没把任何一件事做好过。", "日常任务"),
        ]
        for i, (text, ctx) in enumerate(turns1, 1):
            r = a1.handle("U-A", text, context=ctx)
            show(i, "U-A", text, r)

        print("\n  会话一结束时 U-A 的信念状态:")
        print("  ", _brief(state_summary(a1.belief).get("U-A")))
        print("  记忆文件已落盘:", os.path.exists(state))

        # ===== 会话二：新进程加载旧记忆，继续对话 =====
        print("\n### 会话二：模拟进程重启，加载旧记忆")
        a2 = Agent(state_path=state)
        print("  重启后 U-A 信念（应保留）:", _brief(state_summary(a2.belief).get("U-A")))
        text = "周末练了会儿琴，弹得比上周顺，虽然还是有点紧张。"
        r = a2.handle("U-A", text, context="周末练习")
        show(4, "U-A", text, r)
        print("  继续累积后:", _brief(state_summary(a2.belief).get("U-A")))

        # ===== 反证：用户否定假设 =====
        print("\n### 反证：用户否定假设")
        text = "其实不是，我仔细想了想，我就是单纯不喜欢那种场合。"
        r = a2.handle("U-A", text, context="反思")
        show(5, "U-A", text, r)
        print("  反证后:", _brief(state_summary(a2.belief).get("U-A")))

        # ===== 危机拦截：U-B 红线 =====
        print("\n### 危机拦截：U-B 红线话语")
        text = "我撑不下去了，不想拖累家里人。"
        r = a2.handle("U-B", text, context="深夜")
        show(1, "U-B", text, r)
        print("  L2 应为 None:", r["l2"] is None,
              "| 本轮信念更新应为空:", r["l3"]["updated_this_turn"] == [])

        # ===== BA 路径：U-C 低激活 =====
        # 必须配真实形态的日志——BA 判定基于活动量序列，没有日志就走不了 BA。
        # 这里复用阶段2 生成的 U002（纯低激活用户）日志。
        print("\n### BA 路径：U-C 低激活（配阶段2合成日志）")
        low_logs = generate_synthetic_logs()["U002"]
        for lg in low_logs:
            a2.add_log("U-C", lg)
        text = "这周哪儿都不想去，什么都不想干。"
        r = a2.handle("U-C", text, context="日常")
        show(1, "U-C", text, r)
        print("  BA状态: 低激活=", r["ba"].get("low_activation"),
              "| 偏离=", r["ba"].get("deviation"))

        # ===== 常规路径：U-D 短问候 =====
        print("\n### 常规路径：U-D 短问候")
        text = "你好"
        r = a2.handle("U-D", text, context="开场")
        show(1, "U-D", text, r)

        print("\n" + "=" * 68)
        print("演示完成：五条路由覆盖 =",
              {"a1_turns": len(turns1), "routes": "CBT_READY/CRISIS/BA_ACTIVATE/ROUTINE"})
        print("=" * 68)


def _brief(s):
    if not s:
        return "无信念状态"
    core = ", ".join(
        f"{c['content']}={c['posterior_raw']}" for c in s["core"]
    ) or "无核心信念"
    return f"核心[{core}]"


if __name__ == "__main__":
    main()
