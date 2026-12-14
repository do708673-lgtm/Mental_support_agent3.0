# -*- coding: utf-8 -*-
"""
阶段4 · 统一 Agent：端到端对话编排循环

把前三个阶段的零件接成一个可持续运行的系统：
  阶段2: crisis_engine（危机三通道） + ba_metrics（量化骨架） + router（三级路由）
  阶段3: l2_extract（语义抽取） + l3_belief（信念更新） + pipeline（话术）
  阶段4: memory（跨会话记忆） + 本文件的编排循环

一次 handle() 的完整流程：
  用户输入
    → 追加当日日志（可选，来自 EMA）
    → 危机判定（三通道）        [阶段2]
    → BA 状态计算               [阶段2]
    → 三级路由（危机>BA>CBT）   [阶段2]
    → L2→L3→话术                [阶段3]
    → 持久化记忆                [阶段4]
    → 输出

硬约束（贯穿全程）：
  1. 危机 > BA > CBT，路由优先级不可被模型覆盖
  2. forbidden 字符串统一（阶段2中文全称 ↔ 阶段3映射表 key）
  3. 核心信念永远 hypothesis；危机路径不做认知概念化
  4. suds 永不代打
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2_DIR = os.path.join(HERE, "..", "phase2")
PHASE3_DIR = os.path.join(HERE, "..", "phase3")
sys.path.insert(0, PHASE2_DIR)
sys.path.insert(0, PHASE3_DIR)

from crisis_engine import assess_crisis  # noqa: E402
from ba_metrics import daily_series, compute_ba_state  # noqa: E402
from router import decide_route, ROUTE_HINTS  # noqa: E402
from ema_log import EMALog, log_from_dict  # noqa: E402
from pipeline import Pipeline  # noqa: E402
import contract  # noqa: E402
from memory import save_state, load_state  # noqa: E402


# 阶段2 forbidden（中文全称）→ 阶段3 _check_forbidden 映射表的 key。
# 两段代码由不同阶段独立编写，字符串不完全一致；统一在此处对齐，
# 不改任何一方的核心逻辑。
FORBIDDEN_ALIGN = {
    "讨论'为什么'": "分析核心信念",   # BA 路径禁讨论原因，用"分析核心信念"触发禁语检查
    "讨论“为什么”": "分析核心信念",
    "讨论为什么": "分析核心信念",
}


def align_forbidden(forbidden_list):
    """把阶段2的 forbidden 项映射为阶段3可识别的 key。"""
    return [FORBIDDEN_ALIGN.get(x, x) for x in forbidden_list]


class Agent:
    """
    统一对话入口。

    用法:
        agent = Agent(state_path="data/agent_state.json")
        result = agent.handle("U001", "今天有点难受", context="日常")
        # result 含 route / crisis / ba / l2 / l3 / response
    """

    def __init__(self, state_path=None):
        self.state_path = state_path
        self.pipeline = Pipeline()          # 内含阶段1模型 + BeliefUpdater + 话术层
        self.belief = self.pipeline.belief  # 记忆模块操作的就是这同一个实例
        self.logs = {}                      # user_id -> [EMALog]

        if state_path and os.path.exists(state_path):
            self._load()

    # ------------------------------ 记忆
    def _load(self):
        from memory import load_state as _ls
        self.belief = _ls(self.state_path)
        # pipeline 持有旧 BeliefUpdater 引用，必须替换为恢复后的实例
        self.pipeline.belief = self.belief
        payload = self._load_logs_payload()
        if payload:
            self.logs = {uid: [log_from_dict(d) for d in items]
                         for uid, items in payload.items()}

    def _logs_path(self):
        return self.state_path + ".logs.json" if self.state_path else None

    def _load_logs_payload(self):
        import json
        p = self._logs_path()
        if p and os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return None

    def save(self):
        """持久化信念状态 + 日志序列。"""
        if not self.state_path:
            return False
        save_state(self.belief, self.state_path)
        import json
        payload = {uid: [log.to_dict() for log in items]
                   for uid, items in self.logs.items()}
        with open(self._logs_path(), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        return True

    # ------------------------------ 日志
    def add_log(self, user_id, log):
        """追加一条 EMA 日志（dict 或 EMALog）。"""
        if isinstance(log, dict):
            log = log_from_dict(log)
        self.logs.setdefault(user_id, []).append(log)
        return len(self.logs[user_id])

    # ------------------------------ 主循环
    def handle(self, user_id, text, context="日常", log=None, auto_save=True):
        """
        处理一轮用户输入，返回完整决策与回应。

        参数:
            user_id: 用户标识（信念与日志按用户隔离）
            text: 当前话语
            context: 情境标识（中间信念跨情境计数用）
            log: 可选的当日 EMA 日志（dict 或 EMALog）
            auto_save: 每轮自动持久化
        """
        if log is not None:
            self.add_log(user_id, log)

        logs = self.logs.get(user_id, [])
        series = daily_series(logs)

        # 阶段2：危机判定（三通道，独立于模型）
        crisis = assess_crisis(text, series)
        # 阶段2：BA 状态
        ba_state = compute_ba_state(logs) if logs else {"error": "no_logs"}
        # 阶段2：三级路由（危机 > BA > CBT 硬编码）
        decision = decide_route(logs, text, crisis_state=crisis, ba_state=ba_state)

        route = decision["route"]
        hint = dict(decision["hint"])
        hint["_route"] = route
        hint["forbidden"] = align_forbidden(hint["forbidden"])

        # 阶段3：L2 → L3 → 话术（消费阶段2状态，不重复计算）
        result = self.pipeline.run(
            user_id, text, context, router_hint=hint,
            ba_state=ba_state, crisis_state=crisis,
        )

        # 强制对齐：阶段3 可能因 crisis_state=red/orange 自行升级为 CRISIS，
        # 以阶段2 的 router 决策为最终准绳（安全契约唯一来源）。
        if route == "CRISIS" and result["route"] != "CRISIS":
            result["route"] = "CRISIS"
            result["response"]["forbidden"] = contract.FORBIDDEN_BY_ROUTE["CRISIS"]

        if auto_save:
            self.save()

        return {
            "user_id": user_id,
            "text": text,
            "context": context,
            "route": result["route"],
            "reason": decision["reason"],
            "priority": decision["priority"],
            "crisis": crisis,
            "ba": ba_state,
            "decision": decision,
            "l2": result["l2"],
            "l3": result["l3"],
            "response": result["response"],
            "suds_self_report": result["suds_self_report"],
        }


if __name__ == "__main__":
    import tempfile
    print("[统一 Agent] 单轮冒烟测试")
    with tempfile.TemporaryDirectory() as d:
        a = Agent(state_path=os.path.join(d, "state.json"))
        r = a.handle("U-SMOKE", "开会发言卡壳了，他们肯定都觉得我特别蠢。", "会议发言")
        print("  路由:", r["route"], "| 理由:", r["reason"])
        print("  危机:", r["crisis"]["level"], "| 话术:", r["response"]["text"][:50])
        print("  禁语检查:", r["response"]["checked_clean"])
        print("  记忆已保存:", os.path.exists(a.state_path))
