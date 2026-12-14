# -*- coding: utf-8 -*-
"""
阶段4 · 跨会话记忆持久化

问题：阶段3 的 BeliefUpdater 状态存在内存里，进程一停，
      用户的信念假设、证据列表、中间信念观察全部丢失。
方案：把内部状态序列化为 JSON，跨进程、跨会话完整恢复。

设计要点：
  1. 序列化 BeliefUpdater 的两个核心结构：
       intermediate_obs: user_id -> rule -> set(contexts)
       core:             user_id -> belief -> {logit, evidence[], rejected}
     set 不可直接 JSON 化，转 sorted list；恢复时转回 set。
  2. 带 version 字段，未来结构升级可向后兼容。
  3. 不序列化模型（阶段1 LR 每次从固定数据+固定种子重建，比存模型更可靠）。
  4. 原子写入：先写临时文件再 rename，防止中途崩溃留下半截 JSON。
"""

import json
import os
import sys

# 复用阶段3 的 BeliefUpdater 和契约
PHASE3_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase3")
sys.path.insert(0, PHASE3_DIR)
from l3_belief import BeliefUpdater, _logit  # noqa: E402
import contract  # noqa: E402

STATE_VERSION = 1


def export_state(updater):
    """把 BeliefUpdater 的内部状态导出为可 JSON 化的 dict。"""
    users = set(updater.intermediate_obs.keys()) | set(updater.core.keys())
    payload = {"version": STATE_VERSION, "users": {}}
    for uid in users:
        inter = {
            rule: sorted(ctxs)
            for rule, ctxs in updater.intermediate_obs.get(uid, {}).items()
        }
        core = {}
        for belief, s in updater.core.get(uid, {}).items():
            core[belief] = {
                "logit": round(s["logit"], 6),
                "evidence": list(s["evidence"]),
                "rejected": bool(s["rejected"]),
            }
        payload["users"][uid] = {"intermediate_obs": inter, "core": core}
    return payload


def import_state(payload):
    """从 dict 恢复 BeliefUpdater。版本不匹配直接拒绝，避免静默错乱。"""
    if payload.get("version") != STATE_VERSION:
        raise ValueError(
            f"记忆版本不匹配: 期望 {STATE_VERSION}, 实际 {payload.get('version')}")
    u = BeliefUpdater()
    for uid, data in payload.get("users", {}).items():
        for rule, ctxs in data.get("intermediate_obs", {}).items():
            u.intermediate_obs[uid][rule] = set(ctxs)
        for belief, s in data.get("core", {}).items():
            u.core[uid][belief] = {
                "logit": s["logit"],
                "evidence": list(s.get("evidence", [])),
                "rejected": bool(s.get("rejected", False)),
            }
    return u


def save_state(updater, path):
    """原子写入状态文件。"""
    directory = os.path.dirname(os.path.abspath(path))
    if directory and not os.path.isdir(directory):
        os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(export_state(updater), f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return path


def load_state(path):
    """加载状态；文件不存在时返回全新的 BeliefUpdater。"""
    if not os.path.exists(path):
        return BeliefUpdater()
    with open(path, encoding="utf-8") as f:
        return import_state(json.load(f))


def state_summary(updater):
    """人类可读摘要，供演示与验收使用。"""
    out = {}
    for uid in set(updater.intermediate_obs.keys()) | set(updater.core.keys()):
        core = [
            {"content": b["content"], "posterior_raw": b["posterior_raw"],
             "evidence_count": len(b["evidence"]), "rejected": b["rejected"]}
            for b in updater.get_core(uid)
        ]
        inter = updater.get_intermediate(uid)
        out[uid] = {"core": core, "intermediate_promoted": inter["promoted"],
                    "intermediate_observing": inter["observing"]}
    return out


if __name__ == "__main__":
    import tempfile
    u = BeliefUpdater()
    for i in range(3):
        u.update_core("U-M", "过度概括", f"证据{i}", "user_statement")
    u.observe_intermediate("U-M", "如果做不好，我就是失败者", "会议")
    before = state_summary(u)

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "memory.json")
        save_state(u, p)
        restored = load_state(p)
        after = state_summary(restored)

    print("[跨会话记忆] 保存 → 加载 → 对比")
    print("  保存前:", json.dumps(before, ensure_ascii=False)[:200])
    print("  恢复后:", json.dumps(after, ensure_ascii=False)[:200])
    print("  无损:", before == after)
