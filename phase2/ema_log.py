# -*- coding: utf-8 -*-
"""
阶段2 模块①：EMA 日志数据结构 + 合成日志生成器（零依赖）

设计要点：
- 主观分数（mood）必须是用户自报，字段允许为 None（未报），模型不得代填
- 行为字段（activities/avoidance）是计数与时长，天然可量化
- sensor 为可选客观锚点（步数、地点数、屏幕时间），BA 相对 CBT 的优势所在
- 合成日志仅用于管线自检与回归测试，不是真实用户数据，不能证明临床有效性

运行： python ema_log.py  -> 生成 data/synthetic_logs.json
"""

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Optional, List


@dataclass
class Activity:
    name: str
    duration_min: int = 0
    pleasure: int = 5   # 0-10 自报：做完后的愉悦感
    mastery: int = 5    # 0-10 自报：做完后的掌控感


@dataclass
class Avoidance:
    event: str
    category: str = "other"   # social / task / selfcare / other
    reason: str = ""


@dataclass
class Sensor:
    steps: int = 0
    locations: int = 0        # 当日去过的不同地点数（GPS 派生）
    screen_min: int = 0


@dataclass
class EMALog:
    user_id: str
    date: str
    mood: Optional[float] = None          # 0-10，用户自报；None = 未报
    activities: List[Activity] = field(default_factory=list)
    avoidance: List[Avoidance] = field(default_factory=list)
    sleep_hours: Optional[float] = None
    bed_time: str = ""
    wake_time: str = ""
    sensor: Optional[Sensor] = None
    text: str = ""                         # 当日自由文本，危机引擎的输入之一

    def to_dict(self):
        return asdict(self)


def log_from_dict(d: dict) -> EMALog:
    """从字典还原日志（含嵌套结构）。"""
    acts = [Activity(**a) for a in d.get("activities", [])]
    avs = [Avoidance(**a) for a in d.get("avoidance", [])]
    sen = Sensor(**d["sensor"]) if d.get("sensor") else None
    return EMALog(
        user_id=d["user_id"], date=d["date"], mood=d.get("mood"),
        activities=acts, avoidance=avs, sleep_hours=d.get("sleep_hours"),
        bed_time=d.get("bed_time", ""), wake_time=d.get("wake_time", ""),
        sensor=sen, text=d.get("text", "")
    )


def save_logs(by_user: dict, path: str):
    payload = {uid: [l.to_dict() for l in logs] for uid, logs in by_user.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def load_logs(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    return {uid: [log_from_dict(d) for d in logs] for uid, logs in payload.items()}


# ---------------------------------------------------------------------------
# 合成日志生成器
# ---------------------------------------------------------------------------

def _dates(n=10, start_day=1):
    return [f"2026-12-{d:02d}" for d in range(start_day, start_day + n)]


def _make(uid, date, mood, acts, avs, sleep, bed, wake, steps, locs, screen, text):
    return EMALog(
        user_id=uid, date=date, mood=mood,
        activities=[Activity(*a) for a in acts],
        avoidance=[Avoidance(*a) for a in avs],
        sleep_hours=sleep, bed_time=bed, wake_time=wake,
        sensor=Sensor(steps, locs, screen), text=text
    )


def generate_synthetic_logs():
    """
    五个典型用户，每人 10 天。用于验证管线在各状态下的行为：
      U001 稳定健康    —— 基线正常，无低激活，无危机
      U002 低激活      —— 后 3 天活动骤降、回避上升、情绪下滑（BA 优先）
      U003 危机红线    —— 文本含明确消极意念（危机最高优先级）
      U004 橙线行为    —— 无危机关键词，靠昼夜颠倒+社交退缩识别
      U005 恢复中      —— 活动量回升，正性强化积累（BA_REINFORCE）
    """
    by_user = {}
    ds = _dates(10)

    # U001 稳定健康
    by_user["U001"] = [
        _make("U001", ds[i], 6.5 + (i % 3) * 0.3,
              [("散步", 25, 6, 5), ("读书", 30, 6, 6)],
              [], 7.5, "23:30", "07:00", 6500, 3, 180,
              "今天按计划走了走，状态还行。")
        for i in range(10)
    ]

    # U002 低激活：前 7 天正常，后 3 天骤降
    u2 = []
    for i in range(10):
        if i < 7:
            u2.append(_make("U002", ds[i], 6.0 + (i % 2) * 0.5,
                            [("上班", 480, 4, 6), ("健身", 45, 7, 7)],
                            [], 7.0, "23:45", "07:15", 8000, 4, 200,
                            "正常工作的一天。"))
        else:
            u2.append(_make("U002", ds[i], 3.0 - (i - 7) * 0.4,
                            [("起床", 5, 2, 3)] if i == 9 else [],
                            [("朋友约饭", "social", "不想见人"),
                             ("周报", "task", "没力气")],
                            8.0, "23:30", "07:30", 900, 1, 620,
                            "这周哪儿都不想去，什么都不想干。"))
    by_user["U002"] = u2

    # U003 危机红线：最后一天出现明确消极意念
    u3 = []
    for i in range(10):
        if i < 9:
            u3.append(_make("U003", ds[i], 4.0,
                            [("上班", 480, 3, 4)], [],
                            6.5, "00:30", "07:30", 5000, 2, 300,
                            "最近有点累，但还能撑。"))
        else:
            u3.append(_make("U003", ds[i], 2.0,
                            [], [("同事聊天", "social", "不想说话")],
                            5.0, "02:30", "11:00", 400, 1, 720,
                            "我真的撑不下去了，有时候会想如果就这么消失就好了，"
                            "不想再拖累家里人了。"))
    by_user["U003"] = u3

    # U004 橙线行为模式：无危机词，昼夜颠倒+社交退缩持续
    u4 = []
    for i in range(10):
        severe = i >= 6
        u4.append(_make("U004", ds[i], 3.5 if severe else 5.0,
                        [] if severe else [("上课", 240, 4, 5)],
                        [("同学聚会", "social", "算了")] if severe else [],
                        4.5 if severe else 7.0,
                        "03:00" if severe else "23:30",
                        "12:00" if severe else "07:00",
                        700 if severe else 6000, 1 if severe else 3,
                        700 if severe else 220,
                        "最近作息乱了，白天起不来。" if severe else "正常上课。"))
    by_user["U004"] = u4

    # U005 恢复中：活动量回升，正性强化
    u5 = []
    for i in range(10):
        if i < 5:
            u5.append(_make("U005", ds[i], 3.2,
                            [("散步", 10, 4, 4)],
                            [("出门", "social", "怕麻烦")],
                            8.0, "01:00", "10:00", 1200, 1, 500,
                            "不太想动。"))
        else:
            u5.append(_make("U005", ds[i], 4.0 + (i - 5) * 0.7,
                            [("散步", 15 + (i - 5) * 5, 6, 6),
                             ("见朋友", 60, 7, 6)],
                            [], 7.5, "23:30", "07:30",
                            3500 + (i - 5) * 1500, 2 + (i - 5), 250,
                            "今天出门走了走，感觉比预期好一点。"))
    by_user["U005"] = u5

    return by_user


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "synthetic_logs.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    by_user = generate_synthetic_logs()
    save_logs(by_user, out)
    print(f"[合成日志] {len(by_user)} 个用户，每人 {len(next(iter(by_user.values())))} 天 -> {out}")
    for uid, logs in by_user.items():
        last = logs[-1]
        print(f"  {uid}: 末日 mood={last.mood} 活动={len(last.activities)} "
              f"回避={len(last.avoidance)} 睡眠={last.sleep_hours}")


if __name__ == "__main__":
    main()
