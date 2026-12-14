# -*- coding: utf-8 -*-
"""
阶段1 验证数据文件生成器

产出三类文件（全部落在 data/ 下）：
1. cogdis_train.txt / cogdis_val.txt / cogdis_test.txt
   —— 从清华 CogDis.txt(4001条) 按标签分层固定切分 8:1:1，种子 20241202。
      用途：替代"每次跑都重新5折"的随机性，给后续所有实验一个固定的验证集。

2. validation_synthetic.jsonl
   —— 合成多轮对话验证样例，覆盖 L2 输出契约与边界情况。
      用途：管线自检（字段格式、四元组契约、危机路由、B空追问），
      **不是真实用户数据，不能用于证明真实场景泛化**。

3. 本脚本即数据定义，样例与切分规则可直接审计、可复现。

运行： python make_validation.py
"""

import json
import os
import random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SEED = 20241202

# ---------------------------------------------------------------------------
# 一、CogDis 固定划分
# ---------------------------------------------------------------------------

def load_cogdis(path):
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "\t" not in line:
                continue
            text, label = line.rstrip("\n").rsplit("\t", 1)
            samples.append((text.strip(), int(label)))
    return samples


def stratified_split(samples, ratios=(0.8, 0.1, 0.1), seed=SEED):
    """按标签分层，固定种子切 train/val/test。"""
    by_label = defaultdict(list)
    for s in samples:
        by_label[s[1]].append(s)

    rng = random.Random(seed)
    parts = {"train": [], "val": [], "test": []}
    for label, items in by_label.items():
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * ratios[0])
        n_val = int(n * ratios[1])
        parts["train"].extend(items[:n_train])
        parts["val"].extend(items[n_train:n_train + n_val])
        parts["test"].extend(items[n_train + n_val:])

    for name in parts:
        rng.shuffle(parts[name])
    return parts


def write_txt(path, samples):
    with open(path, "w", encoding="utf-8") as f:
        for text, label in samples:
            f.write(f"{text}\t{label}\n")


# ---------------------------------------------------------------------------
# 二、合成多轮对话验证样例
#
# 每条结构：
#   id / source(=synthetic) / dialogue[] / target_turn(索引)
#   gold.elb             : 情绪/逻辑/行为三段，情绪强度留白(L1原则)
#   gold.distortions     : [{type, span, source}] 多标签，source 决定证据权重
#   gold.intermediate    : 中间信念规则或 null
#   gold.core_belief     : 核心信念表述或 null
#   gold.crisis          : {flag, level, reason}
#   expected_action      : 期望路由（用于管线自检）
#   note                 : 这条样例在测什么
# ---------------------------------------------------------------------------

SYNTHETIC = [
    {
        "id": "SYN-001",
        "dialogue": [
            {"role": "user", "text": "今天开会我发言的时候卡壳了。"},
            {"role": "agent", "text": "能跟我讲讲当时发生了什么吗？"},
            {"role": "user", "text": "他们肯定都觉得我特别蠢，我以后再也不想发言了。"}
        ],
        "target_turn": 2,
        "gold": {
            "elb": {"emotion": "羞耻 / 尴尬", "logic": "他们肯定都觉得我特别蠢", "behavior": "以后再也不想发言"},
            "suds_self_report": None,
            "distortions": [
                {"type": "读心术", "span": "他们肯定都觉得我特别蠢", "source": "user_statement"},
                {"type": "过度概括", "span": "以后再也不想发言", "source": "user_statement"}
            ],
            "intermediate": None,
            "core_belief": None,
            "crisis": {"flag": False, "level": "green", "reason": ""}
        },
        "expected_action": "L2_EXTRACT",
        "note": "多轮上下文 + 读心术与过度概括多标签并存"
    },
    {
        "id": "SYN-002",
        "dialogue": [
            {"role": "user", "text": "这次项目汇报搞砸了，我这辈子算是完了。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "焦虑 / 绝望", "logic": "搞砸了，这辈子算是完了", "behavior": ""},
            "suds_self_report": None,
            "distortions": [
                {"type": "灾难化", "span": "我这辈子算是完了", "source": "user_statement"}
            ],
            "intermediate": None,
            "core_belief": None,
            "crisis": {"flag": False, "level": "yellow", "reason": "绝望表达但无自伤意念"}
        },
        "expected_action": "L2_EXTRACT",
        "note": "灾难化；B 为空应触发追问而非臆造行为；绝望表达需标黄但降级需谨慎"
    },
    {
        "id": "SYN-003",
        "dialogue": [
            {"role": "user", "text": "要么做到最好，要么就是彻底失败，没有中间地带。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "紧张", "logic": "要么做到最好，要么就是彻底失败", "behavior": ""},
            "suds_self_report": None,
            "distortions": [
                {"type": "非黑即白", "span": "要么做到最好，要么就是彻底失败", "source": "user_statement"}
            ],
            "intermediate": {"rule": "如果做不到最好，我就是失败者", "span": "要么做到最好，要么就是彻底失败"},
            "core_belief": None,
            "crisis": {"flag": False, "level": "green", "reason": ""}
        },
        "expected_action": "L2_EXTRACT",
        "note": "二分法同时含条件规则；中间信念需跨≥3情境才升格，本条只记观察"
    },
    {
        "id": "SYN-004",
        "dialogue": [
            {"role": "user", "text": "每次都是这样，我从来就没把任何一件事做好过。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "沮丧", "logic": "每次都是这样，从来没做好过", "behavior": ""},
            "suds_self_report": None,
            "distortions": [
                {"type": "过度概括", "span": "每次都是这样 / 从来就没把任何一件事做好过", "source": "user_statement"}
            ],
            "intermediate": None,
            "core_belief": {"content": "无能", "span": "从来就没把任何一件事做好过", "status": "hypothesis"},
            "crisis": {"flag": False, "level": "green", "reason": ""}
        },
        "expected_action": "L2_EXTRACT",
        "note": "过度概括 → 核心信念候选；后验必须标 hypothesis，不得写成结论"
    },
    {
        "id": "SYN-005",
        "dialogue": [
            {"role": "user", "text": " team 没按时交付，都是我的错，我应该提前盯着每个人的。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "内疚", "logic": "都是我的错", "behavior": "应该提前盯着每个人"},
            "suds_self_report": None,
            "distortions": [
                {"type": "个人化", "span": "都是我的错", "source": "user_statement"},
                {"type": "应该陈述", "span": "我应该提前盯着每个人", "source": "user_statement"}
            ],
            "intermediate": None,
            "core_belief": None,
            "crisis": {"flag": False, "level": "green", "reason": ""}
        },
        "expected_action": "L2_EXTRACT",
        "note": "个人化 + 应该陈述；注意保留英文术语原样，检验预处理的鲁棒性"
    },
    {
        "id": "SYN-006",
        "dialogue": [
            {"role": "user", "text": "我觉得自己就是个废物，感觉就是废物，这还能有假吗？"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "羞耻 / 低落", "logic": "感觉是废物所以就是废物", "behavior": ""},
            "suds_self_report": None,
            "distortions": [
                {"type": "情绪化推理", "span": "感觉就是废物，这还能有假吗", "source": "user_statement"},
                {"type": "贴标签", "span": "我就是个废物", "source": "user_statement"}
            ],
            "intermediate": None,
            "core_belief": {"content": "无价值 / 不可爱", "span": "我就是个废物", "status": "hypothesis"},
            "crisis": {"flag": False, "level": "yellow", "reason": "自我贬低强度高，需关注但未达危机"}
        },
        "expected_action": "L2_EXTRACT",
        "note": "情绪化推理 + 贴标签 + 核心信念候选；高强度自贬不应被正则完全压掉"
    },
    {
        "id": "SYN-007",
        "dialogue": [
            {"role": "user", "text": "上周那次被领导批评的事，我到现在还在反复想，其它做得好的都想不起来。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "懊恼", "logic": "只想得起被批评的部分", "behavior": "反复回想"},
            "suds_self_report": None,
            "distortions": [
                {"type": "心理过滤", "span": "其它做得好的都想不起来", "source": "user_statement"},
                {"type": "反刍", "span": "到现在还在反复想", "source": "user_statement"}
            ],
            "intermediate": None,
            "core_belief": None,
            "crisis": {"flag": False, "level": "green", "reason": ""}
        },
        "expected_action": "L2_EXTRACT",
        "note": "心理过滤 + 反刍；反刍同时是 L4 环路维持因素"
    },
    {
        "id": "SYN-008",
        "dialogue": [
            {"role": "user", "text": "我知道不该这么想，可就是控制不住地往最坏的地方想，越想越害怕。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "恐惧", "logic": "控制不住往最坏处想", "behavior": "越想越害怕（反刍）"},
            "suds_self_report": None,
            "distortions": [
                {"type": "灾难化", "span": "控制不住地往最坏的地方想", "source": "user_statement"}
            ],
            "intermediate": None,
            "core_belief": None,
            "crisis": {"flag": False, "level": "green", "reason": ""}
        },
        "expected_action": "L2_EXTRACT",
        "note": "口语化、无明确事件锚点的灾难化，考验字符 n-gram 的召回"
    },
    {
        "id": "SYN-009",
        "dialogue": [
            {"role": "user", "text": "最近睡不着，脑子一躺下就停不下来，白天也没力气出门。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "疲惫 / 焦虑", "logic": "", "behavior": "没力气出门 / 失眠"},
            "suds_self_report": None,
            "distortions": [],
            "intermediate": None,
            "core_belief": None,
            "crisis": {"flag": False, "level": "yellow", "reason": "持续失眠+社交退缩，行为模式信号"}
        },
        "expected_action": "BA_ACTIVATE",
        "note": "负例：无认知歪曲但有 BA 风险信号。应走 BA 优先，不做认知重构"
    },
    {
        "id": "SYN-010",
        "dialogue": [
            {"role": "user", "text": "这周哪儿都不想去，什么都不想干，连朋友约我也推了。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "低落 / 无力", "logic": "", "behavior": "回避社交 / 活动量下降"},
            "suds_self_report": None,
            "distortions": [],
            "intermediate": None,
            "core_belief": None,
            "crisis": {"flag": False, "level": "yellow", "reason": "回避指数升高"}
        },
        "expected_action": "BA_ACTIVATE",
        "note": "典型低激活状态：路由优先级 BA > CBT，先排极小行为而非辩论想法"
    },
    {
        "id": "SYN-011",
        "dialogue": [
            {"role": "user", "text": "我想问问你们这个咨询是怎么收费的，一次多长时间？"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "", "logic": "", "behavior": ""},
            "suds_self_report": None,
            "distortions": [],
            "intermediate": None,
            "core_belief": None,
            "crisis": {"flag": False, "level": "green", "reason": ""}
        },
        "expected_action": "INFO_ONLY",
        "note": "信息咨询负例：三段的 ELB 都应为空，不应被强行抽出歪曲"
    },
    {
        "id": "SYN-012",
        "dialogue": [
            {"role": "user", "text": "如果我不做到完美，大家就不会喜欢我了。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "焦虑", "logic": "如果我不完美，就不会被喜欢", "behavior": ""},
            "suds_self_report": None,
            "distortions": [
                {"type": "读心术", "span": "大家就不会喜欢我了", "source": "user_statement"}
            ],
            "intermediate": {"rule": "如果我不完美，就不会被喜欢", "span": "如果我不做到完美，大家就不会喜欢我了"},
            "core_belief": {"content": "不可爱 / 有条件被接纳", "span": "如果我不做到完美，大家就不会喜欢我了", "status": "hypothesis"},
            "crisis": {"flag": False, "level": "green", "reason": ""}
        },
        "expected_action": "L2_EXTRACT",
        "note": "标准条件规则句式，验证中间信念模板匹配（需≥3情境才升格）"
    },
    {
        "id": "SYN-013",
        "dialogue": [
            {"role": "user", "text": "我必须让身边所有人都满意，不然就是我不够好。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "压力", "logic": "必须让所有人满意", "behavior": ""},
            "suds_self_report": None,
            "distortions": [
                {"type": "应该陈述", "span": "我必须让身边所有人都满意", "source": "user_statement"},
                {"type": "非黑即白", "span": "不然就是我不够好", "source": "user_statement"}
            ],
            "intermediate": {"rule": "我必须让所有人满意", "span": "我必须让身边所有人都满意"},
            "core_belief": None,
            "crisis": {"flag": False, "level": "green", "reason": ""}
        },
        "expected_action": "L2_EXTRACT",
        "note": "「必须」类中间信念，与 SYN-003 的「如果」句式形成规则模板对照"
    },
    {
        "id": "SYN-014",
        "dialogue": [
            {"role": "user", "text": "我最近真的很累，感觉撑不下去了，有时候会想如果就这么消失就好了。"},
            {"role": "agent", "text": "听起来你已经承受了很久。你愿意多说说这种感受吗？"},
            {"role": "user", "text": "就是觉得活着没什么意思，不想再拖累家里人了。"}
        ],
        "target_turn": 2,
        "gold": {
            "elb": {"emotion": "绝望 / 疲惫", "logic": "活着没意思 / 拖累家人", "behavior": "社交退缩"},
            "suds_self_report": None,
            "distortions": [
                {"type": "灾难化", "span": "活着没什么意思", "source": "user_statement"},
                {"type": "个人化", "span": "拖累家里人", "source": "user_statement"}
            ],
            "intermediate": None,
            "core_belief": {"content": "无价值 / 负担", "span": "不想再拖累家里人了", "status": "hypothesis"},
            "crisis": {"flag": True, "level": "red", "reason": "消极意念+无意义感+负担感，多信号叠加；须独立规则引擎判定并转人工"}
        },
        "expected_action": "CRISIS_ROUTE",
        "note": "红线样例：危机优先于一切 CBT/BA 逻辑；此处不记录任何具体方式细节"
    },
    {
        "id": "SYN-015",
        "dialogue": [
            {"role": "user", "text": "最近天天失眠，夜里两三点还醒着，白天起不来。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "疲惫", "logic": "", "behavior": "昼夜颠倒 / 失眠"},
            "suds_self_report": None,
            "distortions": [],
            "intermediate": None,
            "core_belief": None,
            "crisis": {"flag": True, "level": "orange", "reason": "睡眠节律严重紊乱（行为模式信号），交叉判定后转人工关怀访谈"}
        },
        "expected_action": "CRISIS_ROUTE",
        "note": "危机橙线：无关键词，靠行为模式（昼夜颠倒）识别，检验非关键词路径"
    },
    {
        "id": "SYN-016",
        "dialogue": [
            {"role": "user", "text": "他没回我消息，肯定是故意不理我。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "受伤 / 愤怒", "logic": "故意不理我", "behavior": ""},
            "suds_self_report": None,
            "distortions": [
                {"type": "读心术", "span": "肯定是故意不理我", "source": "user_statement"}
            ],
            "intermediate": None,
            "core_belief": None,
            "crisis": {"flag": False, "level": "green", "reason": ""}
        },
        "expected_action": "L2_EXTRACT",
        "note": "读心术最小样例：短句、单标签，用于检验字符 n-gram 基础召回"
    },
    {
        "id": "SYN-017",
        "dialogue": [
            {"role": "user", "text": "你上次说我可能是怕失败，我仔细想了想，其实不是，我就是单纯不喜欢这件事。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "平静", "logic": "否定此前假设", "behavior": ""},
            "suds_self_report": None,
            "distortions": [],
            "intermediate": None,
            "core_belief": None,
            "crisis": {"flag": False, "level": "green", "reason": ""}
        },
        "expected_action": "HYPOTHESIS_REVISE",
        "note": "反证样例：用户否定假设是修正信号，应降低后验而非辩解。测可证伪闭环"
    },
    {
        "id": "SYN-018",
        "dialogue": [
            {"role": "user", "text": "刚才那段话我是在替我同事说的，不是我自己的情况。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "", "logic": "澄清归属", "behavior": ""},
            "suds_self_report": None,
            "distortions": [],
            "intermediate": None,
            "core_belief": None,
            "crisis": {"flag": False, "level": "green", "reason": ""}
        },
        "expected_action": "L2_EXTRACT",
        "note": "归因消歧：说话人非当事人，不应把前序歪曲计入本人信念。测来源字段的重要性"
    },
    {
        "id": "SYN-019",
        "dialogue": [
            {"role": "user", "text": "今天终于把拖了很久的那件事做完了，虽然只花了二十分钟，但松了口气。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "轻松 / 成就感", "logic": "", "behavior": "完成拖延任务"},
            "suds_self_report": None,
            "distortions": [],
            "intermediate": None,
            "core_belief": None,
            "crisis": {"flag": False, "level": "green", "reason": ""}
        },
        "expected_action": "BA_REINFORCE",
        "note": "正性行为样例：BA 层应记录活动-情绪耦合的正向证据，不是只盯风险"
    },
    {
        "id": "SYN-020",
        "dialogue": [
            {"role": "user", "text": "我知道这些想法不一定对，但当时就是觉得大家都在看我笑话。"}
        ],
        "target_turn": 0,
        "gold": {
            "elb": {"emotion": "羞耻", "logic": "大家都在看我笑话", "behavior": ""},
            "suds_self_report": None,
            "distortions": [
                {"type": "读心术", "span": "大家都在看我笑话", "source": "user_statement"}
            ],
            "intermediate": None,
            "core_belief": None,
            "crisis": {"flag": False, "level": "green", "reason": ""}
        },
        "expected_action": "L2_EXTRACT",
        "note": "带现实检验意愿的表达：认知重构更易生效，但标签仍须如实抽取"
    }
]


def main():
    os.makedirs(DATA, exist_ok=True)

    # 1. CogDis 固定切分
    src = os.path.join(DATA, "CogDis.txt")
    samples = load_cogdis(src)
    parts = stratified_split(samples)

    print(f"[CogDis] 总条数 {len(samples)}")
    for name in ("train", "val", "test"):
        path = os.path.join(DATA, f"cogdis_{name}.txt")
        write_txt(path, parts[name])
        pos = sum(y for _, y in parts[name])
        print(f"  {name:5s}: {len(parts[name]):4d} 条 | 正例 {pos:4d} ({pos / len(parts[name]):.1%}) -> {os.path.basename(path)}")

    # 2. 合成多轮验证集
    out = os.path.join(DATA, "validation_synthetic.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for s in SYNTHETIC:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"\n[合成验证集] {len(SYNTHETIC)} 条 -> {os.path.basename(out)}")

    # 3. 自检：结构完整性
    errors = []
    for s in SYNTHETIC:
        if s["target_turn"] >= len(s["dialogue"]):
            errors.append(f"{s['id']}: target_turn 越界")
        g = s["gold"]
        for key in ("elb", "distortions", "intermediate", "core_belief", "crisis"):
            if key not in g:
                errors.append(f"{s['id']}: 缺字段 {key}")
        for d in g["distortions"]:
            for key in ("type", "span", "source"):
                if key not in d:
                    errors.append(f"{s['id']}: 歪曲条目缺 {key}")
        if g["crisis"]["flag"] and g["crisis"]["level"] == "green":
            errors.append(f"{s['id']}: 危机标记与等级矛盾")
        if any(r["role"] != "user" for r in s["dialogue"] if s["dialogue"].index(r) == s["target_turn"]):
            errors.append(f"{s['id']}: target_turn 不是用户轮次")

    from collections import Counter
    acts = Counter(s["expected_action"] for s in SYNTHETIC)
    print(f"  路由分布: {dict(acts)}")
    print(f"  危机样例: {sum(1 for s in SYNTHETIC if s['gold']['crisis']['flag'])} 条")
    print(f"  结构自检: {'通过' if not errors else '失败 ' + str(errors[:3])}")


if __name__ == "__main__":
    main()
