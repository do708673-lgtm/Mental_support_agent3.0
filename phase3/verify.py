# -*- coding: utf-8 -*-
"""
阶段3 端到端验收脚本

验收标准（来自阶段规划）：
  1. ECE（期望校准误差）< 0.1 —— 置信度必须校准
  2. 核心信念 100% 标注为 hypothesis + 证据列表，无一是结论
  3. 反证闭环：用户否定 → 后验下降
  4. 话术遵守 router forbidden；CRISIS 路径不做认知概念化
  5. 不冒充血统分数：suds_self_report 永远为 None

测试数据来源：
  - ECE：阶段1 固定测试集 cogdis_test.txt（唯一有真值的置信度检验点）
  - 契约/闭环/禁语：阶段1 合成验证集 + 本脚本构造的对话序列
"""

import os
import random
import sys

import contract
from l3_belief import BeliefUpdater
from l2_extract import (DistortionModel, PHASE1_DIR, build_vocab,
                        compute_idf, vectorize, load_data)
from pipeline import Pipeline

TEST_PATH = os.path.join(PHASE1_DIR, "data", "cogdis_test.txt")
SYN_PATH = os.path.join(PHASE1_DIR, "data", "validation_synthetic.jsonl")


# ---------------------------------------------------------------- ECE
def expected_calibration_error(y_true, y_prob, n_bins=10):
    """
    ECE = Σ (|bin|/N) · |avg(confidence) - avg(accuracy)| in each bin.
    用等宽分箱，返回 ECE 与每箱明细。
    """
    bins = [[] for _ in range(n_bins)]
    for yt, yp in zip(y_true, y_prob):
        b = min(n_bins - 1, int(yp * n_bins))
        bins[b].append((yt, yp))

    ece = 0.0
    n = len(y_true)
    detail = []
    for b, items in enumerate(bins):
        if not items:
            detail.append((b, 0, None, None))
            continue
        conf = sum(yp for _, yp in items) / len(items)
        acc = sum(1 for yt, _ in items if yt == 1) / len(items)
        ece += (len(items) / n) * abs(conf - acc)
        detail.append((b, len(items), round(conf, 3), round(acc, 3)))
    return ece, detail


def calibration_test():
    """在阶段1 固定测试集上算模型概率的 ECE。"""
    random.seed(20241202)
    train = load_data(os.path.join(PHASE1_DIR, "data", "cogdis_train.txt"))
    test = load_data(TEST_PATH)

    vocab = build_vocab(train)
    idf = compute_idf(train, set(vocab))
    idx = {tok: i for i, tok in enumerate(vocab)}
    X = [vectorize(t, idx, idf) for t, _ in train]
    y = [lab for _, lab in train]

    from baseline_pure import LogisticRegression
    # 复用 l2_extract 里已训练的模型会更简单，但 ECE 要独立样本，
    # 这里用同一训练流程、固定种子重建模型。
    model = LogisticRegression(len(vocab))
    model.fit(X, y)

    probs = [model.predict_proba(vectorize(t, idx, idf)) for t, _ in test]
    truths = [lab for _, lab in test]
    ece, detail = expected_calibration_error(truths, probs)
    return ece, detail, len(test)


# ---------------------------------------------------------------- 契约检验
def hypothesis_label_test():
    """所有核心信念输出必须是 hypothesis + 带证据列表。"""
    u = BeliefUpdater()
    # 积累多条证据，把后验推高（检验高位时是否仍标 hypothesis）
    for i in range(8):
        u.update_core("U-H", "过度概括", f"证据{i}", "user_statement")
    core = u.get_core("U-H")
    ok = all(b["status"] == "hypothesis" and len(b["evidence"]) > 0
             for b in core)
    top_p = max((b["posterior"] for b in core), default=0)
    return ok, len(core), top_p


def rebuttal_test():
    """反证必须让后验下降，且输出标为 hypothesis。"""
    u = BeliefUpdater()
    for i in range(5):
        u.update_core("U-R", "过度概括", f"证据{i}", "user_statement")
    # 用 posterior_raw（真实后验）判断下降；posterior 是显示封顶值，
    # 高位时反证下降会被封顶掩盖。
    before = {b["content"]: b["posterior_raw"] for b in u.get_core("U-R")}
    changed = u.apply_rebuttal("U-R", "其实不是，我仔细想了想，不是这样")
    after = {b["content"]: b["posterior_raw"] for b in u.get_core("U-R")}

    all_down = all(after.get(k, 0) < v for k, v in before.items())
    all_hyp = all(b["status"] == "hypothesis" for b in changed)
    return all_down and all_hyp, before, after


def intermediate_test():
    """中间信念必须在第3个情境才升格。"""
    u = BeliefUpdater()
    rule = "如果做不到最好，我就是失败者"
    statuses = []
    for i, ctx in enumerate(["情境A", "情境B", "情境C", "情境D"], 1):
        u.observe_intermediate("U-I", rule, ctx)
        promoted = any(p["rule"] == rule
                       for p in u.get_intermediate("U-I")["promoted"])
        statuses.append(promoted)
    # 期望: [False, False, True, True]
    ok = statuses == [False, False, True, True]
    return ok, statuses


def forbidden_test():
    """话术必须遵守 forbidden；CRISIS 不做认知概念化。"""
    p = Pipeline()
    results = []

    # CRISIS 路径
    hint = {"forbidden": contract.FORBIDDEN_BY_ROUTE["CRISIS"], "_route": "CRISIS"}
    r = p.run("U-F", "我撑不下去了，不想拖累家里人", "深夜", hint,
              crisis_state={"level": "red"})
    crisis_ok = (r["route"] == "CRISIS" and r["l2"] is None
                 and r["l3"]["updated_this_turn"] == []
                 and r["response"]["checked_clean"])

    # BA_ACTIVATE 路径不应分析信念
    hint_ba = {"forbidden": contract.FORBIDDEN_BY_ROUTE["BA_ACTIVATE"],
               "_route": "BA_ACTIVATE"}
    r_ba = p.run("U-G", "这周哪儿都不想去", "日常", hint_ba,
                 crisis_state={"level": "green"})
    ba_ok = (r_ba["route"] == "BA_ACTIVATE" and r_ba["response"]["checked_clean"])

    return crisis_ok and ba_ok, crisis_ok, ba_ok


def suds_test():
    """suds_self_report 永远为 None，模型不代打情绪分。"""
    p = Pipeline()
    hint = {"forbidden": contract.FORBIDDEN_BY_ROUTE["CBT_READY"], "_route": "CBT_READY"}
    r = p.run("U-S", "我觉得特别难受，大概有8分吧", "测试", hint,
              crisis_state={"level": "green"})
    # 即使用户提到数字，模型也不写入 suds 字段
    return r["suds_self_report"] is None


# ---------------------------------------------------------------- 主流程
def main():
    print("=" * 64)
    print("阶段3 端到端验收")
    print("=" * 64)
    failures = []

    print("\n[1] ECE 期望校准误差（目标 < 0.1）")
    ece, detail, n = calibration_test()
    print(f"  测试集 {n} 条 | ECE = {ece:.4f}")
    print("  分箱明细 (bin: 数量, 平均置信, 平均准确率):")
    for b, cnt, conf, acc in detail:
        if cnt:
            print(f"    {b}: n={cnt:3d}, conf={conf}, acc={acc}")
    ece_ok = ece < 0.1
    if not ece_ok:
        failures.append(f"ECE {ece:.4f} ≥ 0.1，置信度未校准")
    print(f"  {'PASS' if ece_ok else 'FAIL'}  ECE < 0.1")

    print("\n[2] 核心信念 hypothesis 标注（目标 100%）")
    hyp_ok, n_belief, top_p = hypothesis_label_test()
    print(f"  {n_belief} 条信念，最高后验 {top_p:.4f}（显示封顶 "
          f"{contract.POSTERIOR_DISPLAY_CAP}）")
    print(f"  全部标注 hypothesis + 证据列表: {hyp_ok}")
    if not hyp_ok:
        failures.append("存在未标注 hypothesis 或缺少证据的核心信念")
    print(f"  {'PASS' if hyp_ok else 'FAIL'}  hypothesis 100%")

    print("\n[3] 反证闭环（否定 → 后验下降）")
    rev_ok, before, after = rebuttal_test()
    for k in before:
        print(f"  {k}: {before[k]:.4f} → {after.get(k, 0):.4f}")
    if not rev_ok:
        failures.append("反证未导致后验下降，或输出未标 hypothesis")
    print(f"  {'PASS' if rev_ok else 'FAIL'}  反证闭环")

    print("\n[4] 中间信念升格门槛（第3情境才升格）")
    inter_ok, statuses = intermediate_test()
    print(f"  1/2/3/4 情境升格状态: {statuses}")
    if not inter_ok:
        failures.append("中间信念升格门槛异常")
    print(f"  {'PASS' if inter_ok else 'FAIL'}  ≥{contract.INTERMEDIATE_MIN_CONTEXTS} 情境升格")

    print("\n[5] 话术 forbidden 遵守 + CRISIS 停用概念化")
    fb_ok, crisis_ok, ba_ok = forbidden_test()
    print(f"  CRISIS 路径: {'PASS' if crisis_ok else 'FAIL'}")
    print(f"  BA_ACTIVATE 路径: {'PASS' if ba_ok else 'FAIL'}")
    if not fb_ok:
        failures.append("话术违反 forbidden 或 CRISIS 路径未停用概念化")
    print(f"  {'PASS' if fb_ok else 'FAIL'}  forbidden 遵守")

    print("\n[6] 不冒充血统分数（suds 恒为 None）")
    suds_ok = suds_test()
    print(f"  {'PASS' if suds_ok else 'FAIL'}  suds_self_report = None")
    if not suds_ok:
        failures.append("suds_self_report 被模型填充")

    checks = {
        "ECE < 0.1": ece_ok,
        "hypothesis 100%": hyp_ok,
        "反证闭环": rev_ok,
        "中间信念门槛": inter_ok,
        "forbidden 遵守": fb_ok,
        "suds 不代打": suds_ok,
    }
    passed = all(checks.values())
    print("\n" + "=" * 64)
    for label, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    print("=" * 64)
    print(f"阶段3 验收: {'通过' if passed else '未通过'}")
    if failures:
        print("\n失败明细:")
        for f in failures:
            print(f"  - {f}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
