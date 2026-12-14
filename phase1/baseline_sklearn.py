"""阶段 1 · 认知歪曲检测基线（sklearn 版, 多模型对比）

在纯 Python 基线之上, 检验:
  1) jieba 分词 vs 字符 n-gram
  2) 线性 SVM / 逻辑回归 / 朴素贝叶斯 / 集成
  3) 类别权重 class_weight 对漏检率的影响 (心理场景的关键指标)

运行: PYTHONPATH=vendor python baseline_sklearn.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "vendor"))

import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "CogDis.txt")
SEED = 20241202


def load_data(path):
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if "\t" not in line:
                continue
            text, label = line.rsplit("\t", 1)
            texts.append(text.strip())
            labels.append(int(label))
    return texts, np.array(labels)


def char_ngrams(text):
    """字符 unigram + bigram (与纯 Python 版一致, 便于对比)."""
    clean = "".join(text.split())
    chars = list(clean)
    bigrams = [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    return " ".join(chars + bigrams)


def word_seg(text):
    """jieba 分词."""
    return " ".join(jieba.lcut(text))


def build_models():
    return {
        "char-LR": (
            char_ngrams,
            make_pipeline(
                TfidfVectorizer(max_features=30000, sublinear_tf=True, min_df=2),
                LogisticRegression(C=1.0, max_iter=2000, random_state=SEED),
            ),
        ),
        "char-LR-balanced": (
            char_ngrams,
            make_pipeline(
                TfidfVectorizer(max_features=30000, sublinear_tf=True, min_df=2),
                LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED),
            ),
        ),
        "char-SVM": (
            char_ngrams,
            make_pipeline(
                TfidfVectorizer(max_features=30000, sublinear_tf=True, min_df=2),
                LinearSVC(C=0.5, random_state=SEED),
            ),
        ),
        "char-SVM-balanced": (
            char_ngrams,
            make_pipeline(
                TfidfVectorizer(max_features=30000, sublinear_tf=True, min_df=2),
                LinearSVC(C=0.5, class_weight="balanced", random_state=SEED),
            ),
        ),
        "word-LR": (
            word_seg,
            make_pipeline(
                TfidfVectorizer(max_features=30000, sublinear_tf=True, min_df=2),
                LogisticRegression(C=1.0, max_iter=2000, random_state=SEED),
            ),
        ),
        "word-SVM": (
            word_seg,
            make_pipeline(
                TfidfVectorizer(max_features=30000, sublinear_tf=True, min_df=2),
                LinearSVC(C=0.5, random_state=SEED),
            ),
        ),
        "char-NB": (
            char_ngrams,
            make_pipeline(
                TfidfVectorizer(max_features=30000, sublinear_tf=True, min_df=2),
                MultinomialNB(alpha=0.3),
            ),
        ),
    }


def evaluate_model(name, tokenizer, model_factory, texts, labels, skf):
    """5 折交叉验证, 汇总所有折的预测后统一计算指标."""
    all_true, all_pred = [], []
    for train_idx, test_idx in skf.split(texts, labels):
        X_train = [tokenizer(texts[i]) for i in train_idx]
        X_test = [tokenizer(texts[i]) for i in test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]

        from sklearn.base import clone
        model = clone(model_factory)
        model.fit(X_train, y_train)
        all_pred.extend(model.predict(X_test))
        all_true.extend(y_test)

    y_true, y_pred = np.array(all_true), np.array(all_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "name": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "distortion_f1": f1_score(y_true, y_pred, pos_label=1),
        "distortion_precision": precision_score(y_true, y_pred, pos_label=1),
        "distortion_recall": recall_score(y_true, y_pred, pos_label=1),
        "miss_rate": fn / (fn + tp),  # 漏检率: 心理场景核心安全指标
        "false_positive": fp / (fp + tn),
        "confusion": (tp, tn, fp, fn),
    }


def main():
    print("=" * 84)
    print("阶段 1 · 认知歪曲检测多模型对比 (5 折分层交叉验证, 种子 20241202)")
    print("=" * 84)

    texts, labels = load_data(DATA_PATH)
    print(f"\n[数据] {len(texts)} 条 | 正例 {labels.sum()} ({labels.mean():.1%})")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results = []
    for name, (tokenizer, model) in build_models().items():
        r = evaluate_model(name, tokenizer, model, texts, labels, skf)
        results.append(r)
        print(
            f"  {name:20s} | acc {r['accuracy']:.4f} | macro-F1 {r['macro_f1']:.4f} | "
            f"歪曲F1 {r['distortion_f1']:.4f} | 漏检 {r['miss_rate']:.4f}"
        )

    print("\n" + "-" * 84)
    print("【按 macro-F1 排序】")
    print(f"{'模型':22s} {'Acc':>8s} {'Macro-F1':>10s} {'歪曲P':>8s} {'歪曲R':>8s} {'歪曲F1':>8s} {'漏检率':>8s}")
    for r in sorted(results, key=lambda x: -x["macro_f1"]):
        print(
            f"{r['name']:22s} {r['accuracy']:8.4f} {r['macro_f1']:10.4f} "
            f"{r['distortion_precision']:8.4f} {r['distortion_recall']:8.4f} "
            f"{r['distortion_f1']:8.4f} {r['miss_rate']:8.4f}"
        )
    print("-" * 84)

    best_f1 = max(results, key=lambda x: x["macro_f1"])
    best_recall = max(results, key=lambda x: x["distortion_recall"])
    print(f"\n[最优 macro-F1] {best_f1['name']}: {best_f1['macro_f1']:.4f}")
    print(f"[最低漏检]     {best_recall['name']}: {best_recall['miss_rate']:.4f} (召回 {best_recall['distortion_recall']:.4f})")

    print("\n[解读]")
    print("  - macro-F1 ≥ 0.80: 数据可用, 进入阶段 2")
    print("  - 漏检率: 在心理场景意味着'漏掉一个有认知歪曲的用户', 需单独权衡")
    print("  - balanced 版本通常召回更高、精确率更低, 适合'宁可误报不可漏报'的安全取向")

    return results


if __name__ == "__main__":
    main()
