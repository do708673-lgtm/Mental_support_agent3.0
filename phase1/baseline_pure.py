"""阶段 1 · 认知歪曲检测基线（零依赖纯 Python 实现）

数据集: 清华 ACL 2024 CogDis.txt (4001 条, 1129 条认知歪曲)
特征:   中文字符 bigram + unigram, TF-IDF 加权
模型:   逻辑回归 (手写 SGD, L2 正则)
评估:   分层 5 折交叉验证 + 留出集, 输出 macro-F1 / accuracy / 混淆矩阵

设计原则: 不依赖任何第三方库, 保证在任何环境可复现、可审计。
"""

import math
import random
import re
from collections import Counter, defaultdict

DATA_PATH = "data/CogDis.txt"
SEED = 20241202
N_FOLDS = 5
EPOCHS = 30
LR = 0.5
L2 = 1e-4
MIN_DF = 2


# ---------------------------------------------------------------- 数据加载
def load_data(path):
    """加载 CogDis.txt: 每行 '文本\\t标签', 标签 1=认知歪曲 0=正常."""
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if "\t" not in line:
                continue
            text, label = line.rsplit("\t", 1)
            samples.append((text.strip(), int(label)))
    return samples


# ---------------------------------------------------------------- 特征提取
def tokenize(text):
    """字符级 unigram + bigram, 过滤空白与标点.

    不用分词器的理由: (1) 零依赖; (2) 心理短文里口语化表达多,
    字符 n-gram 对未登录词和情绪词更稳健。
    """
    text = re.sub(r"\s+", "", text)
    chars = [c for c in text if not re.match(r"[\W_]", c)]
    bigrams = [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    return chars + bigrams


def build_vocab(samples, min_df=MIN_DF):
    df = Counter()
    for text, _ in samples:
        df.update(set(tokenize(text)))
    vocab = {tok for tok, n in df.items() if n >= min_df}
    return sorted(vocab)


def vectorize(text, vocab, idf):
    """返回 TF-IDF 稀疏表示: dict[feature_idx] = weight."""
    toks = tokenize(text)
    tf = Counter(toks)
    vec = {}
    for tok, count in tf.items():
        if tok not in vocab:
            continue
        # 对数词频, 抑制长文本优势
        vec[vocab[tok]] = (1.0 + math.log(count)) * idf[tok]
    # L2 归一化
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {k: v / norm for k, v in vec.items()}


def compute_idf(samples, vocab):
    df = Counter()
    n = len(samples)
    for text, _ in samples:
        df.update(set(tokenize(text)) & vocab)
    return {tok: math.log((n + 1) / (df[tok] + 1)) + 1.0 for tok in vocab}


# ---------------------------------------------------------------- 逻辑回归
class LogisticRegression:
    def __init__(self, n_features, epochs=EPOCHS, lr=LR, l2=L2):
        self.w = [0.0] * n_features
        self.b = 0.0
        self.epochs = epochs
        self.lr = lr
        self.l2 = l2

    def fit(self, X, y):
        n = len(X)
        for epoch in range(self.epochs):
            # 打乱顺序, 随机梯度下降
            idx = list(range(n))
            random.shuffle(idx)
            for i in idx:
                xi, yi = X[i], y[i]
                score = self.b + sum(self.w[j] * v for j, v in xi.items())
                # sigmoid, 防溢出
                p = 1.0 / (1.0 + math.exp(-max(-30, min(30, score))))
                err = p - yi
                self.b -= self.lr * err
                for j, v in xi.items():
                    self.w[j] -= self.lr * (err * v + self.l2 * self.w[j])

    def predict_proba(self, xi):
        score = self.b + sum(self.w[j] * v for j, v in xi.items())
        return 1.0 / (1.0 + math.exp(-max(-30, min(30, score))))


# ---------------------------------------------------------------- 评估
def stratified_folds(samples, k=N_FOLDS, seed=SEED):
    """按标签分层划分 k 折, 保证每折正负比例一致."""
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for s in samples:
        by_label[s[1]].append(s)
    folds = [[] for _ in range(k)]
    for label, items in by_label.items():
        rng.shuffle(items)
        for i, s in enumerate(items):
            folds[i % k].append(s)
    for f in folds:
        rng.shuffle(f)
    return folds


def evaluate(y_true, y_pred, y_prob=None):
    """输出 accuracy / precision / recall / F1 / macro-F1 / 混淆矩阵."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    acc = (tp + tn) / len(y_true)
    p1 = tp / (tp + fp) if tp + fp else 0.0
    r1 = tp / (tp + fn) if tp + fn else 0.0
    f1_1 = 2 * p1 * r1 / (p1 + r1) if p1 + r1 else 0.0
    p0 = tn / (tn + fn) if tn + fn else 0.0
    r0 = tn / (tn + fp) if tn + fp else 0.0
    f1_0 = 2 * p0 * r0 / (p0 + r0) if p0 + r0 else 0.0
    macro_f1 = (f1_1 + f1_0) / 2

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "distortion_precision": p1,
        "distortion_recall": r1,
        "distortion_f1": f1_1,
        "normal_f1": f1_0,
        "confusion": (tp, tn, fp, fn),
    }


# ---------------------------------------------------------------- 主流程
def run():
    print("=" * 64)
    print("阶段 1 · 认知歪曲检测基线（纯 Python / TF-IDF + LR）")
    print("=" * 64)

    samples = load_data(DATA_PATH)
    pos = sum(y for _, y in samples)
    print(f"\n[数据] 总条数 {len(samples)} | 正例 {pos} ({pos/len(samples):.1%}) | 负例 {len(samples)-pos}")

    folds = stratified_folds(samples)
    all_true, all_pred, all_prob = [], [], []

    for fold_i in range(N_FOLDS):
        test = folds[fold_i]
        train = [s for j, f in enumerate(folds) if j != fold_i for s in f]

        vocab = build_vocab(train)
        idf = compute_idf(train, set(vocab))
        vocab_idx = {tok: i for i, tok in enumerate(vocab)}

        X_train = [vectorize(t, vocab_idx, idf) for t, _ in train]
        y_train = [y for _, y in train]
        X_test = [vectorize(t, vocab_idx, idf) for t, _ in test]
        y_test = [y for _, y in test]

        model = LogisticRegression(len(vocab))
        model.fit(X_train, y_train)

        probs = [model.predict_proba(x) for x in X_test]
        preds = [1 if p >= 0.5 else 0 for p in probs]

        all_true.extend(y_test)
        all_pred.extend(preds)
        all_prob.extend(probs)

        m = evaluate(y_test, preds)
        print(f"[折 {fold_i+1}/{N_FOLDS}] 特征 {len(vocab):5d} | acc {m['accuracy']:.4f} | macro-F1 {m['macro_f1']:.4f} | 歪曲F1 {m['distortion_f1']:.4f}")

    m = evaluate(all_true, all_pred)
    tp, tn, fp, fn = m["confusion"]
    print("\n" + "-" * 64)
    print("【汇总结果 · 5 折交叉验证】")
    print(f"  Accuracy       : {m['accuracy']:.4f}")
    print(f"  Macro-F1       : {m['macro_f1']:.4f}   ← 核心指标 (目标 ≥0.80)")
    print(f"  歪曲类 F1      : {m['distortion_f1']:.4f}  (P={m['distortion_precision']:.4f}, R={m['distortion_recall']:.4f})")
    print(f"  正常类 F1      : {m['normal_f1']:.4f}")
    print(f"  混淆矩阵       : TP={tp} TN={tn} FP={fp} FN={fn}")
    print(f"  漏检率 (FN/正例): {fn/(tp+fn):.4f}   ← 安全相关指标")
    print("-" * 64)

    # 论文参照
    print("\n[参照] 论文 RoBERTa-wwm-ext 五分类 Acc 82.85%; 二分类检测 Acc ~89.6%")
    print("[说明] 本基线为无预训练、纯字符 n-gram 的对照下限。")
    print("        若 macro-F1 达 0.75+ 说明数据可用; 0.80+ 可进入下一阶段。")

    # 输出高置信度误判样本, 供人工检查
    errors = []
    for (text, _), t, p, pr in zip(samples, all_true, all_pred, all_prob):
        if t != p:
            errors.append((abs(pr - 0.5), text, t, p, pr))
    errors.sort(reverse=True)
    print("\n[高置信度误判样本 · 前 8 条]")
    for conf, text, t, p, pr in errors[:8]:
        print(f"  真={t} 预={p} p={pr:.3f} | {text[:55]}")

    return m


if __name__ == "__main__":
    run()
