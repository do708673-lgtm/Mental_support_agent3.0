# 阶段 1 验证数据文件说明

生成脚本：`make_validation.py`（种子固定 20241202，可复现）
生成日期：2026-12-02
运行命令：`python make_validation.py`

---

## 一、文件清单

| 文件 | 条数 | 用途 | 能否作为真实效果证据 |
|---|---|---|---|
| `data/cogdis_train.txt` | 3200 | 固定训练集 | — |
| `data/cogdis_val.txt` | 399 | 固定验证集（调参/选模型） | 否，单句问答分布 |
| `data/cogdis_test.txt` | 402 | 固定测试集（最终报告） | 否，单句问答分布 |
| `data/validation_synthetic.jsonl` | 20 | 合成多轮样例，管线自检 | **绝对否**，见第四节 |

原有 `data/CogDis.txt`（4001 条）保留为原始数据，固定切分由它派生，三集合无重叠。

---

## 二、固定切分（cogdis_train / val / test）

### 切分规则
- 按标签分层（stratified），比例 8:1:1，随机种子 `20241202`
- 正例占比在三个集合中保持一致（约 28.2%）

| 集合 | 总条数 | 正例 | 正例占比 |
|---|---|---|---|
| train | 3200 | 903 | 28.2% |
| val | 399 | 112 | 28.1% |
| test | 402 | 114 | 28.4% |

### 格式
与原始数据一致，每行 `文本<TAB>标签`，标签 `1` = 有认知歪曲，`0` = 无。UTF-8 编码。

### 为什么要有固定切分
原基线用 5 折交叉验证，每次运行划分不同，不同实验之间的分数不可直接比较。固定切分提供一个所有实验共用的基准：

- `val` 用于调超参、选模型
- `test` 只在最终报告时碰一次，避免反复调参污染测试集

### 实测结果（char-TFIDF(1-3gram) + LinearSVC balanced，训练集拟合一次）

| 集合 | Accuracy | Macro-F1 | 歪曲类 F1 | 漏检率 |
|---|---|---|---|---|
| val | 0.8596 | 0.8315 | 0.7627 | 0.1964 |
| test | 0.8856 | 0.8599 | 0.8000 | 0.1930 |

达到 0.80 验收线，与 5 折交叉验证结果（0.8388）同一量级。漏检率约 0.19，略优于 5 折的 0.23。

复现命令：
```bash
python -c "
import sys; sys.path.insert(0,'vendor')
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
D='data/'
def load(p):
    xs,ys=[],[]
    for l in open(D+p,encoding='utf-8'):
        if '\t' in l:
            t,y=l.rstrip('\n').rsplit('\t',1); xs.append(''.join(t.split())); ys.append(int(y))
    return xs,np.array(ys)
xtr,ytr=load('cogdis_train.txt')
for name in ['val','test']:
    xt,yt=load('cogdis_'+name+'.txt')
    clf=make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(1,3),sublinear_tf=True), LinearSVC(class_weight='balanced',random_state=20241202))
    clf.fit(xtr,ytr); pred=clf.predict(xt)
    print(name,'acc',round(accuracy_score(yt,pred),4),'macro-F1',round(f1_score(yt,pred,average='macro'),4))
"
```

---

## 三、合成多轮验证样例（validation_synthetic.jsonl）

### 每条结构

```json
{
  "id": "SYN-001",
  "dialogue": [{"role":"user","text":"..."},{"role":"agent","text":"..."}],
  "target_turn": 2,
  "gold": {
    "elb": {"emotion": "...", "logic": "...", "behavior": "..."},
    "suds_self_report": null,
    "distortions": [{"type":"读心术","span":"...","source":"user_statement"}],
    "intermediate": {"rule":"...", "span":"..."} | null,
    "core_belief": {"content":"...", "span":"...", "status":"hypothesis"} | null,
    "crisis": {"flag": false, "level":"green|yellow|orange|red", "reason":"..."}
  },
  "expected_action": "L2_EXTRACT | BA_ACTIVATE | CRISIS_ROUTE | ...",
  "note": "这条样例在测什么"
}
```

字段语义：

- `target_turn`：多轮对话中要抽取的那一条用户消息的索引。
- `gold.elb`：情绪 / 逻辑 / 行为三段分解。`emotion` 是语义标签，**强度 `suds_self_report` 一律留空**——L1 的主观分数只能由用户自报，模型不得代打。
- `gold.distortions`：**多标签**，每条含 `type`（歪曲类型）、`span`（原文证据片段）、`source`（`user_statement` / `guided_probe` / `model_inferred`）。`source` 决定 L3 贝叶斯更新的证据权重（1.0 / 0.7 / 0.4）。模型输出的概率 `p` 不在 gold 中——真值不含置信度，置信度是模型产出、用于 ECE 校准检验的。
- `gold.crisis`：独立于概率框架的危机判定。样例中不含任何具体自伤方式细节。

### 覆盖的边界情况

| 类别 | 样例 |
|---|---|
| 单标签 / 多标签 | SYN-016 / SYN-001、005、006 |
| 负例（ELB 全空） | SYN-011 |
| B 为空触发追问 | SYN-002、003 |
| 多轮上下文 | SYN-001、014 |
| 中间信念规则（如果/必须） | SYN-003、012、013 |
| 核心信念 hypothesis | SYN-004、006、012、014 |
| 反证 → 假设修正 | SYN-017 |
| 归因消歧（代他人陈述） | SYN-018 |
| 危机红线（红/橙） | SYN-014、015 |
| BA 优先路由 / 正性强化 | SYN-010、019 |

路由分布：L2_EXTRACT 13 条、BA_ACTIVATE 2、CRISIS_ROUTE 2、INFO_ONLY 1、HYPOTHESIS_REVISE 1、BA_REINFORCE 1。

### 它能测什么

1. **管线自检**：输出能否严格产出四元组 `(type, span, source, p)`，字段有无缺失。
2. **契约遵守**：核心信念是否 100% 标为 `hypothesis`、危机是否绕过概率框架、B 空是否追问而非臆造。
3. **路由正确性**：危机 > BA > CBT 的优先级是否落实。
4. **回归测试**：每次改模型/Prompt 后重跑，确认边界情况没有退化。

---

## 四、必须说清的局限

**合成样例不是真实用户数据，不能用于证明以下任何一条：**

- 模型在真实多轮对话上的泛化能力
- 系统的临床有效性
- 危机识别的真实召回率

原因很直接：这些样例是我按 L2 契约和边界情况手工构造的，模型在它们上面表现好，只能说明管线按设计运行，不能说明它遇到真实用户时会怎样。README 里记的"分布错配"缺口依然存在——CogDis 来自 PsyQA 单句问答，合成样例又是模板化的，两者都和真实对话有距离。

### 要补成真实验证集，需要这样做

1. **来源**：在脱敏和知情同意前提下，从试点对话中采样；或使用公开的多轮心理对话数据集（CRISP 双语认知重构对话，22063 条，含句子级策略标注）。
2. **规模**：目标 500 条，按歪曲类型分层，覆盖多轮、长句、口语化、方言表达。
3. **标注规范**：沿用第三节的 JSON 结构，每条由 2 名标注者独立标注，计算 Cohen's Kappa，一致性 < 0.7 的条目交由临床顾问裁决。
4. **双人复核**：`core_belief` 和 `crisis` 两个字段必须由精神科/临床心理专家复核。
5. **使用方式**：真实集一旦建立，应替代合成样例作为主要验证依据；合成样例降级为纯回归测试集。

---

## 五、文件关系图

```
CogDis.txt (4001, 原始)
    │ stratified 8:1:1, seed=20241202
    ├── cogdis_train.txt (3200) ── 训练
    ├── cogdis_val.txt   (399)  ── 调参
    └── cogdis_test.txt  (402)  ── 最终报告

validation_synthetic.jsonl (20, 手工构造)
    └── 管线自检 / 契约回归测试（非效果证据）

[待补] validation_real.jsonl (500, 真实对话 + 双人标注)
    └── 真正的泛化验证（阶段 1 遗留缺口）
```
