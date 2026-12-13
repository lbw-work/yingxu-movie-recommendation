# 强化学习：五步推荐策略（表格 Q-learning）

本目录是「映序」课程项目的第三个模型：用表格 Q-learning 在一次连续发现会话中决定下一步推荐哪个题材。使用仓库内的影片表和观看切分。

估计环境用训练集，评估还需验证和测试画像历史。可在 [主页面](../frontend/demo.html) 选择推荐实验，或打开 [独立演示](demo_qlearning.html)。

主种子 7 的五步累计奖励在冷启动、验证画像、测试画像中分别为 3.476、3.614、3.616，较热门题材高 6.86%、11.88%、11.61%。三组都低于训练达标率排序和读取仿真条件期望的即时贪心。

## 1. 这部分做什么

「推荐实验」页的 Q-learning 面板需要：

1. 输入一个种子和 1–5 步长度；
2. 逐步给出：当前状态、推荐的题材、具体影片、仿真观看比例、单步奖励；
3. 同时给出热门基线、单步贪心基线的轨迹；
4. 返回累计奖励，供前端画对比条。

本目录负责 1–4 的全部离线部分：从 KION 训练集估计仿真环境、训练 Q 表、评估五种策略、把结果保存成后端可直接读取的产物。

不负责：前端页面、FastAPI 路由、SQLite、用户收藏。这些由队友完成；后端只需要调用 `reinforcement.service.simulate_experiment`。

## 2. 为什么比较不同折扣因子

上下文 Bandit 可以使用历史反馈，通常只优化即时奖励。这里的动作会消耗候选，反馈也会改变后续分布。用 Q-learning 探索未来收益，并用 γ=0 检查只学习即时收益时的表现。KION 缺少曝光和点击，不能直接估计 CTR。

## 3. MDP 定义

| 元素 | 定义 |
|---|---|
| 状态 `s` | `(step, preferred_genre_id, previous_genre_id, previous_feedback)` |
| `step` | 1–5，当前是会话第几步 |
| `preferred_genre_id` | 会话偏好；冷启动为 `None`，第一次出现 ≥80% 观看后设为该影片的主类型 |
| `previous_genre_id` | 上一步推荐的题材；第一步为 `None` |
| `previous_feedback` | `start` / `low`（<20%）/ `medium`（20%–<80%）/ `completed`（≥80%） |
| 动作 `a` | 7 个主类型之一：动作、冒险、动画、喜剧、剧情、科幻、惊悚 |
| 具体影片 | 在该类型中取「训练集达标率最高、且尚未推荐」的影片；并列时看观看量、再按 `item_id` |
| 奖励 `r` | 仿真观看比例 ÷ 100，范围 0–1 |
| 终止 | 第 5 步后结束；每部影片一个回合只能推荐一次 |

状态里的 `previous_feedback` 不是装饰：仿真器会根据它改变下一步的观看比例分布（见第 4 节），所以这是一个真正的序列决策问题。

## 4. 仿真环境怎么来

### 4.1 只用训练集

- 环境统计：`data/splits/train.parquet`（83,622 条，57,338 用户，2021-03-13 至 2021-07-22）。
- 验证/测试画像历史：`validation_history.parquet` / `test_history.parquet`，**只用来初始化评估回合的偏好**，不参与分布估计，也不参与 Q 表训练。
- 三组用户互不重叠。

### 4.2 用户偏好与上一反馈

按用户和观看日期分组。当天全部记录先读取同一份历史快照，再统一计入累计题材次数。累计次数相同时优先选择最近观看日次数多的题材，仍并列则按题材 ID 字母序。上一反馈按上一个有记录日期的平均观看百分比划档，首日为空。这样同一天的影片顺序不会改变历史特征。

日志只有聚合日期。用前一观看日的均值近似前一步反馈属于建模假设。仿真时每一步使用刚推荐的单片反馈。

### 4.3 三张直方图

对每个影片、每个偏好、每个上一反馈，统计 `watched_pct` 在 0–100 的 101 个整数桶：

- `P(pct | movie)`：影片整体分布；
- `P(pct | preference, movie)`：偏好 × 影片；
- `P(pct | preference, previous_feedback, movie)`：偏好 × 上一反馈 × 影片。

样本不足时不做硬回退，而做**经验贝叶斯收缩**：

```
p_movie = (movie_hist + 1) / (n_movie + 101)
p2      = (hist2 + 20 * p_movie) / (n2 + 20)
p3      = (hist3 + 30 * p2)      / (n3 + 30)
```

`20` / `30` 是收缩强度（`config.py` 里可改）。组内样本为 0 时自然退化成上一层，等价于 README 里「样本不足回退到影片整体分布」的平滑版本。每个状态桶的实际样本数保存在 `artifacts/environment.npz` 的 `hist3` 统计里（代码里也可查）。

### 4.4 会话采样

- 冷启动：偏好为空，第一步用 `P(pct | movie)`；第一次 ≥80% 后，偏好设为该题材，后续用 `P(pct | preference, previous_feedback, movie)`。
- 历史画像：评估时从验证/测试画像历史里取一个用户的最终主类型作为偏好，第一步就带上。
- 每步抽一个 0–100 的整数，奖励 = 整数 / 100；`<20` 记为 `low`，`20–79` 记为 `medium`，`>=80` 记为 `completed`。
- 已推荐的影片从候选池移除；某题材的影片用完后该动作被 mask 掉。

### 4.5 解释边界

上一观看日的表现可能反映用户自身差异。反馈与下一步的相关性不能证明因果关系。

## 5. Q-learning

### 5.1 更新公式

```
Q(s, a) ← Q(s, a) + α [ r + γ · max_{a' ∈ A(s')} Q(s', a') − Q(s, a) ]
```

终止步（第 5 步）没有 `max`，目标就是 `r`。`A(s')` 只包含「还有未推荐影片」的题材，避免选到空动作。

### 5.2 训练设置

| 超参数 | 值 | 说明 |
|---|---|---|
| 回合数 | 50,000 | 每回合 5 步 |
| α | 0.15 | 学习率 |
| γ | 0.90 | 折扣因子 |
| ε | 0.30 → 0.01 | 几何衰减 |
| 冷启动回合比例 | 0.50 | 其余回合从训练用户画像分布采样偏好 |
| 状态编码 | `(step, pref, prev, fb)` | 形状 `(6, 8, 8, 4, 7)` |
| 初始化 | 全 0 | 未访问动作 Q=0 |
| 随机种子 | 7（主表）；7/17/27（种子扫描） | 保存在产物里 |

训练时 ε-greedy 探索；评估时 ε=0，按 Q 值取最大，并列取动作顺序靠前的题材。

### 5.3 状态空间

`6 × 8 × 8 × 4 = 1,536` 个状态，每个状态 7 个动作。实际训练访问到652 个非零状态（种子 7），Q 表 JSON 约 100 KB，适合直接放进仓库。

## 6. 仿真评估

主种子 7 的五步累计奖励在冷启动、验证画像、测试画像中分别为 3.476、3.614、3.616，较热门题材高 6.86%、11.88%、11.61%。三组都低于训练达标率排序和读取仿真条件期望的即时贪心。

每个训练种子运行 50,000 回合，按预定顺序发布种子 7 的 Q 表，另用 17、27 检查波动。每个场景评估 5,000 回合，共享初始画像和逐回合环境随机数。验证与测试画像按用户提取主类型，分别从 12,226 和 14,713 个画像中固定种子洗牌取样。评估奖励始终由训练集拟合的仿真器产生。各策略按相同的题材内顺序取片。

训练达标率基线比较各题材首个剩余影片的训练达标率。热门基线按题材总观看量选择，随机基线均匀抽题材。即时贪心直接使用仿真器的条件期望和剩余候选。

| 场景 | Q-learning | 训练达标率 | 热门题材 | 即时贪心 | 随机 | Q 三种子均值 ± 标准差 |
|---|---:|---:|---:|---:|---:|---:|
| 冷启动 | 3.476 | 3.671 | 3.253 | 3.825 | 3.443 | 3.510 ± 0.034 |
| 验证画像 | 3.614 | 3.634 | 3.230 | 3.808 | 3.526 | 3.621 ± 0.009 |
| 测试画像 | 3.616 | 3.630 | 3.239 | 3.815 | 3.541 | 3.624 ± 0.010 |

下表给出主种子逐回合配对差值与 95% 置信区间。区间只反映给定训练结果和仿真器的评估波动。

| 场景 | Q 减热门 | Q 减训练达标率 | Q 减即时贪心 | Q 减随机 |
|---|---:|---:|---:|---:|
| 冷启动 | +0.223 [0.213, 0.233] | -0.195 [-0.204, -0.187] | -0.350 [-0.358, -0.341] | +0.033 [0.024, 0.042] |
| 验证画像 | +0.384 [0.372, 0.396] | -0.020 [-0.028, -0.011] | -0.194 [-0.202, -0.186] | +0.088 [0.079, 0.097] |
| 测试画像 | +0.376 [0.364, 0.388] | -0.014 [-0.023, -0.006] | -0.199 [-0.208, -0.191] | +0.074 [0.065, 0.084] |

### 固定环境对照

种子 7，每组重新训练 50,000 回合，使用同一完整仿真器、初始画像和评估随机数。仅改变策略可见信息或折扣因子，统一报告未折扣的五步奖励和。

| 场景 | γ=0 | γ=0.5 | γ=0.9 | γ=1 | γ=0.9 屏蔽上一反馈 |
|---|---:|---:|---:|---:|---:|
| 冷启动 | 3.525 | 3.622 | 3.476 | 3.476 | 3.422 |
| 验证画像 | 3.638 | 3.670 | 3.614 | 3.596 | 3.592 |

屏蔽时只合并 Q 表的反馈索引，保留模拟器反馈和偏好更新。在 γ=0.9 下，保留显式反馈带来的配对差值为冷启动 +0.0541 [0.0474, 0.0608]、验证画像 +0.0222 [0.0132, 0.0313]。偏好仍可能间接携带反馈信息。

γ=0.5 在这次扫描中均值最高，γ=0.9 低于 γ=0。单个训练种子的结果不足以确定最佳折扣或证明长期规划普遍更优。保留预先设定的 γ=0.9 主模型。

[消融明细](artifacts/ablation.json) 中的 environment_without_feedback 另外改变了模拟器分布，仅用于环境敏感性分析。

[主实验明细](artifacts/metrics.json) · [策略对比图](artifacts/evaluation.png) · [训练曲线](artifacts/training_curve.png)

## 7. 如何运行

```bash
# 1. 安装依赖（仓库根目录）
python -m pip install -r reinforcement/requirements.txt

# 2. 训练 + 评估 + 写产物（1 个种子，约 1–2 分钟）
python -m reinforcement.train

# 3. 发布用：3 个训练种子 + 5,000 次评估（约 3–6 分钟，视机器而定）
python -m reinforcement.train --train-seeds 7,17,27 --eval-episodes 5000

# 4. 单元测试
python -m reinforcement.ablation
python -m unittest discover -s reinforcement/tests -v

# 5. 生成静态 demo 轨迹（42–61 共 20 组种子）
python -m reinforcement.export_demo --seeds 42-61

# 6. 快速冒烟（3,000 回合、300 次评估，写到 artifacts_quick）
python -m reinforcement.train --quick
```

Windows 下如果 PowerShell 把中文输出显示成乱码，先执行：

```powershell
$env:PYTHONIOENCODING='utf-8'
[Console]::OutputEncoding=[System.Text.Encoding]::UTF8
```

产物在 `reinforcement/artifacts/`：

| 文件 | 内容 |
|---|---|
| `genre_catalog.json` | 7 个题材 + 40 部影片的主类型、达标率、观看量；后端种子数据的来源 |
| `environment.npz` | 三张直方图（压缩） |
| `environment.json` | 环境版本、指纹、收缩参数、逐影片统计、画像分布 |
| `q_table.json` | Q 表（约 100 KB）、训练配置、种子 |
| `metrics.json` | 主结果、配对差值、种子扫描 |
| `reward_curve.csv` | 训练奖励曲线（500 点抽样） |
| `training_curve.png` / `evaluation.png` | 报告/PPT 可直接用的图 |
| `example_trace_new.json` / `example_trace_history.json` | 种子 42 的 API 返回样例 |
| `demo_traces.js` / `demo_traces.json` | 静态 demo 的预计算轨迹（20 组种子 × 8 种画像 × 3 条策略） |
| `manifest.json` | 所有产物的 SHA-256 和字节数 |

## 8. 和队友的接口

### 8.1 后端调用

```python
from reinforcement.service import simulate_experiment

payload = simulate_experiment(
    seed=42,
    steps=5,
    profile="new",                 # or "history"
    preferred_genre_ids=None,      # 从 visitor_preferences 读到的显式偏好，可传 list
)
```

返回对象已经符合 `backend/openapi.yaml` 的 `SimulationResult`：

```json
{
  "seed": 42,
  "steps": 5,
  "source": "q_table",
  "model_version": "qtable-v2",
  "environment_version": "kion-session-v2",
  "preferred_genre_ids": [],
  "traces": [
    {"strategy": "q_policy", "total_reward": 4.10, "rounds": [...]},
    {"strategy": "popularity", "total_reward": 4.02, "rounds": [...]},
    {"strategy": "greedy", "total_reward": 4.21, "rounds": [...]}
  ]
}
```

每个 `round`：

```json
{
  "step": 1,
  "state": {"preferred_genre_id": null, "previous_genre_id": null, "previous_feedback": "start"},
  "genre_id": "action",
  "item_id": 5754,
  "watched_pct": 100.0,
  "reward": 1.0
}
```

### 8.2 约定

- `seed` 范围 `0..4294967295`，`steps` 范围 `1..5`，越界由后端映射成 `422`。
- 同一个 `seed + profile + preferred_genre_ids` 的返回可复现；`steps=1` 的轨迹是 `steps=5` 的前缀，这一点有单元测试。
- `profile="new"` 且没有显式偏好时，`preferred_genre_ids=[]`，Q 状态偏好为空。
- `profile="history"` 且后端没有传显式偏好时，服务用 `environment.json` 里的 `default_history_preferred_genre_id`（当前是 `action`）。后端也可以直接传 `["action"]`，效果一样。
- 传多个偏好时，Q 状态只取第一个作为 `preferred_genre_id`；返回值会原样保留完整列表，供前端展示。
- 如果 `q_table.json` 不存在，服务自动退化为 `source="rule_preview"`、`strategy="rule_preview"`，`model_version=null`，符合后端 README 的降级约定。
- `watched_pct` 四舍五入 2 位，`reward` 4 位，`total_reward` 4 位。

### 8.3 题材 ID 必须对齐

`genre_catalog.json` 是题材契约：

- `genre_id`：`action` / `adventure` / `animation` / `comedy` / `drama` / `sci-fi` / `thriller`
- `label_zh`：动作 / 冒险 / 动画 / 喜剧 / 剧情 / 科幻 / 惊悚
- 每部影片的主类型来自 `movies.json` 的 `audit_primary_genre_en`
- 后端建 `genres` / `movie_genres` 时，把 `position=0` 设成这里的主类型

注意：`frontend/demo.html` 里每部影片还有一个编辑用的 `genre` 字段，它和 `audit_primary_genre_en` 在 15 部影片上不一致（例如《魔兽》demo 显示「奇幻」，审计主类型是「冒险」）。如果后端/前端决定改用 demo 的编辑类型，必须重新生成 `genre_catalog.json` 并重训 Q 表，否则 `genre_id` 对不上。建议以 `genre_catalog.json` 为准，前端展示 `genres[0].label_zh`。

### 8.4 后端启动方式

后端如果从 `backend/` 启动，需要把仓库根目录加入 `sys.path`，例如：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
```

或者设置 `PYTHONPATH=<repo-root>`。服务第一次调用会缓存产物，之后不再读盘；重训后需要重启进程或调用 `reinforcement.service.clear_cache()`。

### 8.5 静态演示

两个页面共享 artifacts/demo_traces.js。详细步骤见[前端集成说明](前端集成说明.md)。

## 9. 文件说明

| 文件 | 作用 |
|---|---|
| `config.py` | 题材映射、版本号、默认超参数、路径 |
| `catalog.py` | 读取/校验 40 部影片，生成 `genre_catalog.json` |
| `data.py` | 从训练集估计偏好/反馈/三张直方图，保存/加载环境 |
| `environment.py` | `SessionEnv`：5 步会话、奖励采样、状态转移 |
| `q_learning.py` | Q 表、训练循环、保存/加载、状态编码 |
| `evaluation.py` | Q/热门/贪心/随机策略、评估协议、配对 CI |
| `train.py` | 端到端 CLI：训练、评估、写产物、画图 |
| `export_demo.py` | 生成静态 demo 的预计算轨迹 `demo_traces.js` |
| `demo_qlearning.html` | 独立 Q-learning 演示页，双击可打开 |
| `前端集成说明.md` | 主 demo 的接入步骤和代码片段 |
| `答辩学习指南.md` | 从数据到三套模型的学习/答辩路线、数字卡、陷阱题 |
| `service.py` | FastAPI 调用的 `simulate_experiment` |
| `ablation.py` | 反馈特征、折扣因子和环境敏感性实验 |
| `tests/` | 单元测试 + API 契约测试 |

## 10. 已知限制与答辩要点

1. **这是仿真器上的评估，不是线上 A/B。** 反馈分布来自 KION 训练集的聚合日志；推荐动作和观看结果之间的因果关系无法从公开日志中识别，存在曝光/选择偏差。报告里要写「结果描述策略在该仿真环境中的表现」，不要写成「线上 CTR 提升 X%」。
2. **状态是压缩的。** Q 表不知道「具体哪些影片已经推荐过」，只知道步数、偏好、上一题材、上一反馈；贪心基线知道完整剩余集合，所以 Q 低于贪心是合理的。若要缩小差距，可以把每个题材的已推荐数量加入状态，但状态空间会从约 1.5k 增到数十万，当前数据量下不划算。
3. **偏好只取一个主类型。** 用户可能同时喜欢多个类型；当前实现按「最主要的一个」处理，和 7 个动作的表格规模匹配。
4. **上一反馈的因果性。** 数据里的「上次达标 → 下次更容易达标」可能部分是用户个体差异，不完全是会话惯性；我们在仿真器里把它当作状态转移，报告中应说明这是建模假设。
5. **同一天顺序未知。** 偏好和上一反馈都只用严格更早日期的记录，避免伪造顺序。
6. **探索只在离线训练。** 线上演示用 ε=0 的贪心 Q 表；如果要做在线学习，需要额外的曝光日志和安全的探索策略。
7. **题材映射是团队契约。** 见 8.3；这是最容易和队友对不上的地方，联调前先确认。
