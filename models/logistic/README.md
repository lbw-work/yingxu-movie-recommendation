# 监督学习 · 逻辑回归

预测在已有观看记录的口径下，累计观看比例达到 80% 的概率。训练同时比较训练集影片历史达标率、只用影片属性的逻辑回归，以及加入用户历史的逻辑回归。按验证集 Log Loss 选择参数和交付版本，两个版本均在测试集评分。

当前清理后仅保留最新增强方案及其运行依赖：`artifacts/recsys-night-20261208/` 是最佳训练组合，`artifacts/logistic-all-films-calibrated/` 是其中冷用户、新影片的回退模型。旧 40 片和未校准全库的独立产物已移除；下方训练命令是从数据重新训练的配方，不代表这些旧产物仍在本地。完整文件及指纹见 `artifacts/current_best.json`。

使用最佳组合推理，在仓库根目录执行：

```bash
PYTHONPATH=. python artifacts/recsys-night-20261208/predict_guarded.py \
  artifacts/recsys-night-20261208 --items 1 4495
```

无历史或训练未见影片返回回退分数；有历史且训练见过的影片使用增强模型。可通过 `--history` 传入严格早于 `--as-of` 的观看记录。

## 训练与检查

在仓库根目录执行：

```bash
python -m pip install -r models/logistic/requirements.txt
python -m unittest models.logistic.test_features
python -m models.logistic.train --data-dir data --output-dir artifacts/logistic
python -m models.logistic.predict --artifact artifacts/logistic/model.joblib
```

重新训练时选择新的 `--output-dir`。当前目录使用仓库里的固定切分。训练样本的影片和用户统计只看严格早于该样本的日期。验证和测试的影片统计固定来自训练集，用户画像分别来自对应的 `_history.parquet`。主类型来自影片表的 `audit_primary_genre_en`。影片达标率特征使用 20 条先验样本向 50% 平滑。作为对照的历史达标率和对外返回的历史达标率均为训练集实测比例。

### KION 全电影数据

全电影版保存在 `artifacts/kion_all_films/`，包含 11,713 部 KION 标记为电影且有有效观看日志的条目，共 4,136,700 条记录。训练、验证和测试分别为 1,975,860、89,226 和 106,518 条。切分沿用首版的用户分桶与日期窗口，各组保留实际观测到的影片。主类型取自 KION 题材列表的首项，缺失的年份由训练管道填充。目录里的 `split_counts.json` 记录覆盖、过滤和切分统计。

从 KION 官方英文压缩包重建数据，并用独立目录训练：

```bash
python prepare_watch_data.py /path/to/data_en.zip artifacts/kion_all_films --all-films
python -m models.logistic.train --data-dir artifacts/kion_all_films --output-dir artifacts/logistic-all-films
```

已生成数据时可直接运行第二条命令。仓库的 `data/` 用于 40 部展示片单和原始对照实验。全电影模型加载时用全电影版 `movies.json` 校验指纹。只给展示片单打分时，向 `rank_movies` 传入这 40 部的 `item_id`。

| 产物 | 用途 |
| --- | --- |
| `model.joblib` | 选中的完整 sklearn 管道、片单和训练集统计。由后端在启动时加载。 |
| `metrics.json` | 参数选择记录、三个方法的独立评分、按有无历史拆分的指标和校准数据点。 |
| `metadata.json` | 模型版本、特征顺序、片单指纹、训练截止日、样本量和依赖版本。 |

## 推理交付

后端从可信本地目录加载模型，并用当前片单核对指纹。候选筛选、偏好、生效会话及影片卡片由后端按 [API 契约](../../backend/openapi.yaml) 处理。登录会话的真实观看历史或固定演示画像可以通过 `history` 传入，每行包含 `item_id`、`last_watch_dt` 和 0–100 的 `watched_pct`。空历史使用 `history=[]`，当日及未来日期的历史由模型入口过滤。

```python
from models.logistic.predict import load_model, rank_movies

model = load_model("artifacts/logistic-all-films-calibrated/model.joblib",
                   catalog_path="artifacts/kion_all_films/movies.json")
result = rank_movies(model, [2320, 2301], history=[])
```

结果包含 `model_version` 和已排序的 `items`。每个候选项提供 `item_id`、`completion_probability`、`historical_completion_rate` 与 `watch_count`。概率和历史达标率均为 0–1。同分时按训练集观看量降序，再按 `item_id` 升序。将对应影片卡片合并后，后端即可组装 `GET /api/v1/recommendations` 的响应。

## 2026-12-07 概率校准与审计

原全电影模型有区分能力，但概率系统性偏高：训练正例率为 45.16%，验证为 31.01%，测试为 30.53%；测试平均预测概率为 44.36%。这与按日期切分后的目标分布变化一致，不能把原模型输出直接当作可靠的“完看概率”。

保持原逻辑回归不变，仅在验证集上拟合 `sigmoid(a * logit(p) + b)`，得到 `a=0.808965`、`b=-0.675537`。正斜率保留原排序。新产物独立保存在 `artifacts/logistic-all-films-calibrated/`，原产物不覆盖；`predict.py` 自动识别可选校准器，同时兼容原模型。复现命令：

```bash
python -m unittest models.logistic.test_features models.logistic.test_calibration
python -m models.logistic.calibrate \
  --artifact artifacts/logistic-all-films/model.joblib \
  --data-dir artifacts/kion_all_films \
  --output-dir artifacts/logistic-all-films-calibrated \
  --display-catalog data/movies.json
```

旧未校准产物已清理；如需重走训练与校准流程，先按上文全电影训练命令重建输入。若产物目录已存在，请换一个新的 `--output-dir`。参数拟合仅使用 89,226 条验证记录；下面是 106,518 条测试记录的复算，准确率阈值均固定为 0.5。常数基线始终输出验证集正例率 31.01%，未使用测试正例率拟合。

| 方法 | AUC | Log Loss ↓ | Brier ↓ | 准确率 |
| --- | ---: | ---: | ---: | ---: |
| 验证正例率常数基线 | 0.5000 | 0.61531 | 0.21210 | 69.47% |
| 原全电影逻辑回归 | 0.6784 | 0.61584 | 0.21426 | 65.17% |
| 验证集校准后 | 0.6784 | 0.57175 | 0.19434 | 70.68% |

校准后平均预测概率为 30.59%，接近实际 30.53%。40 部展示片的同一批 3,885 条测试记录上，Log Loss 从 0.65512 降到 0.64854，准确率从 62.55% 到 63.14%，AUC 保持 0.6394。40 部中仍无历史的 1,370 条记录 AUC 只有 0.5099；校准不能补上冷启动个性化能力，首页仍需显式题材与热门策略。

新 `metrics.json` 中 `test.with_history` 表示校准后的所选模型，`test.uncalibrated` 保留原模型结果；`test.constant_validation_rate` 和 `test.historical_rate` 是基线。各方法均包含整体、有历史、无历史指标和校准点，`display_catalog` 另给出 40 部展示片子集结果。`metadata.json.calibration` 记录来源、拟合样本数和参数。

验证集已用于原模型参数选择，本次又用于校准，因此它的校准后指标只是拟合诊断；测试标签没有参与校准拟合，但该测试集此前已经审阅，本次属于对既有模型的审计后修正，后续换算法应使用新的锁定评估集。标签是已观看用户—影片对的**累计观看比例达到 80%**，不等于单次播放完成、推荐点击率或收藏率；现有表也没有推荐曝光与未点击候选。分类 AUC、准确率及本次校准均不能证明 Top 6 推荐带来了真实用户收益。
