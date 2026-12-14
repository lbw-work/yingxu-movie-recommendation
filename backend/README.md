# 后端服务与 API

基于 FastAPI + SQLite 的同源单服务实现，面向 **11,713 部 KION 全片库** 提供 REST API、静态前端页面与本地海报资源。

- 接口契约：[openapi.yaml](openapi.yaml)
- 数据库表结构：[schema.sql](schema.sql)
- 服务入口：[app/main.py](app/main.py)
- 自动化测试：[tests/test_api.py](tests/test_api.py)

## 快速启动

在仓库根目录执行：

```bash
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

启动后访问：
- 正式前后端联调应用：`http://127.0.0.1:8000/`
- 交互式 OpenAPI 文档：`http://127.0.0.1:8000/docs`

首次启动会自动初始化 `artifacts/app.sqlite3`（幂等导入 11,713 部影片、22 个题材、中英文简介、海报路径与训练集热度统计），重复启动会更新影片信息并保留已有访客收藏、偏好与浏览记录。

## 目录结构

```text
backend/
├── app/
│   ├── config.py          # 路径、Cookie 与服务配置
│   ├── db.py              # SQLite 连接管理（外键强制开启）与全片库幂等导入
│   ├── catalog_loader.py  # 加载全片库、中文简介、预计算逻辑回归分数、八标签排序器及可选聚类产物
│   ├── recommender.py     # 个性化推荐（多样性混排）、相似召回与多步 Q-learning 仿真引擎
│   ├── schemas.py         # Pydantic 响应模型与统一错误结构
│   ├── security.py        # 匿名会话 Cookie（SHA-256 哈希入库）与写请求同源校验
│   └── main.py            # FastAPI 应用入口、/api/v1 路由与前端/海报静态挂载
├── tests/
│   └── test_api.py        # 全链路自动化测试
├── openapi.yaml
├── schema.sql
└── requirements.txt
```

## 接口与状态约定

- 公共前缀：`/api/v1`，JSON 使用 `snake_case`，服务端生成 ISO 8601 UTC 时间。
- 匿名会话：`POST /api/v1/session` 下发 `HttpOnly`、`SameSite=Lax` 的 `yingxu_session` Cookie，数据库仅存令牌 SHA-256 哈希；可导出匿名 `visitor_id` 与令牌分离。
- 多画像隔离：支持 `new` 与 5 位 KION 历史演示画像（`history-scifi`、`history-animation`、`history-action`、`history-comedy`、`history-drama`，并兼容 `history` 别名）。偏好、收藏、收藏事件和浏览历史均按 `(visitor_id, profile)` 严格隔离。
- 事务写入：
  - `PUT / DELETE /api/v1/favorites/{item_id}` 在同一事务内更新 `favorites` 并仅在状态实际变化时追加 `favorite_events`，重复提交返回 `204` 且不产生重复事件。
  - `PUT /api/v1/preferences` 在同一事务内校验全部 `genre_id` 后整体替换当前画像偏好。
- 降级与来源透明：
  - 完看排序优先使用全片库校准逻辑回归（`source=logistic`），新用户选标签自动启用已评估的八标签冷启动排序器（`full_ui_eight_tags_tag_model.npz`），缺失模型产物时自动回退 `source=popularity`。
  - 相似影片优先读取 `models/clustering/results.json`（校验 `catalog_sha256` 后返回 `source=kmeans_cosine`），未覆盖影片或缺失产物时自动回退全片库共同题材召回（`source=genre_rule`）。
  - 多步仿真已接入 `reinforcement.service.simulate_experiment` 与训练好的表格 Q-learning 产物（`qtable-v2` / `kion-session-v2`，返回 `source=q_table`、`strategy=q_policy`），同时对照热门基线（`popularity`）与单步贪心基线（`greedy`），支持固定种子复现与严格前缀一致性；缺失产物时自动退化为 `source=rule_preview`。

## 手动记录与动态推荐

在电影详情页选择「标记为已看」，或在「推荐实验 → 推荐效果对比」的电影卡片中选择「记录观看」。已匹配的总片长来自本地 TMDB 数据，按 TMDB 编号保存在 `data/tmdb_runtime_minutes.json`。缺失时可手填，已有值也可修正。

- `PUT /api/v1/watches/{item_id}?profile=new` 接收整数分钟，例如 `{"watched_minutes": 90, "runtime_minutes": 100}`。记录按访客和画像隔离，每部电影取最近保存的累计进度。只浏览详情不算观看。
- `GET /api/v1/recommendations?profile=new&compare=true` 在相同策略和偏好下对照最近一次有效保存前后的片单。实验页展示前 24 部的进出、排名和达到 80% 观看进度的预测概率。手动标记的影片从常规推荐移除，仍可搜到。
- 动态预测使用 `artifacts/logistic-all-films-calibrated/model.joblib`。手动观看进度与原画像按影片编号合并，当天保存即可重算全片库概率。模型权重、训练集统计和离线评估保持不变。缺少动态模型时，保存接口返回 503。

## 运行测试

```bash
pytest backend/tests/test_api.py -v
```
