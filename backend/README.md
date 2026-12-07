# 后端设计

首版计划用 FastAPI 提供同源 HTTP API，由一个 SQLite 文件保存线上状态。影片目录从 `data/movies.json` 导入，海报作为本地静态资源提供。训练脚本离线运行，API 读取已发布的模型产物或使用明确标记的基线。当前仓库已有离线 HTML、[API 契约](openapi.yaml)和[数据库 DDL](schema.sql)。

## 接口

公共前缀为 `/api/v1`。接口以 KION `item_id` 标识影片，JSON 使用 snake_case。分页采用 `limit` 和 `offset`，目录与推荐默认返回最多 40 部。时间由服务端生成并以 ISO 8601 UTC 格式保存和返回。

| 方法和路径 | 页面与行为 |
| --- | --- |
| `POST /session` | 页面启动时创建或复用匿名会话，返回可用画像并在需要时设置 Cookie。 |
| `GET /genres` | 提供筛选和偏好所用的题材 ID 与中文名。 |
| `GET /movies` | 发现页查询片单。用 `q` 匹配片名或中文简介，用 `genre_id` 筛选，按热度或年份排序。 |
| `GET /movies/{item_id}` | 返回影片详情、中英文简介、标签、海报地址与 TMDB 链接。 |
| `GET /recommendations` | 首页推荐和逻辑回归实验共用。按画像、搜索词和题材筛选，返回候选影片、来源、完看概率和真实历史统计。 |
| `GET /movies/{item_id}/similar` | 详情页和 KMeans 实验共用。返回相似影片、共同题材、相似度及参照影片的簇 ID。 |
| `GET /preferences`、`PUT /preferences` | 读取或整体替换当前画像的显式题材偏好。传 `{"genre_ids":[]}` 清空选择。 |
| `GET /favorites`、`PUT /favorites/{item_id}`、`DELETE /favorites/{item_id}` | 查询收藏，或把某部影片设为已收藏、未收藏。前端把收藏列表与各页的影片卡片按 `item_id` 对齐。 |
| `GET /favorites/events.csv` | 导出当前会话、当前画像的收藏和取消记录。 |
| `GET /history`、`POST /history` | 查询最近浏览列表。详情页可显式提交 `{"item_id":2320}`，更新最近浏览时间。 |
| `GET /experiments/dataset` | 读取 `data/split_counts.json`，返回片单大小、全量观看记录数和三组样本统计。 |
| `POST /experiments/q-learning` | 接收种子与 1–5 步长度，返回当前策略、热门基线和单步贪心基线的仿真轨迹及累计奖励。 |

### 会话和返回约定

- 目录、题材、相似影片和样本统计可直接读取。个性化接口使用 `yingxu_session` Cookie，前端通过 `?profile=new` 或 `?profile=history` 指定当前画像，默认 `new`。
- 后端生成随机会话令牌，只向浏览器设置 Cookie，数据库存其 SHA-256 哈希。Cookie 使用 `HttpOnly` 和 `SameSite=Lax`，HTTPS 部署时启用 `Secure`。写请求校验同源。可导出的匿名 `visitor_id` 与令牌分开。
- 接口报错格式统一为 `{"code":"movie_not_found","message":"影片不存在"}`。缺少有效会话返回 `401`，影片不存在返回 `404`，参数或题材 ID 无效返回 `422`。已满足目标状态的收藏写入返回 `204`。
- 收藏 CSV 按时间和事件 ID 正序输出，列为 `visitor_id,profile,item_id,event_type,occurred_at`。浏览记录只代表打开了详情页。KION 的历史观看数据和线上收藏、浏览记录各自留在对应的数据集。

### 推荐结果与实验结果

| 模块 | 读取内容 | 输出与基线 |
| --- | --- | --- |
| 完看排序 | 影片属性、训练集影片统计、当前画像的历史特征与显式偏好 | 有逻辑回归产物时返回 `source=logistic` 和 `completion_probability`。缺少产物时用训练集热度排序，返回 `source=popularity` 和空概率。历史达标率始终单独返回。 |
| 相似影片 | 影片主题材、标签及离线生成的 TF-IDF 向量和 KMeans 簇 | 有模型时返回 `source=kmeans_cosine`、簇 ID 和余弦相似度，先检索同簇并排除参照影片。基线返回 `source=genre_rule` 和共同题材，簇 ID 与余弦相似度为空。 |
| 多步仿真 | 训练集拟合的观看分布、初始画像、种子及已训练的 Q 表 | 返回 `source=q_table`，缺少 Q 表时标为 `rule_preview`。每步给出状态、题材、影片、模拟观看比例和奖励。固定输入和版本时，重复请求得到同样轨迹，较短步数是同一轨迹的前缀。 |

实验页用 `source`、`model_version` 和仿真 `environment_version` 标识输出来源。模型产物记录片单指纹，启动时核对片单兼容性。画像 `new` 从空观看历史开始，`history` 使用固定的 KION 匿名演示画像。显式偏好按当前会话的画像读取，仿真反馈只随响应返回。

## SQLite 数据库

首次启动按 [schema.sql](schema.sql) 建表，然后在事务内导入 40 部影片、题材和关联。片单以 `item_id` 为主键，重复导入更新同一条记录并保留已有的收藏关联。数据文件建议放在仓库已忽略的 `artifacts/app.sqlite3`。每个 SQLite 连接都开启外键检查。

| 表 | 主键与存储内容 |
| --- | --- |
| `movies` | `item_id`，保存中英文片名和简介、年份、TMDB 与 IMDb 编号、海报相对路径。 |
| `genres` | `genre_id`，保存规范题材 ID 和中文标签。 |
| `movie_genres` | `(item_id, genre_id)`，相同影片的标签位次唯一。导入时保证 `position=0` 为主类型。 |
| `visitors` | `visitor_id`，保存会话令牌哈希及创建时间。 |
| `visitor_preferences` | `(visitor_id, profile, genre_id)`，保存两种画像各自选中的题材。 |
| `favorites` | `(visitor_id, profile, item_id)`，保存当前收藏状态和收藏时间。 |
| `favorite_events` | `event_id`，追加真实收藏或取消收藏的事件，保留画像、影片和发生时间。 |
| `recent_views` | `(visitor_id, profile, item_id)`，同一影片只保留最近一次打开时间。 |

### 写入规则

1. **收藏。** 在同一个写事务内插入或删除 `favorites`。只有实际改变状态时才追加对应的 `favorite_events`，再一起提交。重复设置同一状态可安全重试。前端按影片串行提交收藏操作。
2. **偏好。** 一次事务内替换当前画像的题材集合。校验每个 `genre_id`，全部通过后提交。
3. **浏览。** 按访客、画像和影片更新最近浏览时间。收藏、偏好、浏览和反馈查询统一带当前会话的 `visitor_id` 与 `profile` 条件。

### 首轮联调

先跑通「初始化会话 → 发现 → 详情 → 收藏 → 刷新 → 导出」，再接偏好和各实验接口。验收时检查重复收藏只生成一次事件，两个画像的收藏与浏览相互隔离，缺模型时返回明确的基线来源，同种子仿真可复现。
