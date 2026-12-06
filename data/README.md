# 映序电影推荐 · KION 数据准备

当前片单保留首版 23 部电影，并新增 17 部，合计 40 部。海报来自 TMDB，标题、英文简介和观看记录来自 KION。`synopsis_zh` 是依据已核验内容编写的简短中文介绍。影片关联通过原名、年份、TMDB 和 IMDb 标识核验。一部简介证据不足的候选《Love》（2015）排除在这份片单之外。

| 文件 | 内容 |
|---|---|
| `data/movies.json` | 40 部电影的固定映射，含 KION `item_id`、TMDB `tmdb_id`、IMDb `imdb_id`、中英文简介及海报来源和 SHA-256 |
| `data/posters/` | 40 张本地竖版 JPEG，文件名为 KION `item_id`。`poster_path` 相对 `data/` |
| `data/watch_all.parquet/` | 40 部电影的全部 172,989 条有效 KION 观看记录，按原表顺序保存为两个 Parquet 分片 |
| `data/splits/{train,validation,test}.parquet` | 严格按用户归属和时间条件选取的监督子集 |
| `data/splits/{validation,test}_history.parquet` | 对应用户组在评估窗口前的画像历史，和评分样本独立 |
| `data/split_counts.json` | 每组正负例、日期、覆盖影片、交叉计数和片单哈希 |
| `data/source_manifest.json` | 来源链接、输入压缩包指纹和片单排除项 |
| `prepare_watch_data.py` | 从固定 KION 压缩包和片单重建观看表及切分 |

观看表保留 KION 的匿名 `user_id` 和 `item_id`，`last_watch_dt` 为日期，`total_dur` 为累计观看秒数，`watched_pct` 为累计观看比例百分值。`watch_ge_80` 等于 `watched_pct >= 80`。每个用户和电影组合在原包里只有一条聚合记录。三组都是已记录观看的监督样本；对未观测的用户—电影组合保持缺失。公开日志没有个人点赞或收藏标签。

片单扩充沿用首版的用户分桶和日期窗口。对字符串 `kion-movie-pilot-v1:<user_id>` 计算 SHA-256，取前 8 字节按大端无符号整数解释，再对 100 取余。0–69 分到训练用户组，70–84 分到验证用户组，85–99 分到测试用户组。每组再取自己的日期窗口，样本行比例随观看时间分布变化。

| 集合 | 日期（含首尾） | 观看记录 | 独立用户 | 达标／未达标 |
|---|---|---:|---:|---:|
| 训练 | 2021-03-13 至 2021-07-22 | 83,622 | 57,338 | 41,915／41,707 |
| 验证 | 2021-07-23 至 2021-08-06 | 4,271 | 3,331 | 1,455／2,816 |
| 测试 | 2021-08-07 至 2021-08-22 | 3,885 | 3,132 | 1,525／2,360 |

三组共 91,778 条，三组用户两两无交集，各覆盖 40 部电影。余下 81,211 条仍在全量表。其中 17,672 条和 22,067 条分别导出为验证画像历史和测试画像历史，供对应用户的评估时初始化；其余 41,472 条只留在全量表。画像历史用于推断时，应按当前分组及用户关联；有评分样本的验证、测试用户中，分别有 789 名和 844 名能关联到更早历史。监督训练只读 `train.parquet`，评估时只按对应的验证或测试表计分。

完整观看表可通过 `pandas.read_parquet("data/watch_all.parquet")` 读取整个目录。复现需要 Python、pandas、PyArrow 及 [KION 官方 data_en.zip](https://github.com/irsafilo/KION_DATASET/blob/main/data_en.zip)。在仓库根目录运行，第二个参数是已有 `movies.json` 的数据目录。

```bash
python prepare_watch_data.py /path/to/data_en.zip data
```

电影海报来源见每条记录的 `tmdb_page_url` 和 `poster_url`。新增影片按 KION 原片名、年份和剧情与 TMDB 资料核对，用 MovieLens 链接交叉检查 TMDB 和 IMDb ID。海报路径取自 [TMDB 资料快照](https://huggingface.co/datasets/ada-datadruids/full_tmdb_movies_dataset)，图片从 TMDB 下载并核对格式、尺寸和 SHA-256。前端的 HTML 原型使用这份固定片单和真实观看统计。模型训练和正式前后端接入见[项目 README](../README.md)。
