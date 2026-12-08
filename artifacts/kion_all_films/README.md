# 映序完整电影片库

范围为现有全电影模型使用的 KION 片库：11,713 部有有效观看记录的电影、4,136,700 条观看记录。影片和观看记录均使用 KION 的 `item_id` 对齐。

| 路径 | 用途 |
| --- | --- |
| `movies.json` | 原始模型片库，保留训练指纹。模型加载时传这个文件。 |
| `movies_with_posters.json` | 本地展示片库。保留原字段，增加海报文件、来源、匹配依据和文件校验值。 |
| `posters/` | 本地海报缩略图。`poster_path` 相对于本目录。 |
| `poster_coverage.json` | 按影片和观看记录统计海报覆盖，并列出缺失原因。 |
| `watch_all.parquet/` | 完整电影观看表，可整目录读取。 |
| `splits/` | 训练、验证、测试，以及按各自评分窗口冻结的观看历史。 |
| `split_counts.json` | 时间切分、行数以及模型片库和 KION 原始压缩包的 SHA-256。 |
| `sources/` | 可复现的 KION 原始 ZIP、俄文片名，以及用于匹配海报的 TMDB 快照和 IMDb 标题别名。 |

`poster_status=local_poster` 对应已下载、解码并核对尺寸的真实海报。其他状态指向本地“暂无海报”图，其中包括未匹配、同名歧义、来源无海报和下载失败。原 40 部继续用已单独核验的海报。新增映射按原片名、年份、IMDb 别名和简介信息自动匹配，未逐部人工审核。部分热门片另外按导演、角色和剧情核对，依据见 `poster_overrides.json`。

原始观看数据来自 [KION](https://github.com/irsafilo/KION_DATASET)。海报来自 [TMDB](https://www.themoviedb.org/)，仅作本地展示素材。This product uses the TMDB API but is not endorsed or certified by TMDB.

使用当前项目 Python 环境重新构建海报索引和缓存。在仓库根目录执行：

```bash
python -B artifacts/kion_all_films/prepare_posters.py
```

现有且能正常解码的海报会复用。下载状态会记录到片库中，可通过重新运行重试失败项。
