import hashlib,json,sys
from pathlib import Path
o=Path(sys.argv[1])
j=lambda p:json.loads((o/p).read_text())
g=j('guardrail_metrics.json')
c=j('classification_metrics.json')
demo=j('ranking_metrics.json')['cases']['demo40']
rk=j('production-proxy/ranking_metrics.json')['cases']['full_ui_eight_tags']
sh=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ms={'auc':'ROC-AUC ↑','pr_auc':'PR-AUC（AP）↑','log_loss':'Log Loss ↓','brier':'Brier ↓',
    'accuracy':'准确率 ↑','precision':'正例 Precision ↑','recall':'正例 Recall ↑','f1':'F1 ↑'}
def fmt(k,x): return f'{x:.2%}' if k in ('accuracy','precision','recall','f1') else f'{x:.4f}'
lines=['# 映序电影推荐：冷启动与完看模型优化','',
       '2026-12-08（北京时间）｜本地离线实验｜未替换原系统','',
       '## 结论','',
       '新用户选择标签后，用历史学到的标签条件信号重排。完看分类只在有历史、且影片在训练中出现过时启用增强模型，冷用户和新片沿用原逻辑回归。在三批记录上，带保底的总体八项分类点估计均优于原基线；全目录标签代理 Recall、Hit 和 NDCG 在两批均提高。保底分组刻意保持不变，不宣称所有分组全面超过基线。','',
       '## 数据与选择协议','',
       '- KION 已发生观看中，观看比例 ≥80% 为正例。全量实验候选数为 11,713 部。没有曝光日志；未观看不是已知负例。',
       '- 完看分类的训练源为 1,975,860 条；前 21 天只构建历史，实际拟合 1,799,639 条、163 维。每个 14 天训练块只读取块前历史。加入多标签偏好、7/28 天热度与达标率、21 天用户偏好、TF-IDF→24 维简介及正负历史相似度。比较两个 sklearn 直方图梯度提升树模型；验证集按用户分成 29,020 条校准、60,206 条选型。选中最大 47 叶、135 轮、无基线混合、阈值 0.46。',
       '- 标签排序从四段训练时间窗的更早达标观看提取一到两个代理标签，再学习后续影片的标签条件完看人气和达标率；用全局信号平滑，保留原先的题材优先覆盖。40 片和全库分别训练，验证集选参数。全库主结果使用实际网页片库和首次引导的八个选项。',
       '- 原 106,518 条测试已在旧项目用过，仅作可比性。第二批 68,447 条是验证分带用户此前未用于选型的后期记录。看到单树的冷分组退化后，加入保底，不再拟合；用另一批 100,475 条此前未用的后期结果验证。第三批来自训练分带，用户身份可能重叠，因此只是时间外验证，不是新用户或外部验证。','',
       '## 完看分类','']
for key,title in [('original_test','原测试集'),('late_temporal_check','后期验证分带'),('fresh_late_train_band','新增后期训练分带')]:
    v=g['cohorts'][key]; r=v['slices']['overall']
    lines.extend([f'### {title}（{r["baseline"]["rows"]:,} 条）','',
         '| 指标 | 原模型 0.50 | 分流候选（0.46 / 0.50） | 分流候选固定 0.50 |','| --- | ---: | ---: | ---: |'])
    for k,name in ms.items():
        lines.append(f'| {name} | {fmt(k,r["baseline"][k])} | {fmt(k,r["challenger"][k])} | {fmt(k,r["fixed_threshold"][k])} |')
    lines.extend(['',f'本队列 {v["uses_challenger"]:,} 条走候选，其余走原概率和原阈值。',''])
orig=c['tests']['original_test']
lines.extend(['单用新树模型的原测试 ROC-AUC：无历史用户 '
       +f"{orig['baseline']['without_history']['auc']:.4f} → {orig['challenger']['without_history']['auc']:.4f}"
       +'；训练未见影片 '
       +f"{orig['baseline']['new_item']['auc']:.4f} → {orig['challenger']['new_item']['auc']:.4f}"
       +'。因此不能整体换掉基线。固定阈值列用来区分模型分数改善与阈值收益。','',
       '## 标签冷启动：排序代理评测','',
       '| 候选目录／队列 | 用户 | Recall | Hit | NDCG | Recall 配对 95% 区间（百分点） |',
       '| --- | ---: | ---: | ---: | ---: | ---: |'])
for name,r in [('全库原测试 @6',rk['original_test@6']),('全库后期 @6',rk['late_temporal_check@6']),
                 ('全库原测试 @10',rk['original_test@10']),('全库后期 @10',rk['late_temporal_check@10']),
                 ('全库原测试 @20',rk['original_test@20']),('全库后期 @20',rk['late_temporal_check@20']),
                 ('40 片原测试 @6',demo['original_test@6']),('40 片后期 @6',demo['late_temporal_check@6'])]:
    a,b=r['baseline'],r['challenger']; lo,hi=r['paired_user_intervals']['recall']
    lines.append(f'| {name} | {r["users"]:,} | {a["recall"]:.2%} → {b["recall"]:.2%} | {a["hit"]:.2%} → {b["hit"]:.2%} | {a["ndcg"]:.4f} → {b["ndcg"]:.4f} | [{100*lo:+.2f}, {100*hi:+.2f}] |')
lines += ['', '分母为能够推导标签、且有后续已观测达标新片的用户。全库评测把先前看过的电影同时从双方候选剔除。对评测中的一或两个标签，首屏匹配和题材覆盖仍为 100%。全库 Top 6 的目录覆盖不足 1%；40 片原测试的排名差异区间跨零。代理标签不是真实勾选，片库的历史可用性也不完全可知。区间是逐指标用户 bootstrap，未校正多重比较，不能外推到真实点击、完看或满意度。','',
          '## 复现与交付','',
          '- 在 Finder 打开项目 artifacts/recsys-night-20261208/demo.html，顶部可切换原排序和候选。只改新用户选标签后的排序；无标签、历史画像、Q-learning 预览和完看概率展示均不变。255 组样例标签、全库五画像及基线切换通过 Node 回归。',
          '- 完看模型：classifier.joblib；锁定参数：classifier_frozen.json、guardrail_frozen.json；推理：predict_guarded.py。示例（项目根目录）：','',
          '    PYTHONPATH=. /opt/anaconda3/bin/python artifacts/recsys-night-20261208/predict_guarded.py artifacts/recsys-night-20261208 --items 1 4495','',
          '- 逐组结果：guardrail_metrics.json、classification_metrics.json、ranking_metrics.json（40 片）、production-proxy/ranking_metrics.json（全库）。evaluate_locked.py 可从权重重放，不需要重新拟合。','',
          '- 建议在课程答辩展示候选与原方案的离线对照。真实上线前先记录可用片库、用户勾选、曝光以及下游观看，再验证在线收益。没有替换、提交、推送或部署原项目。','',
          '## 基线指纹（前后一致）','']
for name,path,expected in [('原分类权重','artifacts/logistic-all-films-calibrated/model.joblib','212700094bf3ef8a6f1e74f52d0857f990fb4c924c9b1e9d8ccc3f31ba66789b'),
 ('原网页','frontend/demo.html','92c105e2de756a6f0a4a126ff32a719e9142e931d6fe125f0f10cb9385022b1d'),
 ('原全库网页数据','artifacts/kion_all_films/web_catalog.js','7c3e54eaf5d2205aff01655f6f442421717ec1e16b7ed282a19b56d1e9893902')]:
    assert sh(path)==expected
    lines.append(f'- {name}：{expected}')
(o/'映序_冷启动与完看模型优化报告.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[17:33]))
