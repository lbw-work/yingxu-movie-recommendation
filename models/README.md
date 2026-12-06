# 推荐模型

- [logistic](logistic/) 放逻辑回归的特征、训练和评估。按固定切分学习完看标签，使用验证集选参数并在测试集与基线比较。
- [clustering](clustering/) 放 TF-IDF、KMeans 和相似影片召回。用影片英文简介和题材生成内容向量，检查簇内样例并提供相似影片。

输出以 KION `item_id` 关联影片，供后端读取。
