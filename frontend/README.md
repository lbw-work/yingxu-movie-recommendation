# 前端

打开 [demo.html](demo.html) 可离线体验现有交互。海报读取仓库的 `data/posters/`，首页横幅位于 `assets/`，演示统计已内嵌。离线演示的收藏使用浏览器存储，推荐效果使用规则和仿真呈现。

正式前端沿用发现、影片详情、我的片单、推荐实验四个页面。与后端约定影片和推荐响应后，先接片单与收藏，再接真实模型结果。

推荐实验的 Q-learning 从 `../reinforcement/artifacts/demo_traces.js` 读取预计算轨迹。详见[集成说明](../reinforcement/前端集成说明.md)。
