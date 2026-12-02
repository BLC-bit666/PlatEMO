# GANCMO_K200：每方向 K=200 的候选数量实验

本版本基于 K=100 的 GANCMO 主线。统一版本前缀后，唯一差异为 `GANCMO_K200Settings.m` 中的 `candidateCount=200*referenceCount`。K=50 的独立对照见 [GANCMO_K50](../GANCMO_K50/README.md)。

端点损失权重50、任一配对局部球、最近F排序、有数据方向优先、Critic排序、去重、训练、检测、种群选择和FE预算均保持主线实现。K=1同样执行候选筛选；不恢复历史的单候选直接评价分支。

版本自包含，全部算法专用辅助函数使用 `GANCMO_K200` 前缀，不依赖 GANCMO 或其他消融目录。公开参数保持 `type=1` 为默认GA、`type=2` 为DE，均调用 Utility functions 中的原生算子。

按PlatEMO通常方式添加框架及问题路径后使用：

```matlab
addpath(fullfile(pwd,'Algorithms','Multi-objective optimization','GANCMO_K200'));
A = GANCMO_K200('parameter',{1},'save',-1,'outputFcn',@(varargin)[]);
A.Solve(P); % P为已创建的问题对象；DE模式改为parameter={2}
```

历史实现差异和短程验证记录出自 `Experiments/GANCMO_KVariants_20261107`（历史本地目录，不在本仓库中）；2026-12-02 同步提速主线后的源码核对与短程验证见本地证据（不在仓库中）：`outputs/gancmo_speed_20261201/landing/k_variants_smoke.csv`。短程验证不代表完整基准实验或IGD性能结果。
