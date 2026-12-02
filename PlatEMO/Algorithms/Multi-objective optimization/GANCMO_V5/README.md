# GANCMO_V5：删除生成器端点匹配损失

2026-10-30以已确定的GANCMO主线重新对齐公共部分，仅保留本版本指定消融。版本自包含，全部算法专用函数使用GANCMO_V5前缀；无需加载主线或其他消融目录。六个算法统一支持原生GA/DE选择，V3仍完全禁用CGAN，不新增V6。

## 唯一消融

生成器只优化负平均Critic分数；不计算最近端点匹配和端点距离，也不保留endpointWeight配置字段。Critic的WGAN-GP及梯度惩罚系数10保持不变。

保留M+1维条件、F/I真实样本、同侧端点去重、完整epoch、两侧各半损失权重、学习率及原训练预算。候选阶段的F距离排序和Critic排序继续使用主线规则；删除训练端点损失不删除查询筛选。

## 与当前主线一致的公共机制

- 每方向K=100；以实际方向数R设置 `candidateCount=100*R`。N=100时双目标10000槽位，三目标R=91时9100槽位。端点损失项删除。
- 本方向每个当前保留配对以其归一化F/I连线为直径构成局部球，候选落在任一球内即合格；合格候选按距本方向最近F端点的距离升序选择。
- CGAN名额少于有配对方向数时，随机选等量有配对方向，各分一个；否则按整数商分给各有配对方向，余数分给随机选取的无配对方向。球内按距本方向最近F端点的距离选择，可取多个；无配对方向按本版本网络条件的Critic分数排序，各至多一个。筛选不足由所选GA/DE补足，不转移未填满的方向名额。
- 保留有限值、变量边界和归一化距离1e-6去重，以及按需推理、预留查询随机流、极小批次补行和Critic近同分全批回退。
- 存档配对、每方向最多5对、全部保留对的数据组织、动态训练权限、P1/P2、GA/DE选择、FE尾部和当前等价优化后的环境选择均沿用主线。 检测器在中点间距退化时等待有效尺度，不改用端点间距或记录零阈值；等待期间按公式2变化量是否超过1e-12判断续训。
- 两网络128宽、噪声标准差1、学习率0.001、Adam(0,0.9)、每批C2/G1；首训1000完整epoch，续训最多200完整epoch且不超过1000次G更新，至少1个有效F方向。 训练使用手写 single 前向、反向传播、解析 WGAN-GP 梯度和内联 Adam。

上述范围内，仅网络条件/训练样本/训练损失按本节定义发生必要变化；不叠加其他版本的消融。筛选不预知真实可行性，所有保留子代仍须真实评价。

## 使用和验证

按PlatEMO通常方式加入框架、通用算子与问题路径，再只加入本版本目录：

```matlab
addpath(fullfile(pwd,'Algorithms','Multi-objective optimization','GANCMO_V5'));
P=LIRCMOP7_BC('N',100,'D',30,'maxFE',150000,'maxRuntime',Inf);
A=GANCMO_V5('parameter',{1},'save',-1,'outputFcn',@(varargin)[]); % 默认GA
A.Solve(P);
```

公开参数type：1使用GA（默认），2使用DE。省略 `parameter` 等同于 `{1}`，改为 `'parameter',{2}` 保留原DE模式。P1常规子代和P2均采用所选算子，CGAN子代直接评价、不经过GA/DE。使用 `Algorithms/Utility functions` 原生 `OperatorGA`、`OperatorDE` 和 `TournamentSelection`；GA奇数名额先裁掉多出的决策行再评价，DE原父代及随机顺序不变。消融比较须与主线使用相同type。

2026-12-02 的模块检查以本版本提速前的源码为对照，另核验候选筛选、随机流和 150000 FE 的完整运行。本地证据（不在仓库中）：`outputs/gancmo_speed_20261201/landing/modules/GANCMO_V5/checks.csv`、`outputs/gancmo_speed_20261201/landing/v_smoke_150k.csv`。

旧单候选版本及其结果保持历史口径，不能作为当前多候选版本的性能结论。旧源码保存在本次对齐记录的BEFORE.zip中；完整基准IGD结论需使用对应版本的实际实验结果。

算子与V3修复记录见[算子选择报告](../../../Experiments/GANCMO_OperatorChoice_20261030/REPORT.md)；对应回归 `test_GANCMO_operators` 与 `test_GANCMO_ablations` 均检查GA/DE两种模式。历史DE结果对应type=2，GA入口跑通不代表GA的最终IGD优于DE。
