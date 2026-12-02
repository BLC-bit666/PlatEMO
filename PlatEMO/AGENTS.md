# GANCMO 工作约定

本文件只写在本仓库工作时要遵守的规则。算法机制、公式和参数以 `Algorithms/Multi-objective optimization/GANCMO/README.md` 和当前源码为准；两者不一致时以源码为准，并修正 README。历史决定不写在这里。

## 版本与目录

- 主线：`Algorithms/Multi-objective optimization/GANCMO/`，入口 `GANCMO.m`，共 11 个 `.m`。固定参数只在 `GANCMOSettings.m` 中定义。当前 K=100，端点损失权重为 50（2026-11-23 用户确认）。
- 唯一公开参数是 `type`：1 为 GA（默认），2 为 DE。不增加其他外部参数、实验开关或诊断分支。
- `GANCMO_IGD`、`NAEMT_IGD`、`IMTCMO_IGD`、`MCCMO_IGD`、`EADMMMOEAD_IGD`、`DRMCMO_IGD` 每跨过 `50*popSize` 个 FE，在 `NotTerminated` 前将输出种群的代数、实际 FE 和原生 IGD 记入 `metric.IGD_history`。步长按实验设定的 `popSize`（入口 `Problem.N`）计算，独立于算法内部调整后的种群规模。六者均适用于固定 FE 预算、`maxRuntime=Inf` 且 `CalMetric` 只读的问题，不适用于 `EvoXBench` 等有状态问题。
- 消融版本 `GANCMO_V1`–`V5` 和 K 变体 `GANCMO_K1/K10/K25/K50/K100/K150/K200` 各占一个同级目录，自包含，使用各自前缀，不跨版本调用。
  - V1 去掉 G/C 的可行性条件输入，V2 去掉参考方向条件输入，V3 完全关闭 CGAN（只剩所选 GA/DE），V4 只用 F 端点训练，V5 去掉端点损失。
  - K 变体与主线只差 `candidateCount=K*referenceCount`，`GANCMO_K100` 与主线取值相同。
  - 主线的公共机制改动后，同步到保留该机制的各版本，各版本只保留自己的目标差异。用户冻结的版本除外，并在汇报中说明。

## 算法核心（改动须经用户同意）

下列内容构成算法逻辑和创新点，定义见 README。提速、清理和重构都不能改变它们：

- 双种群：P1 按约束选择，P2 忽略约束，两者都用 SPEA2 环境选择；每代共 N 次真实评价，尾部按剩余 FE 截断。
- 端点存档：F/I 端点配对规则、每方向最多 5 对、Z 取全部真实评价的历史最小值且只作平移。
- 条件 WGAN-GP：G/C 结构、损失（GP 系数 10、端点损失权重 50）、学习率与 Adam 参数、初训 1000 和续训 200 个 epoch 的预算、批次构成。
- 续训检测：公式 2 与动态阈值、CGAN 生成权限的开关规则。
- 候选：每方向 K 个槽位、局部球筛选、名额分配、去重；P1 的 CGAN 名额比例随进度从 0.1 升到 0.9，不足由 GA/DE 补齐。
- 常规算子必须调用框架 `Algorithms/Utility functions` 中原生的 `TournamentSelection`、`OperatorGA`、`OperatorDE`，不复制或自制交叉、变异。
- 训练、查询和常规变异各用独立的随机流。

## 对比算法

- DRMCMO、IMTCMO、MCCMO、MTCMO、NAEMT、EADMMMOEAD 保留各自原有的 GA/DE 机制，第一个参数为 `type`（1 为 GA，默认；2 为 DE）。NAEMT 的参数顺序为 `{type,alpha,epsilon,N1,K}`，EADMMMOEAD 为 `{type,localN,weightFloor}`（`localN` 默认 200）。
- 与原算法对比时按原模式选 type：IMTCMO、NAEMT 取 2；MTCMO、EADMMMOEAD 取 1；MCCMO 在 LIRCMOP、DASCMOP、DOC、RWMOP 上取 2，其他题取 1；DRMCMO 沿用所选配置。统一用 GA 或 DE 的扩展实验要单独标注，不与原模式结果混用。

## 实验

- 入口为根目录 `test.m`。`algNames` 每行是 `{算法名,type}`；题目、种子、`nWorker` 等以文件当前内容为准。未经用户同意不改 `test.m`。
- 结果保存为 `Data/<算法>/<算法>_<问题>_M<M>_D<D>_<run>.mat`，文件已存在就跳过。文件名不含 type，由用户自行区分。
- 消融和 K 值比较使用同一个 type。历史 DE 结果对应 type=2，不能当作默认 GA 的结果。
- 按任务指定的题目、种子和 FE 完整运行，公开失败和缺失的运行，不换种子。未经授权不追加参数搜索。
- 算法逻辑改变之前跑出的结果，不能与改变之后的版本比较。已有结果只有在能证明由当前源码生成时才可以复用：用户明确确认，或用当前源码抽样重跑、结果逐位一致；只比对今天的源码或文件时间都不够。证明不了就重跑。目前用户已确认 `Data/GANCMO_K100` 种子 3011–3020 由提速前的最新主线生成（2026-12-01 确认）。
- 算法逻辑改变后，`test.m` 的"已存在就跳过"会静默沿用旧结果，此时要换用新的结果目录。
- 最终 IGD 优先；过程 IGD 按 `trapz(20000:2000:150000,IGD)/130000` 计算，各题等权；耗时单列。运行次数少时不称统计显著。
- 正式批次和续跑在现有副本中进行。主机选择见 `/Users/lanai/Code/Workspace/orca-ops/hosts.md`。

## 修改与验证

- 保留用户已有的改动。不改其他算法、问题定义、框架和全局 MATLAB 环境，除非任务明确要求。提交、推送和修改 Git 历史须当次明确授权。
- 源码修改可以在 Orca worktree 中进行。在其中运行 MATLAB 前，确认 MATLAB 解析到该副本的源码，备齐未提交的源码和本地入口，结果写入独立目录。
- 生产代码不加日志、轨迹、覆盖率、性能 IGD 等观测内容，需要时放在临时测试副本里。训练成功快照、Adam、检测状态和 FE/有限值保护属于算法本身，保留。
- 不要把 `Experiments/` 递归加入 MATLAB 路径，以免同名函数遮蔽。
- 选型用的临时算法和脚本在实验结束后删除，保留结果、图表、报告和日志。

### 提速

用户 2026-12-01 确认：提速不要求与改前逐位一致，数值差异在常规浮点误差范围内即可接受。上一节列出的算法核心都不能改；随机流的分工和调用顺序默认不改，确需改动时单独说明。

1. 先测瓶颈，再动手。
2. 模块层：同一输入下，改动模块的输出与改前相比，单精度计算相对误差不超过 1e-5，双精度不超过 1e-10。离散结果（选择、筛选、是否训练）要相同，因极小数值差导致的并列翻转须逐条列出。
3. 端到端：数值上的微小差异就会让进化轨迹分叉，所以比统计结果而不比逐代轨迹。同一组题和种子跑满 FE，最终 IGD、HV 与改前做 Wilcoxon 秩和检验（α=0.05），要求逐题无显著差异，并报中位数差。
4. 计时：同一台机器、同等负载，改前改后交替运行，每组至少 3 次，报中位数和范围。收益不稳定的改动不接入。局部计时只代表该模块，不能外推为整次运行的提速。

## 本地文件

- `Tests/`、根目录 `test.m`、`test_*.m`、`Data/`、`Experiments/`、`Deliverables/`、`outputs/`、`tmp/` 由 `.gitignore` 排除，只在本地。算法源码、问题定义、框架、README 和本文件纳入版本管理，不能用忽略规则隐藏生产改动。
- Mac 主副本目前没有 `Tests/` 和 `Experiments/`。需要回归测试时，按 GANCMO README 的「验证」一节重建。实验结果和图表在 `outputs/`、`Deliverables/` 中。
