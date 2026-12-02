# GANCMO_K50 候选数量对照

本版本与 K=100 的 GANCMO 提速主线同步。`GANCMO_K50Settings.m` 将 `candidateCount` 设为 `50*referenceCount`。实际参考方向数为 100 时，预留 5000 个候选槽位。训练、配对局部球筛选和每代真实评价配额均沿用该主线。

在 PlatEMO 目录运行以下示例。默认使用 GA，算法参数 `{@GANCMO_K50,2}` 选择 DE。

```matlab
[dec,obj,con] = platemo('algorithm',@GANCMO_K50,'problem',@LIRCMOP7_BC, ...
                        'N',20,'D',3,'maxFE',61,'outputFcn',@(varargin)[]);
```

## 一致性核验

提速后的 77 个源文件逐行对照及各 K 的实际运行见本地证据（不在仓库中）：`outputs/gancmo_speed_20261201/landing/SUMMARY.md`。

2026-11-28 以 `553b11f2` 为基准核对了 K=1、10、25、50、100、150、200 的全部 77 个 MATLAB 源文件。统一版本前缀和候选数量倍率后，文件内容逐字节一致。

MATLAB 使用相同输入和随机种子分别做了一轮训练，七个版本的生成器、Critic 参数和 Adam 状态均与主线一致。将测试中的主线候选倍率设为对应 K 后，28 组候选筛选的输出和随机流状态全部相同。K=50 的 GA 和 DE 在 `LIRCMOP7_BC` 上均完成 61 次真实评价，最终种群均为 20。
