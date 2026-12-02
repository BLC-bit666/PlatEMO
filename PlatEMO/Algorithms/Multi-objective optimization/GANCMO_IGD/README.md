# GANCMO_IGD 过程 IGD

本版本沿用 GANCMO 主线的 K=100、双种群、训练、筛选和原生 GA/DE，另在入口记录 P1 的过程 IGD。11 个 MATLAB 文件自包含，公开参数 `type` 取 1（默认 GA）或 2（DE）。

从 `50*N` 个 FE 开始，每隔 `50*N` 记录一次。每次将 P1 交给 `NotTerminated` 前，若当前 FE 已达到下一阈值，就调用 `Problem.CalMetric('IGD',P1)` 并推进阈值。该指标使用已评价的 P1。预算停在两个阈值之间时，历史保留所有已达到的阈值。

双种群初始化通常用去 `2*N` 个 FE，记为第 0 代。取 `N=100, maxFE=150000` 时，第 48、98、…、1498 代对应 5000、10000、…、150000 FE，共 30 条。第 30 条与终代 `metric.IGD(end)` 逐位相等。若某记录点尚无可行解，保留原生 IGD 返回的 `NaN`。

现有 `test.m` 的 `saveResult` 会将该字段随 `result`、`metric` 一起保存。`metric.IGD_history` 为三列 double 矩阵，每行依次为代数、实际 FE、IGD，上述配置下为 30×3。下例读取第 3011 次运行。

```matlab
s = load(fullfile('Data','GANCMO_IGD', ...
    'GANCMO_IGD_LIRCMOP7_BC_M2_D30_3011.mat'),'metric');
history = array2table(s.metric.IGD_history,'VariableNames',{'Generation','FE','IGD'});
assert(height(history)==30 && isequaln(history.IGD(end),s.metric.IGD(end)));
```

## 适用前提

- 仅适用于固定 FE 预算、设置 `maxRuntime=Inf`，且问题的 `Problem.CalMetric('IGD',P1)` 仅只读读取 `P1` 而不改变问题内部状态的基准问题（如 `test.m` 中的 15 道常规约束题）。
- 不适用于 `EvoXBench`（如 `C10MOP1`）等在 `CalMetric` 中切换内部状态（如 `true_eval`）的有状态问题。
- 若设置有限 `maxRuntime`，搜索中途计算 IGD 的耗时会计入框架运行时间预算。

M=2/3 的落盘验收与逐字段对照见本地证据（不在仓库中）：`outputs/gancmo_speed_20261201/landing/igd_variant_check.csv`。
