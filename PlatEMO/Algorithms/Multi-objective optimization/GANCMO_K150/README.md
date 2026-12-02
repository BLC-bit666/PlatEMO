# GANCMO_K150 候选数量对照

基于 K=100 的 GANCMO 主线，仅将 `candidateCount` 改为 `150*referenceCount`。例如，实际参考方向数为 100 时，预留 15000 个候选槽位，真实评价仍按当代配额执行。

算法及辅助函数均位于本目录。默认使用 GA，在 PlatEMO 中可用 `{@GANCMO_K150,2}` 选择 DE。

```matlab
[dec,obj,con] = platemo('algorithm',@GANCMO_K150,'problem',@DASCMOP5_BC, ...
                        'N',20,'maxFE',61,'outputFcn',@(varargin)[]);
```
