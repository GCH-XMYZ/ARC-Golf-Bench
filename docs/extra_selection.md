# 随机对照组 extra

## 抽样

以原始 400 题（题号 1–400）为总体。从 1.4.0 最终版清单的 `arc_task_id` 取得 96 个唯一原始题号，排除后剩余 304 题。重抽时将原种子 `20261110` 加 1，用 Python 3.10 的 `random.Random(20261111).sample(..., 24)` 在按原始题号升序排列的差集上等概率、不放回地抽取 24 题。本次清单取代首轮 extra 清单，两轮共有原题 119。

- 抽出顺序为 298、178、231、105、309、209、395、74、119、52、28、322、324、166、96、192、243、77、180、378、133、53、134、57。
- 随后按原始题号升序赋予 extra 内部编号 1–24。extra 的清单、JSON 和生成器统一放在 `Start_test/extra/`。原始题号、extra 编号和目标字节数可在项目内的 [extra 清单](../Start_test/extra/code_golf_extra.jsonl) 查到。
- 按原始题号统计，1–99 有 7 题，100–199 有 8 题，200–299 有 4 题，300–400 有 5 题。
- 抽样后的难度分布为 easy 12、medium 8、hard 4。

在 2.0.0 目录下复现抽样：

```python
import json
import random
from pathlib import Path

manifest = Path("Start_test/code_golf_selected.jsonl")
excluded = {
    json.loads(line)["arc_task_id"]
    for line in manifest.read_text(encoding="utf-8").splitlines()
}
pool = sorted(set(range(1, 401)) - excluded)
assert len(pool) == 304
print(random.Random(20261111).sample(pool, 24))
```

## 数据与评分

- 按原始题号从工作区 `Benchmark/Start_test/tasks/` 和 `Benchmark/Start_test/generator/` 复制 JSON 和 Python 生成器。24 份 JSON 与工作区中比赛的 `NeurIPS-Code-Golf-2025/tasks/` 内容相同，生成器与本地 ARC-GEN 的 `tasks/training/` 文件逐字节一致。
- 题目包括 81 个 train、26 个 test、6,077 个 arc-gen 样例。原题 053 有 54 个 arc-gen 样例。逐题核对了 `gen.validate()` 和 JSON 中的 train/test。
- 历史目标取自 `Benchmark/sorted/quantile_results.xlsx` 的全量结果表。hard 取 Best，medium 取 Q25，easy 取 Q50，沿用 1.4.0 的整数截断。三个目标是提示值，通过与否仍由原验证器判定。
- 沿用原难度分档。按 Best 归一化后，Q25、Q50、Q75 的 2:2:1 加权分 ≤1.4 为 easy，>1.4 且 ≤1.8 为 medium，>1.8 为 hard。难度分档在抽样完成后赋予。
- 抽样时的基础清单 SHA-256 为 `04078d4afec97a75eeb057516f407850baad9463dc7bd9d26cbc8664548b4d69`。分位数表 SHA-256 为 `51280fabb0dbdc9054a62f6548a2a011e28da717cd50c6e14c5fb8110545619a`。

## 运行

从 2.0.0 目录执行：

```bash
python run.py --dataset extra --all --dry-run
python run.py --dataset extra --tasks 1,2,24 --dry-run
python run.py --dataset extra --difficulty hard --limit 2 --dry-run
python run.py --dataset extra --all
```

实测命令需要原框架要求的 Docker 镜像、模型 API 与凭据。做选题对照时，沿用原组的 agent、模型、API、提示、目标档、采样间隔、预算和重复次数。`--tasks` 按所选数据集解释，例如 extra 的 `1` 是原题 028，base 的 `1` 是原题 256。extra 默认输出到 `cgbench_outputs_extra/`，原组默认输出到 `cgbench_outputs/`。结果摘要包含数据集名和原始题号，跨数据集或跨轮对照时按 `arc_task_id` 核对题目身份。

## 验证记录

以本地比赛 `solutions/taskNNN.py` 为参考解，在 Python 3.10 主机上用 1.4.0 的 `verify.py` 验证了全部 6,184 个样例。原组的清单、96 份 JSON、96 个生成器、提示、验证器和公共库与 1.4.0 逐字节一致。另用 1.4.0 的全部 96 条记录核对了难度分档与目标字节数的计算口径。实际容器与模型联跑留待正式实验。

当前运行保留原清单与编号；本轮不改难度分层或进行跨组统计。`--limit` 按清单前缀选题，具体题号、难度、结束状态、合法解判定、字节数和原始数据分别落盘。成功只要求正常完成且收集到合法解，不以历史目标字节数作成功门槛。
