# 离线分析

只读取已保存文件，不调用模型或启动 CLI。仓库仅保留通用分析代码；历史报告、抓包、快照和分析结果保存在外部 Benchmark3_Archive，后续运行数据默认进入外部 Benchmark3_Runs。

- `traces.py`、`observations.py`、`context.py`：思考长度、流时间跨度、压缩提示和工具闭环分析。
- `glm_cap.py`、`glm_experiment.py`、`diagnose_failures.py`：上限实验与故障分析。
- `progress.py`：核对采样源码哈希，重建 output tokens 对解字节数／源码字符数及历史最优解的曲线。2.1.4 历史点采用运行时核验的字符数并标记源码未保留，旧版仍按文件核验。保留缺测、保存失败和未知 usage 标记，不从最终文件反推早期源码。
- `cot.py`：按 trace 的响应消息索引导出可见推理、逐 item 的 raw／summary 渠道、密文／遮蔽项、签名、普通回答及工具调用。仅处理真实响应，不将请求历史再次当作生成；索引缺失、越界或重复会报错。工具结果仍在原始 messages 的 tool／tool_result 中，本入口不导出完整行为轨迹。
- `trajectory.py`：完整轨迹 JSONL，包含工具结果和各轮请求的上下文引用，正文按内容只输出一次；读取和导出不在内存中累积历史正文。

从仓库根目录运行，输入和输出均指定为仓库外路径：

```powershell
python -B -m analysis.traces ../../Benchmark3_Runs/audit/matrix --output ../../Benchmark3_Runs/analysis/matrix.json
python -B -m analysis.progress ../../Benchmark3_Runs/RUN/task001 --output ../../Benchmark3_Runs/analysis/solution_curve.json
python -B -m analysis.cot ../../Benchmark3_Runs/RUN/task001 --output ../../Benchmark3_Runs/analysis/cot.json
python -B -m analysis.trajectory ../../Benchmark3_Runs/RUN/task001 --output ../../Benchmark3_Runs/analysis/trajectory.jsonl
```

字段名称不自动决定原文/摘要语义；流到达时间不等于服务器纯思考耗时。

`cot`、`traces` 和 `trajectory` 同时支持旧版 messages 数组与 2.1.4 的清单／SQLite 格式。新格式分析时须保留清单指定的数据库；CoT／轨迹导出的来源哈希也包含正文数据库。格式与迁移见 [消息存储](../docs/transcript_storage.md)。

CoT 导出中的 `reasoning` 按 item 优先选择非空 raw，否则选择该 item 的 summary；完整双渠道仍在 `channels`。同 item 的两渠道不相加，不按文本内容去重不同 item。`opaque_reasoning` 不进入可读推理，`compaction` 单列。`transport_complete` 表达观测完整性；`generation_complete=false` 包括输出上限及中断，不等于落盘失败。未知推理 token 保留 null。导出文件附原始 trace／messages 的 SHA-256；它不是 `artifact_manifest` 验证或宿主强杀恢复机制。旧文件优先利用保留的 reasoning_items 恢复逐 item 文本，已经丢失且没有原始载荷的内容无法补回。
独立判题的原始 worker 输出可按 `external_verification.json` 中 `results` 的零基下标导出。工具支持 2.2.0 的归档以及旧版本的独立文件，并核对哈希和大小。

```bash
python -m analysis.worker_outputs /path/to/task001 --index 0 --output worker-stdout.jsonl
```
