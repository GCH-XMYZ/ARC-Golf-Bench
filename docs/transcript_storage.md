# 2.1.4 消息存储与导出

主要数据分别位于：

| 需要的数据 | 文件／入口 |
|---|---|
| API 返回的全部思考、正文、工具调用与结果 | `messages.json` 清单 + 它指定的 `messages-*.sqlite` |
| 每次请求的上下文、响应顺序、用量、截断／错误、时长 | `trace.json`；索引与旧版含义相同 |
| 过程中代码字节数变化 | `progress_curve.json` |
| 各采样点的源码指标 | `progress_curve.json` 中字节数、源码哈希和运行时核验的字符数；历史源码不长期保存 |
| 最终代码与验证 | `Final.py`、`hook_result.json` |

正式运行不再把每轮完整历史长期追加到 Python 列表中。唯一消息及长文本经无损压缩、按 SHA-256 去重写入数据库；独立保存每次出现的位置与 ID，因此仍可还原被压缩、修改、重复或被本地 cap 拦截的请求历史。不同轮次的同文响应不会合并为一次生成事件。签名、密文、raw／summary 各渠道、工具参数原文均保留。候选代码按内容去重临时保存供运行期判题和 salvage 使用，任务收尾后清理，不再生成持久化 `candidates/`、`samples/`。最终解及其他结果继续保存。

数据库使用每轮事务提交，清单与 trace 随轮次更新。WAL 模式隔离未提交内容，每轮关闭写连接时归并为单个数据库。读入时按需还原一条消息，并校验内容哈希。复制或归档时须包含清单指定的数据库，建议在运行结束后复制整个任务目录；单独复制 `messages.json` 不包含正文。强杀后若仍有同名 `-wal`／`-shm` 文件，应一并保留，不能单独删掉它们。正文库缺失或损坏时读取报错，不能作为空消息处理。运行中的最后一轮尚未提交内容仍可能在宿主强杀后丢失；这不是逐 token 的断电恢复日志。

从源码根目录导出所需数据（输出路径由用户指定）：

```powershell
# 每次真实生成的可见思考、签名／密文、正文、工具调用；不重复提取请求历史
python -m analysis.cot PATH_TO_TRIAL --output PATH_TO_EXPORT/cot.json

# 完整轨迹，包含工具结果；JSONL 中正文只出现一次，请求保留上下文引用
python -m analysis.trajectory PATH_TO_TRIAL --output PATH_TO_EXPORT/trajectory.jsonl

# 字节数／字符数变化及源码哈希；历史点使用运行时核验的字符数
python -m analysis.progress PATH_TO_TRIAL --output PATH_TO_EXPORT/progress.json
```

轨迹导出中 `type=message` 定义 `ref` 对应的完整消息；`type=request` 的 `context` 和 `type=response` 的 `message` 引用它。引用中的 `id` 是该次出现的原 ID。事件中的 step、索引、用量、时间与 `trace.json` 一致；`attempt` 行保留请求尝试及被拦截上下文。导出按流写入，仅在内存中保留去重哈希和当前上下文，不累积全部正文。

程序读取方式兼容旧数组格式：

```python
from cgbench.message_store import load_messages
messages = load_messages('PATH_TO_TRIAL')
one_response = messages[123]  # 使用 trace 的 response_message_index
```

旧数据可以生成转换副本，工具逐条解析旧 JSON、重放新库并验证有序内容哈希，不改动输入目录：

```powershell
python -m tools.compact_transcript OLD_TRIAL --output NEW_EMPTY_TRIAL
```

此命令只转换消息并复制 trace，其他代码／曲线产物留在原目录；迁移完整任务时还需复制这些文件，并重新生成对应保存清单，不能沿用旧消息文件的哈希。

此优化针对宿主 Python 的重复历史内存和磁盘开销。Agent 的 Docker 内存限额不包含宿主录制器；宿主内存不足可能间接影响 Docker，但该改动本身不能证明某次历史 API 失败由内存导致。这里的“全部思考”指 API 实际返回的内容，无法还原服务端未公开的内部思维链。
