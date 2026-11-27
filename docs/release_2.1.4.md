# 2.1.4：减少持久化小文件

本版不在最终结果目录保存 `candidates/` 或 `samples/`。其余结果继续保留：`Final.py`、`workdir.tar.gz`、消息清单及 SQLite、trace、进度曲线、CLI 输出、判题原始输出、验证与选择清单、状态和保存清单。

候选源码仍需作为独立 Docker worker 的只读输入。运行器在输出目录父目录创建每题独立的 `.cgbm-candidates-*` 临时目录，供采样验证和最终选解使用；候选按内容哈希去重。正常、期限、预算结束及可捕获异常均在任务收尾的 `finally` 中清理它。宿主强杀或断电无法保证执行清理；操作系统文件占用导致清理失败时记录警告而不覆盖已采集结果。遗留的隐藏临时目录不属于正式结果；确认无活动任务后才可清理。临时目录放在输出路径旁是为了使用同一套 Docker 可共享挂载路径。

采样仍在原有 token 边界进行，独立验证规则、优先采用有效 `Final.py`、以及历史候选 salvage 的选择顺序不变。代理随后删除的历史版本在任务结束前仍可用于 salvage；最终选中的原始字节复制为持久化 `Final.py`。`selected_artifact` 指向这个实际保留文件。候选与选择清单保留名称、大小、哈希和来源，移除临时源码路径。

`progress_curve.json` 的历史采样点保留 `best_bytes`、`best_sha256`，增加经原始字节大小和 SHA-256 核验的 `solution_chars`、`source_encoding`、`character_count_source=runtime_hash_checked_source`。不保存历史 `best_artifact` 路径；`artifact_status=omitted_by_policy` 明确表达源码未持久化。`analysis.progress` 使用这些运行期指标恢复曲线，并将历史点的 `artifact_integrity` 标记为 `omitted_by_policy`，不冒充离线重新核验。最终 `Final.py` 仍按文件哈希核验。旧版结果继续按原有候选源码路径读取。

CoT 与 API／工具行为轨迹导出依赖消息库和 trace，不依赖已移除的两个目录。它们保持可用。完整历史草稿源码、无效候选内容及逐采样点的全部文件集合不再保证可恢复；最终工作区归档也不能补回此前已覆盖或删除的版本。

## Qwen 的 HTTP 200 后断流

Result-2.1.3 中的 Codex + Qwen task081 第 120 次请求在约 290 秒时发生 `httpx.RemoteProtocolError: incomplete chunked read`，且断开前仍有推理事件。响应头已返回 200，不代表后续响应体或 SSE 终态已完整发送。HTTP/1.1 chunked 消息必须收到最后的结束块，提前关闭属于不完整消息，见 [RFC 9112 §8](https://www.rfc-editor.org/rfc/rfc9112.html#section-8)；HTTPX 将远端协议违例归类为 [RemoteProtocolError](https://www.python-httpx.org/exceptions/)。

本地日志可确认远端连接关闭先于本地停止和代理关闭，不能进一步区分模型服务重启/内部故障、网关超时或中间网络设备断开。不能凭一次约 290 秒的样本认定存在固定 300 秒超时。最后推理事件约在 289.933 秒，说明代理断开前约 0.19 秒还收到推理，并不像持续数分钟无数据导致本地 read timeout。代理 HTTPX 的读取超时为 7200 秒，本题配置总期限为 14400 秒；单纯调大它们不能修复远端提前关闭。

Harness 可降低一次断流导致整题中止的概率，不能阻止服务端或网关断开：

- 连接建立阶段、可重试 HTTP 状态：继续使用现有有界退避恢复。
- 正文已转发后的断流：应单独设计有界的 CLI 同会话重连/恢复；保持同题工作目录、期限和累计预算，逐次保留部分响应及 attempt。不能把重试正文直接接到旧片段末尾，也不能假定服务端会从原思考断点继续。
- 若供应商提供响应查询、可恢复流或幂等请求，应先确认该具体 endpoint 实际支持，再接入；不能将其他厂商接口的功能假定适用于 Qwen 路由。
- 缺失的 usage 必须持续标记未知/下界，恢复后的正式结果需要保留这一限制。若要求严格完整的 token 上限计量，断流后缺失 usage 与继续运行存在冲突，不能伪造为零或按字符估计成精确用量。
- 向供应商提交时间 `2026-11-26 01:25:14 +08:00` 与 request-id `fefaa475-e488-9cb8-9c78-1a84e5c933af`，核查网关/推理服务日志，才有依据调整对应服务端超时或运行配置。

Harness 在 Responses／Anthropic Messages 的生成流断开、读超时或缺少有效终态时等待客户端原生恢复。Codex 使用现有的 stream_max_retries=5，Claude Code 使用原生流恢复和非流式回退。Result-2.1.4 复核后的源码也对两种实测的流内错误启用此策略。Qwen Responses 的 server_error 含 STOP_ENGINE_ERROR，GLM Messages 的 api_error 为 Internal Network Failure。Harness 将原错误传给客户端，客户端决定何时发起下一次请求。正在恢复的 GLM 非流式回退也适用。认证错误、参数错误和其他未识别的显式错误仍按原策略处理。活动期限、基于已报告用量的输出上限和取消继续生效。

后续有效完整响应到达时记录恢复成功。CLI 退出时仍待恢复的断流记为 upstream_stream_incomplete，待恢复的显式 API 错误记为 upstream_api_error。正常零退出时先停止新请求准入，再等待已准入的响应保存完成，避免客户端已收到终态而 Bridge 仍在记录尾部时误判恢复结果。

result.json 增加 stream_recovery：enabled、interruptions、recoveries、pending、outcome。failures.jsonl 增加 native_stream_recovery_pending/succeeded/finished；trace 的 wire attempt 用 client_recovery=codex_native／claude_code_native 标识交由相应 CLI 恢复。恢复成功只代表后续请求成功；此前部分响应、缺失 usage 和 output_tokens_semantics=reported_lower_bound 标记继续保留，不能认证精确累计 cap，也不恢复未收到的推理。

真实 Codex 0.150.1 的本地模拟接口对照（Windows 官方二进制；非付费模型）：一次 HTTP 200 后断流时，2 次请求后退出 0；持续断流时，完成首次请求加 5 次重连，共 6 次请求后退出 1，随后确认异常；旧策略对照首次断流即触发收尾，仅 1 次请求。该测试证明固定版本 CLI 的重连闭环，不等于真实 Qwen 服务端已修复；Linux Docker 的最终验收仍需部署环境执行。


## Claude Code 对齐与 resume 的独立作用

固定 CC 2.1.250／glm-5.3-flash 路由的本地假接口测试：旧策略首次断流即被 Harness 停止；新策略首次流断开后回退为 stream=false，第 2 次请求成功，未使用外层 resume。流及回退响应持续断开时，在该 fixture 下共 12 次请求（1 次流请求、11 次非流式请求），约 186 秒后 CLI 自行退出 1；Harness 没有提前 abort。该数字只描述此版本、此错误场景，不是所有错误都固定重试 12 次。

输出上限对照中，连续 4 次纯思考 max_tokens 后，原生恢复仍退出 1；开启现有外层 resume 后，第 5 次请求正常结束，共 1 次外层 resume。显式启用 3 次外层 resume 的持续纯思考截断对照，以 16 次请求退出 1。网络恢复补丁不能替代此输出截断兜底的功能，但下面的真实小上限 A/B 未显示 resume 的收益，CG_GLM_CC_TRUNCATION_RESUMES 当前默认维持 3 次，显式设为 0 可关闭；次数及耗尽状态在结果和最终汇总中显式展示。它不保证从未完成的内部思考断点继续。

Result-2.1.3 已采集的 5 个 CC+GLM 任务，外层 resumes 全为 0：3 题自然结束，2 题达到活动期限。不能把这批成绩归因于外层 resume，也不能据此证明应删除此兜底。以上新测试均为真实固定 CLI 对本地假后端，不是新付费 GLM 任务 A/B；真实服务上的成功率、成本及最终成绩收益，仍需授权额度和相同任务的配对实验确认。


## 真实 GLM 短测试（2026-11-26）

未重跑 base 五题。使用用户指定 Anthropic endpoint、glm-5.3-flash 和官方 CC 2.1.250，单并发完成四个短对照，共 15 次付费 API 请求，约 474 秒。凭据仅由进程环境提供，不写入源码或结果。总请求数保护为 20、各次请求 max_tokens 合计保护为 750000、总时长保护为 25 分钟，均远低于用户允许的 3M／4h。

| 对照 | 结果 |
|---|---|
| 真实 GLM 内容返回后注入一次断连，旧 Harness 策略 | 首次请求即被 Harness 停止 |
| 同样注入断连，新策略，外层 resume=0 | 第 2 次请求非流式回退成功，正确返回 323；约 8 秒 |
| 2048 单次输出上限、1024 请求思考预算、effort=max，resume=0 | 4 次 max_tokens、8192 输出 token，退出 1；约 159 秒 |
| 相同小上限、相同难题，允许 1 次外层 resume | 8 次 max_tokens、16384 输出 token，仍退出 1；约 302 秒 |

上述历史网络对照使用当时的单次 128000、请求思考预算 65536；当前正式框架已移除数值思考预算。截断诊断刻意降低上限以控制成本，不是正式 128K 条件下的完整任务 A/B。新策略对这类断流确有恢复收益，但一次故障注入不能估计自然故障成功率。输出截断对照的后续请求未带回此前被截断的大段思考，额外 resume 增加一次重新生成机会，未在本次真实诊断中完成解题。

两种 CLI 默认统一等待各自原生网络恢复；CC+GLM 的额外输出截断 resume 默认维持 3 次，显式设置 CG_GLM_CC_TRUNCATION_RESUMES=0 可做无外层恢复对照。累计预算及期限不重置。上述小上限测试不证明 resume 在正式 128K 条件下一定无效，比较时应记录实际配置和触发次数。

本次已报告输出为 24615 token，另有两次人为断流的最终用量未知，不能把 24615 当作完整收费量。所有请求 max_tokens 合计 408576；未知用量和部分可见推理均保留，恢复后不清除完整性标记。run_state.json 与 summary 记录 native_stream_recovery 和 glm_cc_truncation_resumes，避免不同策略混作同一组实验。


## Resume 可见性

启动配置显示 CC+GLM 每题最多额外恢复次数，默认 3；环境变量显式设为 0 仍优先于默认值。触发时 agent_stderr.txt 同时保留结构化 [cgbench-cc-resume] 事件与易读的 [CC+GLM RESUME] 1/3 提示，耗尽时记录 [CC+GLM RESUME EXHAUSTED] 3/3。当前 Docker exec 输出采用收尾读取，普通宿主终端在每题结束及整轮汇总显示这些事实，不承诺实时逐行转播容器 stderr。

每题 result.json 的 cli_recovery 保留原 events/resumes，增加 max_resumes、exhausted、outcome。每题终端状态行显示 resume=次数/上限 与状态；整轮终端汇总和 summary JSON 统计触发题数、恢复总次数和耗尽题数。中断中的第 3 次恢复不等于耗尽：只有明确 recovery_exhausted 事件才标记 exhausted。completed_after_resume 仅表示该 CLI 后续退出 0，最终解仍须独立验证，不能据此计为通过。


## 部署默认值与 GLM 数值预算清理

额外 resume 3 次是框架内置默认值，正常运行无需 export CG_GLM_CC_TRUNCATION_RESUMES。可选覆盖仅用于特定对照，不是部署准备步骤。

历史 GLM 测试中，1024 思考预算仍产生 4094／8192 个思考或输出 token；接口接受字段不能证明硬预算被执行。当前正式代码删除 CG_GLM_THINKING_BUDGET 的读取，不发送 thinking.budget_tokens，不注入 MAX_THINKING_TOKENS；即便旧环境变量残留，也不会重新启用该设置。GLM 继续使用 thinking=enabled、effort=max、单次输出上限128000。上述历史试验的原始配置与证据保留，不能当作当前默认请求字段。
