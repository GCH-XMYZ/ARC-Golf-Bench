# 2.1.5 上游故障与原生恢复

Harness 根据协议的结构化错误字段判断是否允许原生恢复。OpenAI Responses 的 `response.failed` 和平铺 `error` 事件都可记录。Responses 的 `server_error`、`rate_limit_exceeded`、`vector_store_timeout` 等，以及 Anthropic Messages 的 `api_error`、`overloaded_error`、`timeout_error`、`rate_limit_error` 都能进入恢复。兼容接口提供明确临时状态码时也可识别。Qwen 的引擎错误和 GLM 的内部网络错误已经属于这些类别。

认证、权限、明确的余额或配额错误、无效参数、上下文超限、策略错误及上游 `x-should-retry: false` 都需要立即处理。缺少可识别类型和临时状态码的错误保留原始记录并终止。客户端发起新的请求时继续受单飞准入、共享 `Retry-After`、任务期限及已报告用量上限约束。HTTP 408 加入已有的有界 HTTP 状态退避。已开始的流由客户端决定是否重试，Harness 保留已接收内容和未知用量，后续成功响应不会补齐前一次缺失的用量。

CC+GLM 每题额外输出截断 resume 默认 3 次。resume 使用 Claude Code 同一会话，客户端可能只携带压缩摘要。Harness 单独保存通过代理接收到的推理内容，供离线分析读取。命中 `max_tokens` 的响应可以完整传输，同时仍是被上限截断的生成。评分收集工作目录和已采样的候选，轨迹中的代码文本可用于离线分析。

在服务器上传同名的 `.tar.gz` 与 `.sha256`，核对后解压到新目录。

```bash
sha256sum -c code-golf-benchmark-2.1.5-src.tar.gz.sha256
tar -xzf code-golf-benchmark-2.1.5-src.tar.gz
cd code-golf-benchmark-2.1.5
python -c 'import cgbench; print(cgbench.__version__)'
```

激活原虚拟环境即可复用相同的依赖。已有镜像若仍包含 CPython 3.11.9、Claude Code 2.1.250 和 Codex 0.150.1，可以直接使用。沿用原命令与时限，指定新的结果目录。默认 resume 次数由框架设置。

协议依据见 [OpenAI Responses 流事件](https://developers.openai.com/api/reference/resources/responses/streaming-events) 和 [Anthropic API 错误](https://platform.claude.com/docs/en/api/errors)。
