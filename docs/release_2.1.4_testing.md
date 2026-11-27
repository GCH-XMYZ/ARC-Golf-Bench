# 2.1.4 真实测试准备

当前源码版本为 2.1.4；Dockerfile 固定 Claude Code 2.1.250、Codex 0.150.1。两种 CLI 均默认等待原生网络恢复。CC+GLM 另保留可选的输出截断恢复补丁，默认 3 次；设置 CG_GLM_CC_TRUNCATION_RESUMES=0 可关闭。启用后，输出上限错误耗尽 CC 内置恢复时，同一会话最多额外恢复 3 次。每题只建立一个代理、累计输出预算和活动期限，恢复不重新开始计量，也不清空工作目录。启动配置、每题状态行、result.json 和最终汇总均显示恢复配置／次数／耗尽状态。

使用内置默认 3 次 resume 时，首次 CLI 启动加 3 次额外恢复最多是 4 次 CLI 启动，每次仍有 CC 自带的恢复次数；不是总共只向模型请求 4 次。固定版本在连续纯思考截断的模拟接口下，每次 CLI 最多发出 4 次请求，因此持续失败对照可达到 16 次上游请求。正式的累计 output cap、任务期限可能提前终止它。

## 已修复与待实测的边界

| 项目 | 当前状态 | 真实任务验收重点 |
|---|---|---|
| GPT 超时后空退出记录、大日志传输失败 | 状态与日志分离、有限重读、保留已确认期限／退出状态；无法确认仍报异常 | `agent_exit_record`、`exit_observation`、`docker_exec_observations`，超时后残余进程清理 |
| 代理主动关闭时额外读错误 | 先取消并等待请求／采样，再关传输；保留首个终止原因 | `trial_stop_requested`、`proxy_close_started` 与上游失败时间先后 |
| Qwen HTTP 200 内嵌服务错误 | 已识别和记录；历史 `STOP_ENGINE_ERROR` 先于本地清理，未证明由本地 cap／期限导致 | 供应商错误仍可能复发，不将其报告为已修复或自动通过 |
| Codex／Claude Code 生成流中途断开 | 等待各自原生恢复（Codex 最多 5 次流重连；CC 可回退为非流式），仍未恢复时在 CLI 退出后确认异常 | `stream_recovery`、逐次 wire／部分响应保留、未知 usage 不被清零；期限／cap／取消可提前终止 |
| 重复历史导致消息内存／磁盘过大 | 增量去重数据库已启用，旧大文件全量有序重放一致；已有崩溃与写失败恢复测试 | `artifact_save.complete`、消息库可读、CoT／轨迹导出与源码哈希对应 |
| GLM 数值思考预算 | 已从正式请求及 CLI 环境中移除；旧环境变量不再读取 | thinking=enabled、effort=max，单次 max_tokens=128000 |
| CC+GLM 连续输出触顶 | 额外同会话恢复默认 3，可显式设为 0；恢复／耗尽／cap／期限已用 Linux CC 模拟接口验证 | 正式题目是否恢复正文、工具调用和解题进展，仍须真实接口验证 |

重试是有限恢复补丁，不承诺服务端从未完成的思考断点续写；重试会增加实际用量，所有上游 usage 仍计入同一题预算。`effort=max`、thinking=enabled、单次 `max_tokens=128000` 保持；不发送数值 thinking.budget_tokens。

## 开跑前

在源码根目录安装依赖、构建镜像，并由部署用户确认 Docker 可用：

```bash
python -m pip install -r requirements.txt
docker build -f Dockerfile.agent -t code-golf-agent:latest .
docker info
docker run --rm --network none --entrypoint /bin/bash code-golf-agent:latest \
  -lc 'python --version && claude --version && codex --version'
CG_TEST_DOCKER=1 python -m unittest discover -s tests -v
```

Windows Docker Desktop 还须确认临时目录能够共享。本机默认 Windows TEMP 的只读 bind 启动超时，工作区目录正常；在 PowerShell 中可为本轮进程设置可共享目录后再运行检查与任务：

```powershell
New-Item -ItemType Directory -Force .test-tmp | Out-Null
$env:TEMP=(Resolve-Path .test-tmp).Path
$env:TMP=$env:TEMP
$env:CG_TEST_DOCKER='1'
python -m unittest discover -s tests -v
```

Linux 部署不用照搬此 Windows 绕过方式，但同样需要部署用户有权挂载宿主临时目录。若真实任务的文件系统／镜像与本机不同，必须在目标服务器复核，不能以 Windows 上的 Linux 容器检查代替。

## 三题回归入口

先复测历史三题 3、17、81，首轮单并发；7 个组合保持相同任务、目标难度、累计 cap、采样间隔和任务期限。先从历史出错的 CC+GLM、Codex+GPT、Codex+Qwen 开始，再跑其余四组。各供应商密钥仅由环境提供，不写入脚本或报告。

CC+GLM 的 Linux 命令（先安全设置 `CG_API_KEY`）：

```bash
python run.py --agent claude-code --model glm-5.3-flash \
  --api-url https://open.bigmodel.cn/api/anthropic \
  --tasks 3,17,81 --parallel 1 --target-level hard \
  --max-output-tokens 3000000 --sample-interval 20000 --timeout 28800 \
  --output-dir ../Benchmark3_Runs/2.1.4-CCGLM --dry-run
# 预览正确后，去掉 --dry-run 运行；这是付费模型调用。
```

PowerShell 使用同样参数写成一行即可；默认额外恢复 3 次，无需设置 resume 或思考预算环境变量。其他六组沿用原有协议地址、模型及凭据，避免在版本回归时同时换模型／端点。默认活动期限为 8 小时；历史错误记录使用过 4 小时，比较错误发生时刻时须明确区别。需要严格复现 2.1.2 的期限时显式用 `--timeout 14400`。

## 结束后核对

- 检查 `completion_status`、`end_reason`、`agent_exit_code`；重试耗尽仍是错误，不能因为保存了候选程序就计作正常完成。
- 显式 resume=0 时 cli_recovery 可为空；默认启用 3 次恢复时，`cli_recovery.events` 应有 `session_started`、`attempt_finished`、`resume_requested`；额外恢复不超过 3 次，持续失败最后为 `recovery_exhausted`。累计 cap／任务期限提前结束属于各自的终止原因。
- 检查 `artifact_save.complete`、`trace.json` 的 usage 完整性；中断时未报告的 usage 仍可能缺失，累计量是已观测下界。
- 整个任务目录一起归档：`messages.json` 加指定的 `messages-*.sqlite`、`trace.json`、`progress_curve.json` 和最终验证结果（不再持久化 `candidates/`、`samples/`）。采样点保留字节数、源码哈希及运行时核验字符数，不再保存各点源码。

完整可见 CoT、包含工具结果的轨迹以及字节数／源码对应关系可离线导出，见 [消息存储与导出](transcript_storage.md)。为减少重复落盘，默认不自动生成这些展开副本。
