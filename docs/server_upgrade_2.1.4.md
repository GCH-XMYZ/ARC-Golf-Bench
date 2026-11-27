# 从已运行的 2.1.3 升级到 2.1.4

上传 `code-golf-benchmark-2.1.4-src.tar.gz` 和同名 `.sha256` 文件即可。源码包包括任务数据、提示、判题实现、测试和分析工具，不包括模型凭据、虚拟环境、运行结果或 Docker 镜像。

## 1. 校验并解压到新目录

在两个上传文件所在目录执行。下面的 `release-2.1.4` 应是新目录；不要覆盖正在运行的旧源码或采集目录。

```bash
sha256sum -c code-golf-benchmark-2.1.4-src.tar.gz.sha256
mkdir release-2.1.4
tar -xzf code-golf-benchmark-2.1.4-src.tar.gz -C release-2.1.4
cd release-2.1.4/code-golf-benchmark-2.1.4
```

旧任务可以继续使用旧目录。新任务从新目录启动，两版结果分开保存。

## 2. 宿主 Python 环境可复用

2.1.4 的 `requirements.txt` 与 2.1.3 完全相同。激活原来成功运行的虚拟环境即可，不必删除或重建；将下面路径换成实际路径。

```bash
source /path/to/existing/.venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

已有依赖满足要求时，安装命令不会要求重新安装全部包。若使用 `code-golf-bench` 这个已安装的入口，需在新目录执行 `python -m pip install -e .` 更新入口指向；继续使用 `python run.py` 则直接从新源码运行。

## 3. 原有正确镜像无需重建

已逐字节确认：`Dockerfile.agent`、`examples/minimal_agent.py` 和 `.dockerignore` 与 2.1.3 一致。这次断流恢复、resume 提示与默认值、结果存储修改均在宿主代码／启动命令中。可继续使用原来完整构建的 `code-golf-agent:latest`。

```bash
docker info
docker run --rm --network none --entrypoint /bin/bash code-golf-agent:latest \
  -lc 'python --version && claude --version && codex --version'
```

应为容器 CPython 3.11.9、Claude Code 2.1.250、Codex 0.150.1。若镜像缺失、版本不符，或原镜像曾被其他构建覆盖，再执行：

```bash
bash docker-build-on-server.sh
```

如果之前使用自定义镜像标签，先确认 `CODE_GOLF_IMAGE` 指向该正确镜像；上面的版本检查也应替换为相应标签。宿主直接安装的 `claude`／`codex` 不参与正式 Docker 任务，不需要为本次升级而更新。

## 4. 明确恢复配置与源码版本

框架内置默认每题最多额外 resume 3 次，正常部署不需要设置任何 resume 或思考预算环境变量。只有刻意做其他恢复次数的对照时，才使用可选覆盖。若旧终端曾设置 resume=0，可取消旧覆盖以使用内置默认值。

```bash
python -c 'import cgbench; from cgbench.config import GLM_CC_TRUNCATION_RESUMES; print(cgbench.__version__); print(cgbench.__file__); print("max extra resumes:", GLM_CC_TRUNCATION_RESUMES)'
```

确认版本为 2.1.4、源码路径位于新解压目录、恢复上限为 3。GLM 只发送 thinking=enabled、effort=max 及单次输出上限，不发送未被可靠执行的数值思考预算，也不注入 MAX_THINKING_TOKENS；遗留 CG_GLM_THINKING_BUDGET 已不再读取。两种 CLI 的原生网络恢复等待默认开启；CC+GLM 的额外输出截断恢复默认 3 次，预算与期限不重置。

API 地址、模型名和凭据继续沿用原有设置，不需要重新申请密钥。凭据通过当前进程的 `CG_API_KEY` 或原有安全方式提供，不写进源码或升级文档。

## 5. 服务器上执行本地与 Docker 回归

这些测试使用模拟接口和临时容器，不调用付费模型。回归需要能够访问本机 loopback；下例把本机地址加入代理绕过列表，子进程使用当前新源码。

```bash
NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost,::1" \
PYTHONPATH="$PWD" CG_TEST_DOCKER=1 \
python -m unittest discover -s tests -v
```

确认测试通过，并查看 Docker 集成检查是否因镜像不可用而被跳过。本地已完成的 Windows CLI 与模拟接口验证不替代这一步 Linux 部署验收。

## 6. 新一轮运行

沿用原来的模型、协议地址、任务列表和并行设置，从新目录启动 `python run.py`。先附加 `--dry-run` 核对配置；该预览不调用模型。

- 仍显式传入 `--max-output-tokens 3000000 --timeout 14400`，保持 3M／4h 条件；省略 `--timeout` 时源码默认是 8 小时。
- 使用新的输出目录，例如 `../Result-2.1.4/CCGLM_Test1`，与历史 2.1.3 数据分开。
- 触发 resume 时，`agent_stderr.txt` 有清晰提示；每题结果行与最终汇总展示次数／上限及耗尽状态，结构化结果保留 `cli_recovery`。
- 最终结果不再保存 `candidates/`、`samples/`；最终解、工作区归档、消息库、trace、进度指标和其他验证结果继续保存。
- 归档时把 `messages.json` 及其指定的 SQLite、trace 和其他结果一起保存。离线轨迹恢复不等于自动恢复原 CLI 会话。
