# 2.2.0 独立判题归档与升级

2.1.4 将候选源码和进度快照移出最终结果目录。2.1.5 的独立判题仍为每次 worker 调用写一份原始输出 JSONL。2.2.0 将它们无损压缩并按 SHA-256 去重，合并成每题最多一个 `worker_outputs.sqlite`。判题记录保留原始输出大小、哈希、摘要、验证顺序及逐例结果。运行期的 worker 文件放在临时交换目录并随调用清理。

每题继续保留故障及上游错误日志，正常情况下只有 `failures.jsonl`，遇到供应商错误可另有 `upstream_errors.jsonl`。任务清单仍使用 JSONL。CoT 与工具轨迹由 `trace.json`、`messages.json` 和对应的 `messages-*.sqlite` 保存。正式解、工作目录归档、进度曲线及判题结果继续保存。

需要原始网格时，以 `external_verification.json` 中 `results` 数组的零基下标选择记录。

```bash
python -m analysis.worker_outputs /path/to/task001 --index 0 --output worker-stdout.jsonl
```

此命令用于 2.2.0 或旧版结果。导出时会核对原始输出的哈希和大小。判题验证期间使用的 Docker 隔离、原生网络恢复和 CC+GLM 默认 3 次额外 resume 沿用 2.1.5。

在服务器上传完整版源码包与校验文件，在新目录解压。

```bash
sha256sum -c code-golf-benchmark-2.2.0-src.tar.gz.sha256
tar -xzf code-golf-benchmark-2.2.0-src.tar.gz
cd code-golf-benchmark-2.2.0
python -c 'import cgbench; print(cgbench.__version__)'
```

复用原来的 Python 虚拟环境及匹配的 Docker 镜像。正式运行沿用原命令，指定新的结果目录。密钥在运行环境提供。参见 [Linux 部署指南](linux_server_guide.md)。
