# 准备本地任务数据

仓库提交任务清单、编号映射、生成器和数据哈希。导入脚本从本地复制完整任务 JSON，保留 2.2.0 的原始字节。任务 JSON 路径已加入 Git 忽略规则。

如果已有完整的 2.2.0 源码包，可直接使用其 `Start_test` 目录。

```sh
python -m tools.install_task_data --source /path/to/code-golf-benchmark-2.2.0/Start_test
```

也可以从 [Google Code Golf Championship 数据页](https://www.kaggle.com/competitions/google-code-golf-2025/data) 获取竞赛文件，在本地解压后指定包含原始 `taskNNN.json` 的目录。脚本按清单中的原始题号映射到各套题的内部编号。

```sh
python -m tools.install_task_data --source /path/to/downloaded/tasks --original-numbering
```

导入前会校验 120 份 JSON 的 SHA-256，缺失或不同则中止。仅当完整通过校验时才复制，且不同的已有目标文件需要先由操作者另行处理。

生成器来自 [ARC-GEN](https://github.com/google/ARC-GEN)，原始题面来自 [ARC-AGI-1](https://github.com/fchollet/ARC-AGI)。竞赛下载数据的使用以其来源条款为准。重新生成样例会改变判题实例，复现实验时应使用校验通过的数据。
