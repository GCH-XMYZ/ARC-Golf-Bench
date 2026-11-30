# GolfBench

[English](README.en.md)

GolfBench（Code Golf Benchmark）评测编码 Agent 在给定时间和输出 token 预算内，能把正确的 Python 解写到多短。Agent 为 ARC 矩阵变换题编写 `p(grid)` 函数，独立判题器逐例核对输出。通过判题的解按源码的 UTF-8 字节数计量，字节数越小越好。

以下说明适用于 GolfBench **2.2.0**。

## 运行要求

- 建议使用 x86_64 Linux，安装 Python 3.10 或 3.11 和 Docker Engine 20.10 或更高版本。
- 准备模型 ID、兼容的 API 基地址和 API 密钥。宿主机需要能访问模型 API。使用远程 API 时，宿主机无需 GPU。
- 选择一个编码客户端。Codex 使用 OpenAI Responses 接口，Claude Code 使用 Anthropic Messages 接口。

从仓库根目录安装依赖并构建镜像。镜像内置 CPython 3.11.9、Codex 0.150.1 和 Claude Code 2.1.250。

```bash
python -m pip install -r requirements.txt
docker build -f Dockerfile.agent -t code-golf-agent:latest .
```

## 数据准备

`base` 包含 **96 题**，用于下文的完整测试。`extra` 包含另外 **24 题**，用于[选题对照](docs/extra_selection.md)。两个任务集分别编号。各清单中的 `task_id` 是内部题号，`arc_task_id` 是原始题号。

[base 题目清单](Start_test/code_golf_selected.jsonl)列出了全部 96 题的对应关系。例如，base 内部题号 `001` 对应原始题号 `256`。导入器读取 Kaggle 的 `task256.json`，将其保存为 `Start_test/tasks/task001.json`。

**公开仓库和发布附件不包含题目 JSON。** Google Code Golf Championship 的竞赛规则第 2.4(b)(1) 节限制向非参赛方分发竞赛数据。仓库提供任务清单、生成器和 SHA-256 校验值。数据由使用者从 Kaggle 下载，再导入本地副本。[Kaggle 竞赛规则](https://www.kaggle.com/competitions/google-code-golf-2025/rules)

1. 登录 Kaggle，打开 [Google Code Golf Championship 数据页](https://www.kaggle.com/competitions/google-code-golf-2025/data)并下载完整数据压缩包。如果 Kaggle 提示接受竞赛规则，请按页面提示操作。
2. 将压缩包解压到仓库外，例如 `../golfbench-data/`。找到**直接包含**原始 `taskNNN.json` 文件的目录。保留下载文件的原始文件名和内容。
3. 在仓库根目录运行下列命令。若 JSON 位于解压后的子目录，把 `--source` 改为那个子目录。

   ```bash
   python -m tools.install_task_data --source ../golfbench-data --original-numbering
   ```

导入器按清单映射原始题号，校验 `base` 和 `extra` 的全部 **120 份** JSON 后再复制。成功时会显示 `Verified 120 task files`，其中 `base` 的 96 份文件位于 `Start_test/tasks/`。下文的全量命令仅运行这 96 道 base 题。若已有完整的 2.2.0 任务数据，可按[数据导入指南](docs/task_data.md)从本地导入。

## 运行 base 全部 96 题

测试配置使用 `--dataset base --all` 选择全量题目，`--timeout 28800` 将每题的 Agent 运行时限设为 **8 小时**。

先预检选题，预期显示 `Dataset: base (96 tasks)`。预检不发起模型请求。

```bash
python run.py --dataset base --all --timeout 28800 --dry-run
```

在当前 Bash 会话中设置 `CG_API_KEY`。输入密钥时终端不回显。

```bash
read -r -s -p 'Model API key: ' CG_API_KEY
printf '\n'
export CG_API_KEY
```

按客户端选择以下一条命令，并替换模型 ID 和 API 基地址。

**Codex + Responses**

```bash
python run.py --dataset base --all --timeout 28800 \
  --agent codex --model MODEL_ID --api-url RESPONSES_BASE_URL \
  --output-dir ../golfbench-runs/base96-codex
```

**Claude Code + Messages**

```bash
python run.py --dataset base --all --timeout 28800 \
  --agent claude-code --model MODEL_ID --api-url MESSAGES_BASE_URL \
  --output-dir ../golfbench-runs/base96-claude
```

其余参数见 `python run.py --help`，判题和预算口径见[评测方法](docs/evaluation.md)。

## 许可

GolfBench 自有代码采用 [MIT 许可](LICENSE)。ARC-GEN 派生代码的许可和第三方来源见 [NOTICE](NOTICE)。
