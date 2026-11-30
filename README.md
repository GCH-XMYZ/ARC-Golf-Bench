# GolfBench

[中文](README.zh-CN.md)

GolfBench (Code Golf Benchmark) measures how short a correct Python solution a coding agent can produce within a time and output-token budget. The agent writes a `p(grid)` function for an ARC grid transformation task. An independent judge checks the output on each test case. Correct solutions are measured in UTF-8 source bytes, with smaller solutions scoring better.

These instructions apply to GolfBench **2.2.0**.

## Requirements

- Use an x86_64 Linux host with Python 3.10 or 3.11 and Docker Engine 20.10 or later.
- Have a model ID, a compatible API base URL, and an API key. The host must be able to reach the model API. A GPU is unnecessary when using a remote API.
- Choose one coding client. Codex uses the OpenAI Responses API. Claude Code uses the Anthropic Messages API.

Install the dependencies and build the image from the repository root. The image includes CPython 3.11.9, Codex 0.150.1, and Claude Code 2.1.250.

```bash
python -m pip install -r requirements.txt
docker build -f Dockerfile.agent -t code-golf-agent:latest .
```

## Prepare the data

The `base` dataset contains the **96 tasks** used in the full run below. The `extra` dataset contains **24 additional tasks** for a [comparison set](docs/extra_selection.md). Each dataset has its own numbering. In each manifest, `task_id` is the benchmark task ID and `arc_task_id` is the original task ID.

The [base task manifest](Start_test/code_golf_selected.jsonl) maps all 96 tasks. For example, base task `001` maps to original task `256`. The importer reads Kaggle's `task256.json` and saves it as `Start_test/tasks/task001.json`.

**The public repository and release assets omit the task JSON files.** Section 2.4(b)(1) of the Google Code Golf Championship rules restricts distributing competition data to nonparticipants. The repository provides task manifests, generators, and SHA-256 checksums. Each user downloads the data from Kaggle and imports it into their local checkout. [Kaggle competition rules](https://www.kaggle.com/competitions/google-code-golf-2025/rules)

1. Sign in to Kaggle, open the [Google Code Golf Championship data page](https://www.kaggle.com/competitions/google-code-golf-2025/data), and download the full data archive. Follow the on-screen instructions if Kaggle asks you to accept the competition rules.
2. Extract the archive outside the repository, for example into `../golfbench-data/`. Locate the directory that **directly contains** the original `taskNNN.json` files. Keep the downloaded filenames and file contents intact.
3. From the repository root, run the command below. If the files are in a nested directory after extraction, point `--source` to that directory.

   ```bash
   python -m tools.install_task_data --source ../golfbench-data --original-numbering
   ```

The importer maps the original task IDs to the benchmark IDs and verifies all **120 JSON files** for `base` and `extra` before copying them. On success it prints `Verified 120 task files`. The 96 `base` files go into `Start_test/tasks/`. The full run below selects those 96 tasks. If you already have the complete 2.2.0 task data, see the [local import instructions](docs/task_data.md).

## Run all 96 base tasks

The test configuration uses `--dataset base --all` to select all base tasks. `--timeout 28800` sets an **8-hour** agent runtime limit for each task.

Preview the selection first. The dry run should print `Dataset: base (96 tasks)` and makes no model requests.

```bash
python run.py --dataset base --all --timeout 28800 --dry-run
```

Set `CG_API_KEY` in the current Bash session. The terminal hides your input as you type the key.

```bash
read -r -s -p 'Model API key: ' CG_API_KEY
printf '\n'
export CG_API_KEY
```

Choose one of the following commands for your client and replace the model ID and API base URL.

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

Run `python run.py --help` for the full list of options. See the [evaluation method](docs/evaluation.md) for judging and budget details.

## License

Original GolfBench code is licensed under the [MIT License](LICENSE). See [NOTICE](NOTICE) for the license and attribution of code derived from ARC-GEN and for other third-party sources.
