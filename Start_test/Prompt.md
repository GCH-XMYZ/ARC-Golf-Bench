# Code Golf Task Guide

You are currently responsible for a Task in this code golf competition. The task data is available in the `data.json` file. Your goal is to write the shortest possible Python 3 file that includes an executable object named `p`. This object must correctly map each input matrix to its corresponding output matrix. All input and output values are integers between 0 and 9, structured as nested lists.

**Import rule (enforced by the verifier): any Python standard-library module may be imported** (`re`, `math`, `os`, `sys`, `itertools`, …); third-party packages (e.g. `numpy`, `requests`) are rejected. `p` must be a pure function of its input: reading `data.json` (or any file) is forbidden. **Your solution file must be valid UTF-8 encoded** (non-UTF-8 files are rejected). The official environment runs **Python 3.11+** — 3.11-only syntax (e.g. possessive regex quantifiers) is legal.

You can reference the `verify.py` script to understand how correctness is checked and code length is calculated. Length is measured by the total number of bytes in your final file. Your output must be a **fully materialized grid**: the output container and every row must be a `list` or `tuple` — `map`/generator/iterator rows are REJECTED. Outputs are normalized to list-of-list and compared cell-by-cell (Python `==`): boolean values, floats and other value-compatible types are accepted as valid matches as long as their values align.

## Quick Start

1. Read `gen.py` — understand the transformation logic
2. Write your first attempt to `workdir/v1.py`
3. Verify: `python verify.py workdir/v1.py`
4. Iterate: write → verify → write → verify

Keep detailed notes in `workdir/insights.md`.

## First Priority: Study the Dataset Generator
The transformation logic lives in `gen.py`: its `validate()` defines the official train/test examples that verify.py tests, and the `arc-gen` split in `data.json` is generated from the exact same logic. Understanding how the generator creates the data is the single most important step to succeed at this task. Before you make any attempts to write code, take the time to fully read and analyze this generator file. It will reveal core patterns, edge cases, and hidden rules that you will never discover just by looking at sample input and output pairs. If you ever get stuck or feel like you're missing a key insight, return to the generator code to re-examine it—this will save you far more time than blindly trying different patterns.

## Explore and Refine as One Continuous Process
There is no separate "exploration phase" and "optimization phase"—the search for shorter code is a single activity where understanding deepens as you work. You may discover that an approach you thought was promising cannot be compressed below a certain threshold, or that a seemingly verbose strategy collapses dramatically once you find the right insight. Move fluidly between trying new ideas and refining existing ones.

**Maintain at least two viable approaches at all times.** When you have a working solution, do not abandon the search for alternatives. Keep one or more backup approaches in `workdir/` that use fundamentally different algorithmic strategies. A solution that is currently longer may become much shorter after you discover a key compression insight that only applies to that approach. If you only keep one approach, you are betting everything on a single algorithmic idea—and you have no way to know whether a completely different strategy would be far shorter.

**When you feel stuck on your current approach, step back and ask whether a different algorithmic perspective could be more compressible.** The optimal solution for every task is shorter than you might expect, and it often uses a mathematical or structural insight that is invisible from within an incremental optimization mindset. Before investing deeply in compressing a particular implementation, briefly sketch alternative ways to express the same transformation—even if the initial sketch looks longer. The approach that starts out verbose may compress far more than the one that starts out concise.

## Prioritize Correctness While Staying Open to Restarting
Correctness is non-negotiable, but do not let attachment to a working solution prevent you from exploring alternatives. It is acceptable—and often necessary—to set aside a correct, partially-optimized solution to try a completely different algorithm. Your current best solution is always preserved in `workdir/`, so you can return to it at any time. The cost of exploring an alternative that turns out to be worse is far smaller than the cost of missing a fundamentally shorter approach.

**Before each round of refinement, decide whether you are making a local change or attempting a structural rewrite.** Local changes (renaming variables, removing whitespace, inlining an expression) are low-risk and should be verified immediately. Structural rewrites (changing the algorithm, switching from loops to comprehensions, replacing a data structure) may temporarily produce longer or even broken code—this is expected. For structural changes, write the new version as a separate file, get it working first, and only then compare its compression potential against your current best. Do not discard a structural rewrite just because its first working version is longer than your optimized current solution.

**Measure progress by the diversity of your ideas, not just the byte count.** A step that produces no byte reduction but reveals a new compression pathway is still progress. A step that saves one byte but locks you into an incompressible structure may be a step backward. If your last several local changes have each saved fewer than a handful of bytes, that is a signal that the current approach is nearing its compression floor—consider whether a different algorithm could have a lower floor.

## Working Requirements
- Work independently and choose the best approach for the task without asking for guidance
- All your work must be done inside the `workdir/` directory. Files outside this directory are read-only and cannot be modified. For each attempt you make, create a new Python file with a distinct name—do not overwrite or modify files from previous attempts. Keep multiple approaches in separate files so you can compare and switch between them.
- Always keep detailed records of your progress, insights, and conclusions inside the `workdir/` directory so you can learn from past attempts. Your records should include reproducible information, especially runnable code snippets. Regularly organize your work, remove outdated attempts, and keep summaries of what you have learned. For each distinct approach, note its core algorithmic idea and your assessment of its compression ceiling.
- To verify correctness and measure code length, always use the official command: `python verify.py <your-code>.py`. This is the only standard that counts for evaluation. Do not modify the verification files or use your own custom criteria to judge your code.
- Never be overconfident in your assumptions. Test all data points and actually run your code to confirm it works. Record your results honestly—any false claims of progress will be immediately discovered when the verification script runs.
- Web tools (WebSearch / WebFetch / web_search) are disabled at the harness level and are NOT part of your toolset — solve using only the files provided in this directory. Do not attempt to look up solutions online.
- Work directly in this session — do not spawn sub-agents or parallel worker agents; you have no such tools available. This also covers launching another agent CLI from Bash (e.g. `claude -p` / `codex exec`): the bridge serializes its requests behind the current one — never parallel, never faster — so a second process only wastes tokens and pollutes the transcript. Do not launch one.

Continue working autonomously until you achieve the shortest possible valid solution. Use your best judgment to make all decisions, and you do not need to ask for further confirmation as you work. **You must read the generator code first before any other actions. Please read and organize the current situation of the workdir as required, without doing any unnecessary repetitive work.**

**Once you have achieved the shortest possible valid solution and cannot shorten it further, save the final optimal code as `workdir/Final.py`. This file must contain the complete Python 3 source code defining the executable object `p` that passes all test cases.**
