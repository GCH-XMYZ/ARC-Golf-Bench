"""Code Golf Benchmark — Agent Bridge Runner (modular package).

Package split of the former monolithic run.py:

    config.py          constants / paths / prompt templates
    logging_utils.py   UTF-8 console setup + leveled log helpers + safe()
    dataset.py         dataset loading, --prompt install (per-process), startup prep
    budget.py          BudgetGate (output-token cap gate)
    progress.py        ProgressSampler (output-token → best-code-bytes curve)
    candidate_store.py engine-side raw source capture and content-addressed storage
    external_judge.py  trusted comparison with disposable input-only workers
    environments.py    Docker env builder, instruction, post-run hook
    runner.py          run_one_task (single attempt, explicit completion boundaries)
    bridge_guard.py    robust body-parse helpers (shaped 400s)
    trial_log.py       per-trial bridge-log writers + error records
    wire.py            wire walkers: tool stripping + Responses output-cap injection
    tracing.py         artifact saving (trace/messages) / bridge-log merging
    reporting.py       header / summary / dry-run / status icons
    cli.py             argparse + validation
    main.py            orchestration entry (thin sequencing)

The CLI entry point stays ``python run.py`` (thin wrapper) so every
documented command keeps working.
"""

# Keep in sync with pyproject.toml [project].version (pyproject is the
# release source of truth — do not change this on its own).
__version__ = "2.2.0"
