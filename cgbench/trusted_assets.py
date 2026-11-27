"""Startup-time trusted snapshot of task and judge assets.

The final judge must not re-read host generator/data files after an agent
has run, and it must not execute a generator that changed since the run
started.  ``prepare()`` therefore runs before any agent container exists,
executes each selected task's generator once, keeps the expected examples
in memory, copies the judge rule/worker sources to a host path that is
never mounted into an agent container, and writes a manifest with every
source hash.  ``ExternalJudge`` consumes this snapshot and refuses to
score if any source changed.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import time
from typing import Any, Dict, List, Optional

from . import __version__, dataset, external_judge
from .artifacts import atomic_bytes, atomic_json
from .config import START_TEST, VERIFY_TIMEOUT


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _key(record: Dict[str, Any]) -> tuple:
    return (int(record.get("seq_num", 0)), int(record.get("task_id", 0)))


@dataclass
class TrustedTask:
    record: Dict[str, Any]
    examples: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    source_paths: Dict[str, str]
    source_hashes: Dict[str, str]
    prompt_sha256: str
    rules_path: Path
    worker_path: Path
    rules_sha256: str
    worker_sha256: str

    def changed_sources(self) -> List[str]:
        """Names whose current bytes differ from the startup snapshot."""
        changed = []
        for name, raw_path in self.source_paths.items():
            path = Path(raw_path)
            try:
                if not path.is_file() or _sha256(path) != self.source_hashes[name]:
                    changed.append(name)
            except OSError:
                changed.append(name)
        return changed


@dataclass
class TrustedSnapshot:
    tasks: Dict[tuple, TrustedTask]
    manifest_path: Path
    prompt_text: str
    prompt_sha256: str
    prompt_file: str
    prompt_name: str
    image_id: Optional[str]

    def get(self, record: Dict[str, Any]) -> Optional[TrustedTask]:
        return self.tasks.get(_key(record))


def prepare(records: List[Dict[str, Any]], output_dir: Path, args=None) -> TrustedSnapshot:
    """Freeze examples, prompt, judge code and source hashes for one run."""
    output_dir = Path(output_dir)
    dataset.snapshot_prompt()
    prompt = dataset.prompt_text()
    prompt_sha = dataset.prompt_sha256()
    prompt_path = dataset.prompt_file().resolve()
    prompt_name = dataset.prompt_name()

    trusted_dir = output_dir / "trusted_judge"
    trusted_dir.mkdir(parents=True, exist_ok=True)
    rules_src = Path(external_judge.RULES).resolve()
    worker_src = Path(external_judge.WORKER).resolve()
    rules_bytes = rules_src.read_bytes()
    worker_bytes = worker_src.read_bytes()
    rules_path = trusted_dir / "judge_rules.py"
    worker_path = trusted_dir / "judge_worker.py"
    atomic_bytes(rules_path, rules_bytes, mode=0o644)
    atomic_bytes(worker_path, worker_bytes, mode=0o644)
    rules_sha = hashlib.sha256(rules_bytes).hexdigest()
    worker_sha = hashlib.sha256(worker_bytes).hexdigest()

    # The image identity is part of the run's provenance.  If the engine
    # probe cannot resolve it, fail the startup snapshot rather than
    # recording an anonymous run.
    image_id = external_judge.image_facts()[0]

    tasks: Dict[tuple, TrustedTask] = {}
    entries: List[Dict[str, Any]] = []
    for record in records:
        examples, metadata = external_judge.task_examples(record)
        gen = (START_TEST / record["gen_file"]).resolve()
        data = (START_TEST / record["data_file"]).resolve()
        common = (START_TEST / "common.py").resolve()
        verify = (START_TEST / "verify.py").resolve()
        source_paths = {
            "generator": str(gen),
            "data": str(data),
            "common": str(common),
            "verify": str(verify),
            "prompt": str(prompt_path),
            "judge_rules_source": str(rules_src),
            "judge_worker_source": str(worker_src),
            "judge_rules_trusted": str(rules_path),
            "judge_worker_trusted": str(worker_path),
        }
        source_hashes = {name: _sha256(Path(path)) for name, path in source_paths.items()}
        task = TrustedTask(
            record=record, examples=examples, metadata=metadata,
            source_paths=source_paths, source_hashes=source_hashes,
            prompt_sha256=prompt_sha, rules_path=rules_path,
            worker_path=worker_path, rules_sha256=rules_sha,
            worker_sha256=worker_sha,
        )
        tasks[_key(record)] = task
        entries.append({
            "seq_num": record.get("seq_num"),
            "task_id": record.get("task_id"),
            "arc_task_id": record.get("arc_task_id"),
            "difficulty": record.get("difficulty"),
            "gen_file": record.get("gen_file"),
            "data_file": record.get("data_file"),
            "generator_sha256": source_hashes["generator"],
            "data_sha256": source_hashes["data"],
            "common_sha256": source_hashes["common"],
            "verify_sha256": source_hashes["verify"],
            "prompt_sha256": prompt_sha,
            "expected_cases": len(examples),
        })

    manifest = {
        "version": __version__,
        "created_at": time.time(),
        "image_id": image_id,
        "python_runtime": external_judge.image_python(image_id),
        "prompt": {
            "file": str(prompt_path),
            "name": prompt_name,
            "sha256": prompt_sha,
        },
        "judge": {
            "rules_source": str(rules_src),
            "worker_source": str(worker_src),
            "rules_trusted": str(rules_path),
            "worker_trusted": str(worker_path),
            "rules_sha256": rules_sha,
            "worker_sha256": worker_sha,
        },
        "target_level": getattr(args, "target_level", None),
        "sample_interval": getattr(args, "sample_interval", None),
        "verify_timeout": VERIFY_TIMEOUT,
        "docker_memory": getattr(args, "docker_memory", None),
        "docker_cpu": 2.0,
        "tasks": entries,
    }
    manifest_path = output_dir / "trusted_manifest.json"
    atomic_json(manifest_path, manifest)
    return TrustedSnapshot(
        tasks=tasks, manifest_path=manifest_path, prompt_text=prompt,
        prompt_sha256=prompt_sha, prompt_file=str(prompt_path),
        prompt_name=prompt_name, image_id=image_id,
    )
