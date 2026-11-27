"""Smoke tests for the cgbench package + the Start_test/verify.py helpers.

Zero third-party dependencies (unittest only) so this runs on any box
without a third-party proxy layer installed.  Covers the pure logic the
benchmark depends on: the output-token cap gate state machine, the
architecture-level spawn-tool stripping (subagents disabled), verify.py's
normalization / integrity check, and the runner's pure helpers.

Run:  python -m unittest tests.test_cgbench_smoke -v
"""

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# ── verify.py imports `from gen import validate` at module top and
#    exits(2) when gen is missing — stub it out for pure-function tests.
sys.modules["gen"] = types.SimpleNamespace(validate=lambda: {})

_VSPEC = importlib.util.spec_from_file_location(
    "verify_under_test", str(REPO_ROOT / "Start_test" / "verify.py"))
_VERIFY = importlib.util.module_from_spec(_VSPEC)
_VSPEC.loader.exec_module(_VERIFY)


class TestOutputCapGate(unittest.TestCase):
    """Output-token cap gate (BudgetGate) — grace/cutoff order, and the
    key 2026-08-31 semantic: only COMPLETION tokens count, prompt tokens
    never trip the gate.  (The BudgetModel Model-wrapper test carrier
    was removed 2026-09-01 — the production gate is tested directly;
    its grace/cutoff is additionally covered end-to-end through the
    proxy by TestProxyOutputCap.)"""

    def _gate(self, cap=1000):
        from cgbench.budget import BudgetGate
        return BudgetGate(cap)

    def test_grace_then_cutoff_on_completion_tokens(self):
        g = self._gate(cap=1000)
        # decide() runs before each forward, add_usage() after the
        # stream — the cumulative 1200 trips only on the 3rd decision
        self.assertEqual(g.decide(), "ok")
        g.add_usage(0, 600)
        self.assertEqual(g.decide(), "ok")
        g.add_usage(0, 600)
        # 1200 >= 1000 → first over-cap is the synthetic grace turn
        self.assertEqual(g.decide(), "grace")
        # grace already given → hard cutoff
        self.assertEqual(g.decide(), "cutoff")
        self.assertTrue(g.exceeded)

    def test_prompt_tokens_never_trip_the_gate(self):
        """The cap is on OUTPUT tokens only — prompt usage (which just
        grows with the conversation) must not force an early cutoff."""
        g = self._gate(cap=1000)
        for _ in range(5):
            g.add_usage(600, 0)
        # cumulative prompt = 3000 >= 1000, but completion = 0 → still ok
        self.assertFalse(g.exceeded)
        self.assertEqual(g.decide(), "ok")


class TestProgressSampler(unittest.TestCase):
    """ProgressSampler — interval-boundary sampling + VERIFIED point
    assembly (mid-run samples run verify.py on candidates in ascending
    size order; the immutability cache avoids re-verifying)."""

    class _FakeEnv:
        def __init__(self, stdout="", returncode=0, verify_results=None):
            self._stdout = stdout
            self.returncode = returncode
            #: filename → passed (default True)
            self.verify_results = verify_results or {}
            self.exec_calls = []
            self.verify_calls = []

        async def exec(self, cmd, **kwargs):
            self.exec_calls.append(cmd)
            if cmd and cmd[0] == "python" and len(cmd) > 2 and cmd[1] == "-c":
                if "# cgbench-snapshot-cleanup" in cmd[2]:
                    return types.SimpleNamespace(returncode=0, stdout="", stderr="")
                if "# cgbench-snapshot" in cmd[2]:
                    import hashlib
                    from tests.test_cgbench_smoke import fixture_stat_records as _parse_stat_records
                    files = _parse_stat_records(self._stdout)
                    for f in files:
                        f["sha256"] = hashlib.sha256(repr(f).encode()).hexdigest()
                        f["snapshot_path"] = "/tmp/cg-sample-fake/" + f["file"]
                    return types.SimpleNamespace(returncode=self.returncode,
                        stdout=json.dumps({"root": "/tmp/cg-sample-fake", "files": files}), stderr="")
            if cmd and cmd[0] == "python" and "verify.py" in cmd[1]:
                # verify.py <candidate> → returncode 0/1 by filename
                self.verify_calls.append(cmd)
                fname = cmd[2].rsplit("/", 1)[-1]
                rc = 0 if self.verify_results.get(fname, True) else 1
                return types.SimpleNamespace(returncode=rc, stdout="",
                                             stderr="")
            return types.SimpleNamespace(returncode=self.returncode,
                                         stdout=self._stdout, stderr="")

    def _sampler(self, env, interval=20000):
        from cgbench.progress import ProgressSampler
        from cgbench.artifacts import atomic_bytes
        from tests.test_cgbench_smoke import fixture_stat_records as _parse_stat_records
        from unittest import mock
        import tempfile,hashlib
        from pathlib import Path
        directory=tempfile.TemporaryDirectory();self.addCleanup(directory.cleanup)
        folder=Path(directory.name);cache={}
        async def capture(container,root,**kwargs):
            if container.returncode:raise RuntimeError('fixture engine archive read failed')
            files=_parse_stat_records(container._stdout)
            for row in files:
                seed=(row['file']+str(row['mtime'])).encode()
                data=(seed*((row['bytes']//len(seed))+1))[:row['bytes']]
                row['sha256']=hashlib.sha256(data).hexdigest();row['artifact']='candidates/'+row['sha256']+'.py'
                atomic_bytes(root/row['artifact'],data)
            return {'files':files,'skipped':[],'started_at':1,'finished_at':2}
        async def verify(candidate):
            digest=candidate['sha256']
            if digest not in cache:
                env.verify_calls.append(['external','candidate',candidate['file']])
                cache[digest]={'passed':env.verify_results.get(candidate['file'],True)}
            return cache[digest]
        env.external_judge=types.SimpleNamespace(verify=verify)
        patch=mock.patch('cgbench.progress.capture',new=capture);patch.start();self.addCleanup(patch.stop)
        return ProgressSampler(env,'/workspace',interval=interval,artifact_dir=folder)



    def test_sample_at_boundary(self):
        import asyncio
        env = self._FakeEnv("120 1 v1.py\0" "90 2 Final.py\0")
        s = self._sampler(env, interval=20000)
        # below the first boundary → no sample
        self.assertFalse(asyncio.run(s.sample_if_due(10000)))
        self.assertEqual(s.points, [])
        # crossing 20000 → one sample; ascending verify: Final.py (90B,
        # shortest) verified first and passes → best = Final.py; the
        # longer v1.py needs no verification
        self.assertTrue(asyncio.run(s.sample_if_due(25000)))
        self.assertEqual(len(s.points), 1)
        p = s.points[0]
        self.assertEqual(p["output_tokens"], 25000)
        self.assertEqual(p["best_bytes"], 90)
        self.assertEqual(p["best_file"], "Final.py")
        self.assertEqual(p["n_files"], 2)
        self.assertEqual(p["n_verified"], 1)
        self.assertEqual(p["n_unverified"], 1)
        self.assertEqual(len(env.verify_calls), 1)
        # same boundary crossed again → no duplicate sample
        self.assertFalse(asyncio.run(s.sample_if_due(26000)))
        self.assertEqual(len(s.points), 1)

    def test_broken_shortest_skipped(self):
        """A broken SHORT file must not win: verify in ascending order,
        the shortest PASSING candidate is the best (the post-run hook
        salvages the same way)."""
        import asyncio
        env = self._FakeEnv("30 1 broken.py\0" "120 2 v1.py\0",
                            verify_results={"broken.py": False})
        s = self._sampler(env, interval=20000)
        asyncio.run(s.sample_if_due(21000))
        p = s.points[0]
        self.assertEqual(p["best_bytes"], 120)
        self.assertEqual(p["best_file"], "v1.py")
        self.assertEqual(p["n_verified"], 2)

    def test_verify_cache_avoids_reverification(self):
        """Candidates are immutable → verified once; a size OR mtime
        change (Final.py updated in place) re-verifies."""
        import asyncio
        env = self._FakeEnv("120 1 v1.py\0" "90 2 Final.py\0")
        s = self._sampler(env, interval=20000)
        asyncio.run(s.sample_if_due(21000))
        n_v = len(env.verify_calls)
        self.assertEqual(n_v, 1)  # only the shortest (Final.py) needed
        # next boundary, same files → cached, no new verifies
        asyncio.run(s.sample_if_due(41000))
        self.assertEqual(len(env.verify_calls), n_v)
        # Final.py rewritten with the SAME byte count → mtime mismatch
        # (in-place overwrite, e.g. a same-length golf) → re-verify
        env._stdout = "120 1 v1.py\0" "90 3 Final.py\0"
        asyncio.run(s.sample_if_due(61000))
        self.assertEqual(len(env.verify_calls), n_v + 1)
        self.assertEqual(s.points[-1]["best_bytes"], 90)

    def test_multiple_boundaries_single_sample(self):
        """One response crossing several boundaries records ONE sample at
        the observed token count (intermediate states unknowable)."""
        import asyncio
        env = self._FakeEnv("50 1 v1.py\0")
        s = self._sampler(env, interval=20000)
        asyncio.run(s.sample_if_due(52000))  # crosses 20000 AND 40000
        self.assertEqual(len(s.points), 1)
        self.assertEqual(s.points[0]["output_tokens"], 52000)
        # next boundary is 60000
        self.assertFalse(asyncio.run(s.sample_if_due(59000)))
        self.assertTrue(asyncio.run(s.sample_if_due(61000)))

    def test_empty_workdir_records_null_point(self):
        import asyncio
        env = self._FakeEnv("")  # no .py files
        s = self._sampler(env, interval=20000)
        asyncio.run(s.sample_if_due(21000))
        self.assertEqual(s.points[0]["best_bytes"], None)
        self.assertEqual(s.points[0]["n_files"], 0)
        self.assertEqual(env.verify_calls, [])

    def test_exec_failure_recorded_without_raising(self):
        import asyncio
        env = self._FakeEnv("")

        async def _boom(cmd, **kwargs):
            raise RuntimeError("docker dead")

        env.returncode = 1  # engine extraction failure, not an agent-owned exec
        s = self._sampler(env, interval=20000)
        asyncio.run(s.sample_if_due(21000))  # must not raise
        self.assertEqual(s.sample_errors, 1)
        self.assertEqual(s.points[0]["best_bytes"], None)

    def test_finalize_appends_verified_end_point(self):
        import asyncio
        env = self._FakeEnv("120 1 v1.py\0")
        s = self._sampler(env, interval=20000)
        asyncio.run(s.sample_if_due(21000))
        s.finalize(51000, {"passed": True, "code_bytes": 88,
                           "salvaged": False, "best_file": "Final.py"})
        last = s.points[-1]
        self.assertEqual(last["output_tokens"], 51000)
        self.assertEqual(last["best_bytes"], 88)
        self.assertEqual(last["best_file"], "Final.py")
        self.assertEqual(last["source"], "post-run-verify")
        # the end point carries NO file-scan statistics (2026-09-01)
        self.assertNotIn("n_files", last)
        self.assertNotIn("n_verified", last)
        self.assertNotIn("n_unverified", last)
        # same token count → deduped (the hook only runs once)
        s.finalize(51000, {"passed": False, "code_bytes": 0,
                           "salvaged": False, "error": "no good"})
        self.assertEqual(len(s.points), 2)
        self.assertEqual(s.points[-1]["source"], "post-run-verify")
        # a failed run at a NEW token count → failure source, best None
        s.finalize(61000, {"passed": False, "code_bytes": 0,
                           "salvaged": False, "error": "no good"})
        self.assertEqual(s.points[-1]["source"], "post-run-failed")
        self.assertIsNone(s.points[-1]["best_bytes"])
        # anytime metric excludes the post-run end point (it is not
        # "reachable during the run"); final_bytes holds it separately
        sm = s.summary()
        self.assertEqual(sm["best_anytime_bytes"], 120)
        self.assertEqual(sm["final_bytes"], 88)

    def test_finalize_not_suppressed_by_sampled_point_at_same_x(self):
        """2026-09-01 regression: when the LAST response crossed a
        boundary (sample recorded at the FINAL token count — the common
        natural/cap end), the post-run endpoint used to be deduped away:
        final_bytes stayed None and the curve lost its authoritative
        end point (source / best_file)."""
        import asyncio
        env = self._FakeEnv("120 1 v1.py\0")
        s = self._sampler(env, interval=20000)
        # The final response pushes the cumulative count past the
        # boundary AND ends the run — the sampled point sits exactly at
        # the count finalize() later receives.
        asyncio.run(s.sample_if_due(20500))
        s.finalize(20500, {"passed": True, "code_bytes": 88,
                           "salvaged": False, "best_file": "Final.py"})
        self.assertEqual(len(s.points), 2)
        last = s.points[-1]
        self.assertEqual(last["output_tokens"], 20500)
        self.assertEqual(last["best_bytes"], 88)
        self.assertEqual(last["best_file"], "Final.py")
        self.assertEqual(last["source"], "post-run-verify")
        sm = s.summary()
        self.assertEqual(sm["final_bytes"], 88)
        # repeated finalize at the same x → still deduped (hook re-run)
        s.finalize(20500, {"passed": True, "code_bytes": 88,
                           "salvaged": False, "best_file": "Final.py"})
        self.assertEqual(len(s.points), 2)

    def test_interval_zero_disables_sampling(self):
        import asyncio
        env = self._FakeEnv("50 1 v1.py\0")
        s = self._sampler(env, interval=0)
        self.assertFalse(asyncio.run(s.sample_if_due(99999)))
        self.assertEqual(s.points, [])


class TestSalvageNoPassingCandidates(unittest.TestCase):
    """_salvage_docker_solutions with candidates that ALL fail verify —
    the once-NameError path (2026-09-01 fix): the "none passed verify"
    message referenced an undefined ``py_files`` and aborted the whole
    post-run hook (crash-salvage promise broken) instead of returning
    the partial result."""

    class _FakeEnv:
        def __init__(self, scan_stdout):
            self._scan_stdout = scan_stdout
            self.exec_calls = []

        async def exec(self, cmd, **kwargs):
            self.exec_calls.append(cmd)
            if cmd and cmd[0] == "python":
                # every verify.py run fails (returncode 1)
                return types.SimpleNamespace(returncode=1, stdout="",
                                             stderr="")
            return types.SimpleNamespace(returncode=0,
                                         stdout=self._scan_stdout,
                                         stderr="")







class TestPostRunHookGuard(unittest.TestCase):
    """docker_post_run_hook must NEVER raise: the
    runner destroys the container right after the hook, so an escaping
    exception would destroy the agent's workdir unharvested.  An
    unexpected failure inside the hook becomes a partial hook result,
    and the forensic workdir tarball is taken FIRST."""

    class _Sample:
        metadata = {"task_id": 1, "seq_num": 1, "difficulty": "easy"}

    def _mk_outcome(self, rc=0):
        # NOTE: not named `_outcome` — unittest.TestCase.run() installs
        # its own `self._outcome` (_Outcome) instance attribute during
        # execution, shadowing any method of that name.
        return type("O", (), {"output": "x",
                              "metrics": {"returncode": rc,
                                          "agent_timed_out": False,
                                          "agent_stderr": "",
                                          "egress_firewall": "active"}})()

    def test_hook_never_raises_on_impl_exception(self):
        import asyncio
        import tempfile
        from pathlib import Path
        from unittest import mock
        from cgbench.environments import docker_post_run_hook

        async def _go():
            with tempfile.TemporaryDirectory() as td:
                with mock.patch(
                        "cgbench.environments._docker_post_run_hook_impl",
                        side_effect=RuntimeError("boom")):
                    result = await docker_post_run_hook(
                        object(), self._mk_outcome(), self._Sample(),
                        Path(td))
                self.assertIsNone(result)  # never raises, no return value
                # a partial hook result is written best-effort (the
                # output dir may not exist — the write is guarded)
                hr = Path(td) / "task001" / "hook_result.json"
                if hr.exists():
                    rec = json.loads(hr.read_text(encoding="utf-8"))
                    self.assertFalse(rec["passed"])
                    self.assertIn("post-run hook failed", rec["error"])

        asyncio.run(_go())

    def test_hook_snapshots_workdir_first(self):
        import asyncio,tempfile
        from pathlib import Path
        from unittest import mock
        from cgbench.environments import docker_post_run_hook
        events=[]
        async def freeze():events.append('freeze');return {'ok':True}
        async def capture(env,root,**kwargs):
            events.append('archive');(root/'workdir.tar.gz').write_bytes(b'archive')
            return {'files':[],'skipped':[]}
        async def run():
            env=types.SimpleNamespace(freeze=freeze)
            with tempfile.TemporaryDirectory() as directory, mock.patch('cgbench.candidate_store.capture',new=capture):
                await docker_post_run_hook(env,self._mk_outcome(),self._Sample(),Path(directory))
                result=json.loads((Path(directory)/'task001/hook_result.json').read_text(encoding='utf8'))
                self.assertFalse(result['passed']);self.assertEqual(events,['freeze','archive'])
                self.assertIn('No .py files',result['error'])
        asyncio.run(run())


class TestInstructionHints(unittest.TestCase):
    """build_instruction_hints — the target/sampling hint block appended
    to every task instruction (regression: it was once called without
    ever being defined, crashing every task with NameError)."""

    def test_hints_present(self):
        from cgbench.environments import build_instruction_hints
        h = build_instruction_hints(
            target_level="hard", target_chars=93, sample_interval=2000)
        self.assertIn("93 bytes", h)
        self.assertIn("hard", h)
        self.assertIn("2,000", h)  # _SAMPLING_HINT thousands-separated format
        self.assertIn("Final.py", h)
        self.assertNotIn("BUDGET", h)  # budget warning removed entirely

    def test_hints_empty_when_unset(self):
        from cgbench.environments import build_instruction_hints
        self.assertEqual(build_instruction_hints(), "")


class TestVerifyHelpers(unittest.TestCase):
    """verify.py's pure helpers: normalization + data.json integrity."""

    def test_normalize_grid(self):
        n = _VERIFY.normalize_grid
        # None / scalar → (None, False), never a crash
        self.assertEqual(n(None), (None, False))
        self.assertEqual(n(5), (None, False))
        # tuple top-level + tuple rows → list-of-list
        got, changed = n(((1, 2), (3, 4)))
        self.assertEqual(got, [[1, 2], [3, 4]])
        self.assertTrue(changed)
        # 2026-09-02: map/generator rows are REJECTED (container rule
        # tightened to list/tuple only) — they must yield (None, False),
        # not a normalized grid
        self.assertEqual(n([map(int, r) for r in [[1, 2], [3, 4]]]),
                         (None, False))
        # list top-level with tuple rows is legal; scalar row is not
        got, changed = n([[1, 2], (3, 4)])
        self.assertEqual(got, [[1, 2], [3, 4]])
        self.assertTrue(changed)
        self.assertEqual(n([[1, 2], 5]), (None, False))
        # generator at the TOP level is rejected too
        self.assertEqual(n((r for r in [(1, 2)])), (None, False))

    def test_data_json_readonly(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "data.json")
            Path(p).write_text("[]", encoding="utf-8")
            os.chmod(p, 0o666)
            self.assertIsNotNone(_VERIFY.check_data_json_readonly(p))
            os.chmod(p, 0o444)
            self.assertIsNone(_VERIFY.check_data_json_readonly(p))
        # absent file → None from this helper; verify.main() then
        # HARD-FAILS on the missing file before Phase 2 (README 6.4:
        # "data.json missing / writable / no arc-gen data → verify fails").
        self.assertIsNone(_VERIFY.check_data_json_readonly(
            os.path.join(tempfile.gettempdir(), "definitely-absent.json")))

    def test_utf8_check(self):
        """A non-UTF-8 candidate (latin-1 coding
        cookie) must fail check_utf8 with a readable error — it used to
        crash count_p_defs with an uncaught UnicodeDecodeError and a raw
        traceback instead of a clean rejection."""
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "cand.py")
            Path(p).write_bytes(
                "# coding: latin-1\np = lambda g: '\xe9'\n".encode("latin-1"))
            err = _VERIFY.check_utf8(p)
            self.assertIsNotNone(err)
            self.assertIn("not valid UTF-8", err)
            Path(p).write_text("p = lambda g: g", encoding="utf-8")
            self.assertIsNone(_VERIFY.check_utf8(p))

class TestWire(unittest.TestCase):
    """wire.py pure functions — the architecture-level tool stripping
    (subagents and web tools disabled at the wire)."""

    def test_strip_spawn_tools(self):
        from cgbench.wire import strip_spawn_tools
        # Anthropic shape
        body = {"tools": [{"name": "Agent"}, {"name": "Bash"}],
                "messages": []}
        out = strip_spawn_tools(body)
        self.assertEqual([t["name"] for t in out["tools"]], ["Bash"])
        self.assertIsNot(out, body)  # stripped → a shallow copy
        # nothing to strip → same object back (identity)
        clean = {"tools": [{"name": "Bash"}], "messages": []}
        self.assertIs(strip_spawn_tools(clean), clean)
        # OpenAI chat / Responses shape (function-wrapped names)
        oai = {"tools": [
            {"type": "function", "function": {"name": "spawn_agent"}},
            {"type": "function", "function": {"name": "Bash"}},
        ]}
        out = strip_spawn_tools(oai)
        self.assertEqual([t["function"]["name"] for t in out["tools"]],
                         ["Bash"])
        # Web / solution-lookup tools stripped too (any protocol shape)
        web = {"tools": [{"name": "WebSearch"}, {"name": "WebFetch"},
                         {"name": "Bash"}]}
        out = strip_spawn_tools(web)
        self.assertEqual([t["name"] for t in out["tools"]], ["Bash"])
        oai_web = {"tools": [
            {"type": "function", "function": {"name": "web_search"}},
            {"type": "function", "function": {"name": "Bash"}},
        ]}
        out = strip_spawn_tools(oai_web)
        self.assertEqual([t["function"]["name"] for t in out["tools"]],
                         ["Bash"])

    def test_tool_choice_forced_stripped_tool_downgraded(self):
        from cgbench.wire import strip_spawn_tools
        # A tool_choice forcing a stripped tool must not survive the
        # strip — the backend would 400 on an unknown tool name.
        body = {"tools": [{"name": "WebSearch"}],
                "tool_choice": {"type": "function",
                                "function": {"name": "WebSearch"}},
                "messages": []}
        out = strip_spawn_tools(body)
        self.assertEqual(out["tools"], [])
        self.assertEqual(out["tool_choice"], "auto")
        # tool_choice naming a KEPT tool is untouched.
        kept = {"tools": [{"name": "Bash"}],
                "tool_choice": {"type": "function",
                                "function": {"name": "Bash"}}}
        self.assertIs(strip_spawn_tools(kept), kept)

    def test_ensure_max_output_tokens(self):
        """codex sends no per-call cap on /responses, so the backend
        default would decide (one relay applies 32768).  The bridge pins the
        harness's 128K instead — without overwriting a client value."""
        from cgbench.wire import ensure_max_output_tokens
        body = {"model": "deepseek/deepseek-v4-flash-0731", "input": "hi"}
        out = ensure_max_output_tokens(body, 128000)
        self.assertEqual(out["max_output_tokens"], 128000)
        self.assertIsNot(out, body)          # injected → a shallow copy
        self.assertNotIn("max_output_tokens", body)  # source untouched
        # A client-pinned cap survives (custom agents may set their own).
        pinned = {"input": "hi", "max_output_tokens": 4096}
        self.assertIs(ensure_max_output_tokens(pinned, 128000), pinned)
        # Non-dict bodies tolerated (same contract as the tool strip).
        for bad in (None, [], "input", 5):
            self.assertIs(ensure_max_output_tokens(bad, 128000), bad)

    def test_non_dict_body_tolerated(self):
        """A malformed client body (valid JSON, not an object) must not
        crash the strip — the robust body-parse guard answers a shaped
        400 for it, and this pure-level tolerance is the defense behind
        that contract (regression: an AttributeError here escaped as a
        bare 500, crashing the agent CLI)."""
        from cgbench.wire import strip_spawn_tools
        for bad in (None, [], "tools", 5):
            self.assertIs(strip_spawn_tools(bad), bad)

    def test_strip_type_shaped_server_tools(self):
        """Provider-executed built-ins are declared by ``type`` with no
        ``name`` on the wire, so the name-based pass cannot see them.
        Evidence (2026-10-05): codex 0.150.1 sends ``{"type":
        "web_search", "external_web_access": ...}`` on every request,
        and BOTH GLM and Qwen /responses execute it server-side
        (web_search_call items + sources) — strip it and keep the
        client-executed function tools."""
        from cgbench.wire import strip_spawn_tools, stripped_tool_names
        body = {"tools": [
            {"type": "function", "name": "exec_command"},
            {"type": "web_search", "external_web_access": True},
            {"type": "web_search_preview"},
            {"type": "code_interpreter"},
            {"type": "function", "function": {"name": "keep_me"}},
        ]}
        # Evidence view reports type entries the name pass cannot name.
        self.assertEqual(stripped_tool_names(body),
                         ["type:web_search", "type:web_search_preview",
                          "type:code_interpreter"])
        out = strip_spawn_tools(body)
        self.assertEqual(
            [t.get("name") or (t.get("function") or {}).get("name")
             or t.get("type") for t in out["tools"]],
            ["exec_command", "keep_me"])
        # A tool_choice forcing a type-shaped built-in is downgraded too.
        forced = {"tools": [{"type": "web_search"}],
                  "tool_choice": {"type": "web_search"}}
        out = strip_spawn_tools(forced)
        self.assertEqual(out["tools"], [])
        self.assertEqual(out["tool_choice"], "auto")
        # A function-shaped tool_choice is untouched by the type pass.
        kept = {"tools": [{"type": "web_search"}, {"name": "Bash"}],
                "tool_choice": {"type": "function",
                                "function": {"name": "Bash"}}}
        out = strip_spawn_tools(kept)
        self.assertEqual(out["tool_choice"],
                         {"type": "function", "function": {"name": "Bash"}})

    def test_strip_versioned_anthropic_search_types(self):
        """Anthropic-versioned search types (2026-10-06): DeepSeek's
        ``/anthropic`` route enumerates ``web_search_20250305`` /
        ``web_search_20260209`` as its server-executed tool types and
        EXECUTES a valid declaration server-side (a live
        ``web_search_tool_result`` carrying real results was measured).
        Today's wire shape must carry ``name: "web_search"`` — the
        endpoint rejects any other name — so the name pass already
        strips it; the TYPE pass is the client-independent catch, and
        its prefix rule also covers unknown future date versions.
        The normal Anthropic client-tool shape (name + input_schema,
        no ``type``) must survive."""
        from cgbench.wire import strip_spawn_tools, stripped_tool_names
        body = {"tools": [
            {"name": "Bash", "input_schema": {"type": "object"}},
            {"type": "web_search_20260209", "name": "web_search",
             "max_uses": 1},
            # Nameless form: the name pass cannot see it — only the
            # type-prefix rule can (the point of the hardening).
            {"type": "web_search_20990101"},
        ]}
        # Evidence view: the standard-shape entry is reported by NAME
        # (name pass), the unlisted future version by type (prefix).
        self.assertEqual(stripped_tool_names(body),
                         ["web_search", "type:web_search_20990101"])
        out = strip_spawn_tools(body)
        self.assertEqual(out["tools"],
                         [{"name": "Bash",
                           "input_schema": {"type": "object"}}])
        # tool_choice forcing a versioned type is downgraded too.
        forced = {"tools": [{"type": "web_search_20260209",
                             "name": "web_search"}],
                  "tool_choice": {"type": "web_search_20260209"}}
        out = strip_spawn_tools(forced)
        self.assertEqual(out["tools"], [])
        self.assertEqual(out["tool_choice"], "auto")

    def test_strip_workdir_and_serial_tools(self):
        """Single-workdir + strictly-serial experiment constraints
        (2026-10-05): the worktree escape hatches and the concurrency /
        cross-turn / agent families are stripped; the solve-path tools
        survive (both wire shapes)."""
        from cgbench.wire import strip_spawn_tools
        disabled = ["EnterWorktree", "ExitWorktree",
                    "TaskCreate", "TaskGet", "TaskList", "TaskUpdate",
                    "CronCreate", "CronDelete", "CronList",
                    "ScheduleWakeup", "SendMessage", "ListAgents"]
        tools = [{"name": n} for n in disabled] + [
            {"name": "Bash"}, {"name": "Read"},
            {"name": "Write"}, {"name": "Edit"},
            {"name": "TaskOutput"}, {"name": "TaskStop"},
            {"type": "namespace", "name": "multi_agent_v1"},
            {"type": "function", "name": "exec_command"},
        ]
        out = strip_spawn_tools({"tools": tools})
        self.assertEqual([t.get("name") for t in out["tools"]],
                         ["Bash", "Read", "Write", "Edit", "TaskOutput", "TaskStop", "exec_command"])

    def test_strip_code_mode_additional_tools(self):
        """The SECOND tool-declaration site (2026-10-11): codex's code
        mode — which a GPT-family model name turns on — declares its
        toolset inside an ``input`` item of type ``additional_tools``
        instead of a top-level ``tools`` array, so a top-level-only
        strip would leave those definitions in place.

        The delicate half is what must SURVIVE: ``exec`` / ``wait`` /
        ``request_user_input`` are codex's working tools, not escape
        hatches — removing them would silently disable the agent
        instead of closing a hole."""
        from cgbench.wire import (strip_spawn_tools, stripped_tool_names,
                                  tool_names)
        body = {"model": "gpt-5.6-luna", "input": [
            {"type": "additional_tools", "role": "developer", "tools": [
                {"type": "custom", "name": "exec",
                 "format": {"type": "text"}},
                {"type": "function", "name": "wait"},
                {"type": "web_search"},
                {"type": "function", "name": "multi_agent_v1"},
                {"name": "WebFetch"},
            ]},
            {"type": "message", "role": "user",
             "content": [{"type": "input_text", "text": "hi"}]},
        ]}
        out = strip_spawn_tools(body)
        self.assertEqual(
            [t.get("name") or t.get("type")
             for t in out["input"][0]["tools"]],
            ["exec", "wait"],
            "codex's working tools must survive the nested strip")
        self.assertEqual(out["input"][1], body["input"][1],
                         "non-tool input items must be preserved")
        # source untouched (shallow copy on change)
        self.assertEqual(len(body["input"][0]["tools"]), 5)
        # the inventory + strip evidence see the nested site too
        self.assertEqual(tool_names(body),
                         ["exec", "wait", "multi_agent_v1", "WebFetch"])
        # order: the name pass runs first, then the type pass
        self.assertEqual(set(stripped_tool_names(body)),
                         {"multi_agent_v1", "WebFetch",
                          "type:web_search"})
        # a clean nested body is returned by identity (nothing to strip)
        clean = {"input": [{"type": "additional_tools", "role": "developer",
                            "tools": [{"type": "custom", "name": "exec"}]}]}
        self.assertIs(strip_spawn_tools(clean), clean)
        # both sites in one body — two independent edits, one copy
        both = {"tools": [{"name": "Agent"}, {"name": "Bash"}],
                "input": [{"type": "additional_tools", "role": "developer",
                           "tools": [{"type": "web_search"},
                                     {"name": "exec"}]}]}
        out2 = strip_spawn_tools(both)
        self.assertEqual([t["name"] for t in out2["tools"]], ["Bash"])
        self.assertEqual([t.get("name") or t.get("type")
                          for t in out2["input"][0]["tools"]], ["exec"])

    def test_additional_tools_without_role_is_preserved(self):
        """``additional_tools`` requires ``role`` (the API answers
        "Missing required parameter: 'input[0].role'.", measured
        2026-10-11) — but a malformed/foreign item without it must still
        not crash or be silently rewritten by the strip."""
        from cgbench.wire import strip_spawn_tools
        body = {"input": [{"type": "additional_tools",
                           "tools": [{"type": "web_search"}]}]}
        out = strip_spawn_tools(body)
        self.assertEqual(out["input"][0]["tools"], [])
        self.assertNotIn("role", out["input"][0])

    def test_removed_wrapper_reports_its_whole_subtree(self):
        """A wrapper that is ITSELF on the deny list takes children that
        are not — and the evidence must name all of them.

        Real shape, from this repo's own capture
        (``captures/obs_codex/requests.jsonl``, codex + glm): codex ships
        its multi-agent set as

            {"type": "namespace", "name": "multi_agent_v1",
             "tools": [close_agent, resume_agent, send_input,
                       spawn_agent, wait_agent]}

        ``multi_agent_v1`` is on the deny list, so the whole namespace is
        removed — including ``send_input`` and ``wait_agent``, which are
        NOT.  An evidence walk that reports only definitions matching the
        deny list would silently omit those two, and the trace's
        ``stripped_tools`` is the audit trail of what the architecture
        layer removed."""
        from cgbench.wire import strip_spawn_tools, stripped_tool_names
        kids = ["close_agent", "resume_agent", "send_input", "spawn_agent",
                "wait_agent"]
        body = {"tools": [
            {"name": "Bash"},
            {"type": "namespace", "name": "multi_agent_v1",
             "description": "Tools for spawning and managing sub-agents",
             "tools": [{"type": "function", "name": k} for k in kids]},
        ]}
        reported = stripped_tool_names(body)
        self.assertEqual(reported, ["multi_agent_v1"] + kids)
        out = strip_spawn_tools(body)
        self.assertEqual([t.get("name") for t in out["tools"]], ["Bash"])
        # every reported identifier is genuinely absent from the wire
        wire = json.dumps(out, ensure_ascii=False)
        for ident in reported:
            self.assertNotIn(f'"{ident}"', wire,
                             f"{ident} reported as removed but still on the wire")

    def test_strip_namespace_wrapped_tools(self):
        """The THIRD nesting level (2026-10-11): codex **0.150.1** — the
        version the image pins, and NOT the 0.145.0 the first capture
        came from — wraps the same toolset one level deeper inside a
        ``namespace`` tool:

            input[0] = {additional_tools: {tools: [
                {type: namespace, name: functions, tools: [...]}]}}

        A scan that stops at the ``additional_tools`` list sees only the
        synthetic ``functions`` wrapper and misses everything inside it,
        which is exactly what the flat-capture-only implementation did.
        """
        from cgbench.wire import (strip_spawn_tools, stripped_tool_names,
                                  tool_names)
        inner = [{"type": "custom", "name": "exec",
                  "format": {"type": "text"}},
                 {"type": "function", "name": "wait"},
                 {"type": "web_search"},
                 {"type": "function", "name": "multi_agent_v1"}]
        body = {"model": "gpt-5.6-luna", "input": [
            {"type": "additional_tools", "role": "developer",
             "tools": [{"type": "namespace", "name": "functions",
                        "description": "", "tools": inner}]},
            {"type": "message", "role": "user",
             "content": [{"type": "input_text", "text": "hi"}]},
        ]}
        # the inventory reaches inside the wrapper (the wrapper itself is
        # a wire-level declaration, so it is reported too)
        self.assertEqual(tool_names(body),
                         ["functions", "exec", "wait", "multi_agent_v1"])
        self.assertEqual(set(stripped_tool_names(body)),
                         {"multi_agent_v1", "type:web_search"})
        out = strip_spawn_tools(body)
        ns = out["input"][0]["tools"][0]
        self.assertEqual(ns["type"], "namespace",
                         "the wrapper itself must survive")
        self.assertEqual([t.get("name") or t.get("type")
                          for t in ns["tools"]], ["exec", "wait"])
        # source untouched, sibling input item preserved by identity
        self.assertEqual(len(body["input"][0]["tools"][0]["tools"]), 4)
        self.assertIs(out["input"][1], body["input"][1])

    def test_strip_reports_exactly_what_it_removes(self):
        """Anti-drift guard: ``stripped_tool_names`` is the trace's
        evidence of what the architecture layer removed, so it must
        agree with ``strip_spawn_tools`` at every nesting level.  The two
        share one enumeration (``wire._iter_tool_defs`` mirrors the
        strip's recursion) — this test is what keeps them from drifting
        apart, since a disagreement would silently falsify the audit
        trail rather than break a run."""
        from cgbench.wire import strip_spawn_tools, stripped_tool_names
        body = {"tools": [{"name": "Agent"}, {"name": "Bash"},
                          {"type": "code_interpreter"}],
                "input": [
                    {"type": "additional_tools", "role": "developer",
                     "tools": [{"type": "web_search"},
                               {"type": "namespace", "name": "functions",
                                "tools": [
                                    {"type": "custom", "name": "exec"},
                                    {"name": "SendMessage"},
                                    {"type": "web_search_preview"}]}]},
                    {"type": "message", "role": "user", "content": "hi"}]}

        def _declared_names(node):
            """Every declared name/type in one nested structure — the
            post-strip view the assertions compare against."""
            out = []
            for t in node.get("tools") or []:
                if not isinstance(t, dict):
                    continue
                out.append(t.get("name") or t.get("type"))
                out.extend(_declared_names(t))   # namespace wrappers
            for item in node.get("input") or []:
                if isinstance(item, dict):
                    out.append(item.get("type") or item.get("role"))
                    out.extend(_declared_names(item))
            return out

        reported = stripped_tool_names(body)
        after = _declared_names(strip_spawn_tools(body))
        # every disabled tool is gone from every level
        for gone in ("Agent", "code_interpreter", "web_search",
                     "web_search_preview", "SendMessage"):
            self.assertNotIn(gone, after, f"{gone} survived the strip")
        # ...and every kept tool is still there (incl. inside the wrapper)
        for kept in ("Bash", "functions", "exec", "message"):
            self.assertIn(kept, after, f"{kept} was stripped by mistake")
        # the reported evidence covers every removal at every level
        self.assertEqual(set(reported),
                         {"Agent", "SendMessage", "type:code_interpreter",
                          "type:web_search", "type:web_search_preview"})


class TestClaudeRequestTimeout(unittest.TestCase):
    def test_sdk_deadline_reaches_container_alongside_idle_watchdogs(self):
        from cgbench.runners import build_launch
        _, env = build_launch("claude-code", bridge_base_url="http://x",
                              trial_token="t", instruction="hi",
                              model_name="glm-5.3-flash")
        self.assertEqual(env["API_TIMEOUT_MS"], "7200000")
        self.assertEqual(env["BUN_CONFIG_HTTP_IDLE_TIMEOUT"], "7200")
        self.assertEqual(env["API_TIMEOUT_MS"],
                         env["CLAUDE_STREAM_IDLE_TIMEOUT_MS"])
        self.assertEqual(env["CLAUDE_ENABLE_STREAM_WATCHDOG"], "1")
        # The pinned CLI clamps its byte watchdog to 30 minutes. Keep
        # that shorter timer off while the 2-hour event timer stays on.
        self.assertEqual(env["CLAUDE_ENABLE_BYTE_WATCHDOG"], "0")


class TestCodexLaunch(unittest.TestCase):
    """runners.py codex launch pins — the web_search and seriality pins
    are the client-side half of the 2026-10-05 hardening."""

    def test_web_search_and_seriality_pins(self):
        from cgbench.runners import CODEX_WEB_SEARCH, build_launch
        self.assertEqual(CODEX_WEB_SEARCH, "disabled")
        cmd, _env = build_launch("codex", bridge_base_url="http://x",
                                 trial_token="trial-t", instruction="hi",
                                 model_name="glm-5.3-flash")
        self.assertIn('web_search="disabled"', cmd)
        self.assertNotIn("--sandbox", cmd)   # Docker IS the sandbox
        self.assertIn("--dangerously-bypass-approvals-and-sandbox", cmd)
        self.assertIn("--ignore-user-config", cmd)

    def test_codex_provider_pins(self):
        """Provider-level pins (2026-10-05): three capability flags
        forced false, retry/timeout contract values (idle aligned to
        claude-code's 2 h watchdog), and the per-trial CODEX_HOME —
        see the runners.py constants for the measurements."""
        from cgbench.runners import (CODEX_HOME, CODEX_REQUEST_MAX_RETRIES,
                                     CODEX_STREAM_IDLE_TIMEOUT_MS,
                                     CODEX_STREAM_MAX_RETRIES, _codex_env,
                                     build_launch)
        self.assertEqual(CODEX_STREAM_IDLE_TIMEOUT_MS, 7200000)
        self.assertEqual((CODEX_REQUEST_MAX_RETRIES,
                          CODEX_STREAM_MAX_RETRIES), (4, 5))
        cmd, env = build_launch("codex", bridge_base_url="http://x",
                                trial_token="trial-t", instruction="hi",
                                model_name="glm-5.3-flash")
        for pair in (
                'model_providers.cgbench.stream_idle_timeout_ms=7200000',
                'model_providers.cgbench.request_max_retries=4',
                'model_providers.cgbench.stream_max_retries=5',
                'model_providers.cgbench.requires_openai_auth=false',
                'model_providers.cgbench.supports_websockets=false',
                'model_providers.cgbench.supports_standalone_web_search=false'):
            self.assertIn(pair, cmd)
        self.assertEqual(env["CODEX_HOME"], CODEX_HOME)
        self.assertEqual(_codex_env("t")["CODEX_HOME"], CODEX_HOME)


class TestTaskHostOut(unittest.TestCase):
    """environments._task_host_out — the canonical per-run artifact dir.

    Regression: hook outputs and trace/messages used DIFFERENT layouts
    with --repeat>1 (run_<NN>/<label> vs <label>/run_<NN>), splitting
    every repeated run's artifacts across two trees against the
    documented <task>/run_<NN>/ layout."""

    def test_layout(self):
        from cgbench.environments import _task_host_out
        from pathlib import Path
        out = Path("/tmp/out")
        self.assertEqual(_task_host_out(out, "task001"),
                         Path("/tmp/out/task001"))
        self.assertEqual(_task_host_out(out, "task001", "run_002"),
                         Path("/tmp/out/task001/run_002"))
        self.assertEqual(_task_host_out(out, "task095", "run_003"),
                         Path("/tmp/out/task095/run_003"))


class TestFirewall(unittest.TestCase):
    """Egress-firewall helpers (bridge-only whitelist)."""

    def test_url_host_port(self):
        from cgbench.environments import _url_host_port
        self.assertEqual(
            _url_host_port("http://host.docker.internal:53427/openai/v1"),
            ("host.docker.internal", 53427))
        # a portless URL cannot be whitelisted precisely → None (fail-open)
        self.assertIsNone(_url_host_port("http://host.docker.internal/a"))
        self.assertIsNone(_url_host_port("garbage"))

    def test_firewall_script(self):
        from cgbench.environments import _firewall_script
        s = _firewall_script("host.docker.internal", 53427)
        self.assertIn("gethostbyname('host.docker.internal')", s)
        self.assertIn("--dport 53427", s)
        self.assertIn("OUTPUT -j DROP", s)
        # DNS must stay reachable: the agent CLI's startup resolves
        # api.anthropic.com etc., and a dropped resolver hangs the CLI
        # before its first bridge request (observed 2026-08-28).  DNS
        # alone cannot fetch solution content, so the whitelist's
        # web-lookup guarantee is unaffected.
        self.assertIn("-p udp --dport 53 -j ACCEPT", s)
        self.assertIn("-p tcp --dport 53 -j ACCEPT", s)
        # DNS rules must come BEFORE the final DROP.
        self.assertLess(s.index("--dport 53"), s.index("OUTPUT -j DROP"))


class TestBridgeGuard(unittest.TestCase):
    """bridge_guard.py helpers — trial id extraction, cached json reader."""

    def test_trial_id_from_auth(self):
        from cgbench.bridge_guard import _trial_id_from_auth
        req = types.SimpleNamespace(
            headers={"Authorization": "Bearer trial-abc123"})
        self.assertEqual(_trial_id_from_auth(req), "abc123")
        req2 = types.SimpleNamespace(headers={"x-api-key": "trial-xyz"})
        self.assertEqual(_trial_id_from_auth(req2), "xyz")
        req3 = types.SimpleNamespace(headers={})
        self.assertEqual(_trial_id_from_auth(req3), "?")

    def test_bad_body_response_protocol_shapes(self):
        """The shaped 400 must carry the error body shape the CLIENT's
        protocol expects (Anthropic ``{"type": "error", ...}`` vs OpenAI
        ``{"error": {...}}``) — same branching as the single-flight
        gate's busy body."""
        import asyncio
        from cgbench.bridge_guard import _bad_body_response
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td)

            class _Req:
                def __init__(self, path, headers=None):
                    self.path = path
                    self.headers = headers or {}

                async def read(self):
                    return b""

            async def _run():
                exc = ValueError("broken json")
                anthropic = await _bad_body_response(
                    _Req("/anthropic/v1/messages"), exc, trial_id="t",
                    log_dir=log_dir)
                openai = await _bad_body_response(
                    _Req("/openai/v1/chat/completions"), exc, trial_id="t",
                    log_dir=log_dir)
                return anthropic, openai

            a, o = asyncio.run(_run())
            pa = json.loads(a.body)
            po = json.loads(o.body)
            self.assertEqual(pa["type"], "error")       # Anthropic shape
            self.assertIn("error", pa)
            self.assertIn("error", po)                  # OpenAI shape
            self.assertIn("message", po["error"])
            self.assertEqual(a.status, 400)
            self.assertEqual(o.status, 400)
            # The parse-failure record lands in the given per-trial dir.
            self.assertTrue((log_dir / "t.errors.jsonl").exists())


class TestCrashClassification(unittest.TestCase):
    """runner._crash_count — output-cap-triggered exits are NOT crashes.

    The cap gate answers post-cutoff requests with a 429; the CLI
    retries, gives up, and exits non-zero — the tolerance patch then
    reports agent_crashed.  That is the DESIGNED end-of-run, not a
    crash: only exits with the cap untouched count into the crash
    stat.
    """

    def test_output_cap_exit_is_not_a_crash(self):
        from cgbench.runner import _crash_count
        # non-zero exit with the cap untouched → real crash
        self.assertEqual(_crash_count(True, False), 1)
        # non-zero exit caused by the cap gate → designed end-of-run
        self.assertEqual(_crash_count(True, True), 0)
        # clean exits are never crashes
        self.assertEqual(_crash_count(False, False), 0)
        self.assertEqual(_crash_count(False, True), 0)


class TestCapReached(unittest.TestCase):
    """runner._cap_reached — cumulative semantics.

    ``gate.exceeded`` only trips when a request ARRIVES after the
    cumulative crossed the cap — a run whose final response crosses the
    cap and then ends naturally would otherwise report
    output_cap_reached=False with completion_tokens >= cap, and a
    cap-exhausted non-zero exit would be misclassified as a real crash.
    """

    def test_cumulative_over_cap_without_trip(self):
        from cgbench.budget import BudgetGate
        from cgbench.runner import _cap_reached
        g = BudgetGate(1000)
        g.add_usage(0, 1200)  # over cap, never decided → exceeded False
        self.assertFalse(g.exceeded)
        self.assertTrue(_cap_reached(g, 1000))
        self.assertTrue(_cap_reached(g, 500), "cap below cumulative")

    def test_tripped_gate_also_counts(self):
        from cgbench.budget import BudgetGate
        from cgbench.runner import _cap_reached
        g = BudgetGate(1000)
        g.add_usage(0, 1200)
        g.decide()  # grace
        self.assertTrue(g.exceeded)
        self.assertTrue(_cap_reached(g, 1000))

    def test_below_cap_false_and_none_gate_false(self):
        from cgbench.budget import BudgetGate
        from cgbench.runner import _cap_reached
        g = BudgetGate(1000)
        g.add_usage(0, 500)
        self.assertFalse(_cap_reached(g, 1000))
        self.assertFalse(_cap_reached(None, 1000))


class TestCliValidation(unittest.TestCase):
    """cli.validate_args — cross-flag guards for --parallel /
    --max-output-tokens / --sample-interval.

    A non-positive --parallel would silently degrade to sequential mode
    in main (``_workers > 1`` is False); a non-positive
    --max-output-tokens would silently disable both the cap gate and
    the progress sampler.  All must be rejected at parse time, not
    silently reinterpreted.
    """

    def _parse(self, argv):
        from cgbench.cli import build_parser
        return build_parser().parse_args(
            ["--max-output-tokens", "100"] + argv)

    def test_parallel_zero_or_negative_rejected(self):
        from cgbench.cli import validate_args
        from cgbench.cli import build_parser
        for bad in ("0", "-1"):
            args = self._parse(["--parallel", bad])
            with self.assertRaises(SystemExit):
                validate_args(build_parser(), args)

    def test_positive_values_accepted(self):
        from cgbench.cli import validate_args
        from cgbench.cli import build_parser
        args = self._parse(["--parallel", "3"])
        args.api_key = "sk-test"  # bypass the api-key placeholder guard
        validate_args(build_parser(), args)  # no SystemExit expected

    def test_max_output_tokens_zero_or_negative_rejected(self):
        from cgbench.cli import validate_args
        from cgbench.cli import build_parser
        for bad in ("0", "-1"):
            args = build_parser().parse_args(
                ["--max-output-tokens", bad, "--limit", "1"])
            args.api_key = "sk-test"
            with self.assertRaises(SystemExit):
                validate_args(build_parser(), args)

    def test_sample_interval_negative_rejected(self):
        from cgbench.cli import validate_args
        from cgbench.cli import build_parser
        args = self._parse(["--sample-interval", "-1"])
        args.api_key = "sk-test"
        with self.assertRaises(SystemExit):
            validate_args(build_parser(), args)
        # 0 = sampling disabled, a valid choice
        args = self._parse(["--sample-interval", "0"])
        args.api_key = "sk-test"
        validate_args(build_parser(), args)  # no SystemExit expected


class TestResponsesProbe(unittest.TestCase):
    """Startup probe: does the OpenAI-format endpoint speak the
    Responses API?  Missing route → unsupported (caller stops the run);
    any route-present signal (even a 400 rejecting the minimal body) →
    ok; network error → error (caller proceeds with a WARN)."""

    def _probe(self, handler):
        import httpx
        from cgbench.probe import probe_responses_support
        transport = httpx.MockTransport(handler)
        return probe_responses_support("http://backend/v1", "k", "m",
                                       transport=transport)

    def test_missing_route_unsupported(self):
        import httpx
        for status in (404, 405, 501):
            self.assertEqual(
                self._probe(lambda req: httpx.Response(status)),
                "unsupported", f"status {status}")

    def test_400_means_route_exists(self):
        import httpx
        # A minimal body rejected with 400 still proves the route exists
        # (real endpoints validate BEFORE any model inference → no cost).
        self.assertEqual(
            self._probe(lambda req: httpx.Response(400,
                                                   json={"error": "x"})),
            "ok")

    def test_success_ok(self):
        import httpx
        self.assertEqual(
            self._probe(lambda req: httpx.Response(200,
                                                   json={"id": "r1"})),
            "ok")

    def test_network_error_is_error(self):
        import httpx
        def _boom(req):
            raise httpx.ConnectError("boom")
        self.assertEqual(self._probe(_boom), "error")


class TestEffortProbe(unittest.TestCase):
    """probe_reasoning_effort_support (2026-10-11) — the GPT strength
    pin is per MODEL, not per family (the older gpt-5 tops out at
    ``high`` where gpt-5.6-luna reaches ``max``), so a pin the model
    does not accept would 400 on EVERY turn.

    The discrimination rests on one measured fact about validation
    order: ``reasoning.effort`` is checked BEFORE ``temperature``, so a
    request carrying BOTH distinguishes the two outcomes for free —
    an out-of-grid effort is reported against ``reasoning.effort``,
    an in-grid one falls through to the ``temperature`` 400 and never
    reaches inference."""

    def _probe(self, handler, effort="max"):
        import httpx
        from cgbench.probe import probe_reasoning_effort_support
        transport = httpx.MockTransport(handler)
        return probe_reasoning_effort_support("http://backend", "k", "m",
                                              effort, transport=transport)

    def test_grid_violation_is_unsupported(self):
        """The endpoint's own grid error — the case the probe exists to
        catch, and the one that must carry the accepted values."""
        import httpx
        self.assertEqual(
            self._probe(lambda req: httpx.Response(400, json={"error": {
                "message": "Invalid value: 'max'. Supported values are: "
                           "'none', 'low', 'medium', 'high', 'xhigh'.",
                "param": "reasoning.effort"}})),
            "unsupported")

    def test_other_parameter_error_means_ok(self):
        """The in-grid path: validation falls through to the deliberate
        second error, so the request is rejected before inference and
        nothing is billed."""
        import httpx
        self.assertEqual(
            self._probe(lambda req: httpx.Response(400, json={"error": {
                "message": "Unsupported parameter: 'temperature' is not "
                           "supported with this model.",
                "param": "temperature"}})),
            "ok")

    def test_200_is_ok_for_a_lenient_endpoint(self):
        import httpx
        self.assertEqual(
            self._probe(lambda req: httpx.Response(200, json={"id": "r"})),
            "ok")

    def test_missing_route_unsupported(self):
        import httpx
        for status in (404, 405, 501):
            self.assertEqual(
                self._probe(lambda req, s=status: httpx.Response(s)),
                "unsupported", f"status {status}")

    def test_substring_fallback_when_param_absent(self):
        """A relay that reports the grid only in prose (no ``param``
        field) must still be read as a reject — otherwise the pin would
        silently proceed against a model that refuses it."""
        import httpx
        self.assertEqual(
            self._probe(lambda req: httpx.Response(
                400, text="reasoning.effort is invalid for this model")),
            "unsupported")

    def test_unrelated_400_without_the_words_is_ok(self):
        """The fallback must not over-fire: a 400 that never mentions
        the effort field is not a grid violation."""
        import httpx
        self.assertEqual(
            self._probe(lambda req: httpx.Response(
                400, text="missing field `input`")),
            "ok")

    def test_network_error_is_error(self):
        import httpx
        def _boom(req):
            raise httpx.ConnectError("boom")
        self.assertEqual(self._probe(_boom), "error")

    def test_probe_body_carries_both_errors(self):
        """The probe's whole design is the pair of deliberately
        conflicting fields: a valid ``input`` (so validation reaches the
        reasoning block at all), the pinned effort under test, and a
        ``temperature`` this family rejects — plus a small output
        ceiling to bound the lenient-endpoint case."""
        import json as _json
        import httpx
        seen = {}

        def handler(req):
            seen.update(_json.loads(req.content.decode()))
            return httpx.Response(400, json={"error": {
                "message": "Unsupported parameter: 'temperature'…",
                "param": "temperature"}})

        self._probe(handler, effort="xhigh")
        self.assertEqual(seen["reasoning"], {"effort": "xhigh"})
        self.assertIn("input", seen)
        self.assertIn("temperature", seen)
        self.assertEqual(seen["max_output_tokens"], 16)


class TestAnthropicProbe(unittest.TestCase):
    """probe_anthropic_support (2026-10-06) — the claude-code mirror of
    the codex /responses probe: an --api-url that does not serve
    /v1/messages 404s on EVERY turn (measured on DeepSeek: the
    OpenAI-format URL answers 404 for /v1/messages and, after the
    bridge's path join, /v1/v1/messages), and no startup check existed
    on this side.  Same semantics: any route-present signal (even a
    4xx rejecting the minimal body) → ok; network error → error."""

    def _probe(self, handler):
        import httpx
        from cgbench.probe import probe_anthropic_support
        transport = httpx.MockTransport(handler)
        return probe_anthropic_support("http://backend/anthropic", "k", "m",
                                       transport=transport)

    def test_missing_route_unsupported(self):
        import httpx
        for status in (404, 405, 501):
            self.assertEqual(
                self._probe(lambda req, s=status: httpx.Response(s)),
                "unsupported", f"status {status}")

    def test_validation_error_means_route_exists(self):
        import httpx
        # DeepSeek answers the minimal body with 422 "missing field
        # `messages`" BEFORE any inference (verified 2026-10-06) — the
        # probe costs no tokens.
        self.assertEqual(
            self._probe(lambda req: httpx.Response(
                422, json={"error": {"message": "missing field"}})),
            "ok")

    def test_success_ok(self):
        import httpx
        self.assertEqual(
            self._probe(lambda req: httpx.Response(200, json={"id": "m"})),
            "ok")

    def test_network_error_is_error(self):
        import httpx
        def _boom(req):
            raise httpx.ConnectError("boom")
        self.assertEqual(self._probe(_boom), "error")

    def test_probe_url_and_headers(self):
        """The probe must hit <api-url>/v1/messages with the anthropic
        header shape (x-api-key + anthropic-version — the endpoint
        accepts either auth header, verified 2026-10-06)."""
        import httpx
        seen = {}

        def handler(req):
            seen["url"] = str(req.url)
            seen["hdr"] = dict(req.headers)
            return httpx.Response(404)

        self._probe(handler)
        self.assertEqual(seen["url"],
                         "http://backend/anthropic/v1/messages")
        self.assertEqual(seen["hdr"].get("x-api-key"), "k")
        self.assertEqual(seen["hdr"].get("anthropic-version"),
                         "2023-06-01")


class TestResponsesAggregator(unittest.TestCase):
    """OpenAIResponsesStreamAggregator — codex's stream shape: reasoning
    / text / function-call events and the completed-usage trailer
    (2026-09-01 — the aggregator previously had no direct tests)."""

    def _events(self):
        return [
            {"type": "response.created", "response": {"id": "r1"}},
            {"type": "response.reasoning_text.delta", "delta": "think "},
            {"type": "response.reasoning_text.delta", "delta": "more"},
            {"type": "response.output_text.delta", "delta": "Hi"},
            {"type": "response.output_item.added",
             "item": {"type": "function_call", "id": "fc1",
                      "call_id": "c1", "name": "Bash",
                      "arguments": ""}},
            {"type": "response.function_call_arguments.delta",
             "item_id": "fc1", "delta": "{\"cmd\": "},
            {"type": "response.function_call_arguments.delta",
             "item_id": "fc1", "delta": "\"ls\"}"},
            {"type": "response.completed",
             "response": {"id": "r1",
                          "usage": {"input_tokens": 10,
                                    "output_tokens": 7}}},
        ]

    def test_message_and_usage(self):
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = OpenAIResponsesStreamAggregator()
        for e in self._events():
            agg.on_chunk(e)
        msg = agg.message()
        types = [b.get("type") for b in msg["content"]]
        self.assertIn("reasoning", types)
        self.assertIn("text", types)
        self.assertIn("tool_use", types)
        self.assertEqual(agg.input_tokens, 10)
        self.assertEqual(agg.output_tokens, 7)

    def _code_mode_events(self):
        """codex code mode against a GPT model (captured 2026-10-11):
        the call arrives on its OWN event pair with the payload key
        ``input`` — ``…function_call_arguments…`` never appears."""
        return [
            {"type": "response.created", "response": {"id": "r1"}},
            {"type": "response.output_item.added",
             "item": {"id": "rs_1", "type": "reasoning",
                      "content": [], "summary": []}},
            {"type": "response.output_item.done",
             "item": {"id": "rs_1", "type": "reasoning",
                      "summary": []}},
            {"type": "response.output_item.added",
             "item": {"id": "ctc_1", "type": "custom_tool_call",
                      "call_id": "call_A", "name": "exec", "input": ""}},
            {"type": "response.custom_tool_call_input.delta",
             "item_id": "ctc_1", "delta": "const r = await tools."},
            {"type": "response.custom_tool_call_input.delta",
             "item_id": "ctc_1", "delta": "exec_command({cmd:\"ls\"});"},
            {"type": "response.custom_tool_call_input.done",
             "item_id": "ctc_1",
             "input": "const r = await tools.exec_command({cmd:\"ls\"});\n"
                      "return r;"},
            {"type": "response.completed",
             "response": {"id": "r1",
                          "usage": {"input_tokens": 193,
                                    "output_tokens": 55,
                                    "output_tokens_details":
                                        {"reasoning_tokens": 27}}}},
        ]

    def test_custom_tool_call_recorded_verbatim(self):
        """A ``custom_tool_call`` is a tool call like any other and must
        reach messages.json — but its payload is FREEFORM text (codex's
        ``exec`` receives JavaScript), so it is recorded verbatim rather
        than JSON-parsed.  The ``{}`` fallback that a failed
        ``json.loads`` would produce is what used to erase it."""
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = OpenAIResponsesStreamAggregator()
        for e in self._code_mode_events():
            agg.on_chunk(e)
        tu = [b for b in agg.message()["content"]
              if b.get("type") == "tool_use"]
        self.assertEqual(len(tu), 1)
        self.assertEqual(tu[0]["name"], "exec")
        self.assertEqual(tu[0]["id"], "call_A")
        self.assertIn("exec_command", tu[0]["input"])   # raw JS, not {}
        self.assertIsInstance(tu[0]["input"], str)
        # ``.done`` wins over the deltas (terminator carries the full text)
        self.assertIn("return r;", tu[0]["input"])
        self.assertEqual(agg.input_tokens, 193)
        self.assertEqual(agg.output_tokens, 55)

    def test_reasoning_summary_delta_aggregated(self):
        """When the request asks for ``reasoning.summary`` the reasoning
        streams on ``response.reasoning_summary_text.delta`` — a
        different channel from the one the other backends use, and the
        only one OpenAI offers (``include: ["reasoning_text"]`` is a
        400 there)."""
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = OpenAIResponsesStreamAggregator()
        for e in [{"type": "response.reasoning_summary_text.delta",
                   "delta": "step "},
                  {"type": "response.reasoning_summary_text.delta",
                   "delta": "one"},
                  {"type": "response.completed",
                   "response": {"id": "r1", "usage": {}}}]:
            agg.on_chunk(e)
        rb = [b for b in agg.message()["content"]
              if b.get("type") == "reasoning"]
        self.assertEqual(len(rb), 1)
        self.assertEqual(rb[0]["reasoning"], "step one")

    def test_custom_tool_call_nonstream(self):
        """The non-stream form of the same item shape (a custom agent
        posting ``stream: false``)."""
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = OpenAIResponsesStreamAggregator()
        agg.on_nonstream({
            "status": "completed",
            "output": [{"id": "ctc_1", "type": "custom_tool_call",
                        "call_id": "call_A", "name": "exec",
                        "input": "return 1;"}],
            "usage": {"input_tokens": 5, "output_tokens": 3},
        })
        tu = [b for b in agg.message()["content"]
              if b.get("type") == "tool_use"]
        self.assertEqual(len(tu), 1)
        self.assertEqual(tu[0]["input"], "return 1;")
        # the top-level tool_calls redundancy carries it too
        self.assertEqual(agg.message().get("tool_calls")[0]["function"]["name"],
                         "exec")

    def test_function_call_arguments_assembled(self):
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = OpenAIResponsesStreamAggregator()
        for e in self._events():
            agg.on_chunk(e)
        tu = [b for b in agg.message()["content"]
              if b.get("type") == "tool_use"]
        self.assertEqual(len(tu), 1)
        self.assertEqual(tu[0]["name"], "Bash")
        self.assertEqual(tu[0]["input"], {"cmd": "ls"})

    def test_incomplete_slot_skipped(self):
        """A function_call_arguments delta without a matching
        added/done item must not emit a broken tool_use block."""
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = OpenAIResponsesStreamAggregator()
        for e in [{"type": "response.function_call_arguments.delta",
                   "item_id": "orphan", "delta": "{\"a\": 1}"}]:
            agg.on_chunk(e)
        msg = agg.message()
        types = [b.get("type") for b in msg["content"]]
        self.assertNotIn("tool_use", types)

    def test_incomplete_event_usage_accounted(self):
        """A stream ending `response.incomplete`
        (max_output_tokens hit — the codex norm with reasoning models)
        still carries its usage trailer; dropping it undercounted the
        cap gate and the curve x-axis."""
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = OpenAIResponsesStreamAggregator()
        for e in [
            {"type": "response.created", "response": {"id": "r1"}},
            {"type": "response.output_text.delta", "delta": "partial"},
            {"type": "response.incomplete",
             "response": {"id": "r1", "status": "incomplete",
                          "reason": "max_output_tokens",
                          "usage": {"input_tokens": 40,
                                    "output_tokens": 30}}},
        ]:
            agg.on_chunk(e)
        self.assertEqual(agg.input_tokens, 40)
        self.assertEqual(agg.output_tokens, 30)
        types = [b.get("type") for b in agg.message()["content"]]
        self.assertIn("text", types)

    def test_failed_event_usage_accounted(self):
        """response.failed carries usage too."""
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = OpenAIResponsesStreamAggregator()
        for e in [
            {"type": "response.failed",
             "response": {"id": "r1", "status": "failed",
                          "error": {"code": "upstream"},
                          "usage": {"input_tokens": 5,
                                    "output_tokens": 2}}},
        ]:
            agg.on_chunk(e)
        self.assertEqual(agg.input_tokens, 5)
        self.assertEqual(agg.output_tokens, 2)


class TestParallelCap(unittest.TestCase):
    """cap_docker_parallel: RAM AND CPU dimensions (2026-09-01 — CPU
    oversubscription previously let verify.py's watchdog (110s then,
    default 180s since 2026-09-03) time out under contention, misjudging
    valid solutions as failed)."""

    def _fake_docker(self, mem_gb: float, cpus: int):
        """subprocess.run side_effect: answer MemTotal then NCPU."""
        from unittest import mock
        def _run(cmd, **kw):
            fmt = str(cmd[-1])
            out = (f"{int(mem_gb * 1024**3)}\n" if "MemTotal" in fmt
                   else f"{cpus}\n")
            return type("P", (), {"returncode": 0, "stdout": out,
                                  "stderr": ""})()
        return mock.patch("cgbench.environments.subprocess.run",
                          side_effect=_run)

    def test_cpu_dimension_caps(self):
        from cgbench.environments import cap_docker_parallel
        # Agent + judge: RAM allows 2, CPU allows 1 (0.7*8/4).
        with self._fake_docker(16, 8):
            self.assertEqual(cap_docker_parallel(8, "2g"), 1)

    def test_memory_dimension_still_applies(self):
        from cgbench.environments import cap_docker_parallel
        # Agent + judge: RAM allows 2, CPU allows 5.
        with self._fake_docker(16, 32):
            self.assertEqual(cap_docker_parallel(8, "2g"), 2)

    def test_fail_open_when_vm_unsized(self):
        from cgbench.environments import cap_docker_parallel
        from unittest import mock
        with mock.patch("cgbench.environments.subprocess.run",
                        side_effect=RuntimeError("docker down")):
            self.assertEqual(cap_docker_parallel(8, "2g"), 8)

    def test_single_worker_untouched(self):
        from cgbench.environments import cap_docker_parallel
        with self._fake_docker(1, 1):
            self.assertEqual(cap_docker_parallel(1, "2g"), 1)


class TestTrialLog(unittest.TestCase):
    """record_upstream_error: the bridge-log directory travels with the
    CALL (never a process-global — 2026-09-01)."""

    def test_writes_to_given_dir(self):
        import tempfile
        from pathlib import Path
        from cgbench.trial_log import record_upstream_error
        log_dir = Path(tempfile.mkdtemp(prefix="cglog_"))
        record_upstream_error("t1", exc=ValueError("boom"), status=400,
                              message="bad body", mode="parse",
                              log_dir=log_dir)
        f = log_dir / "t1.errors.jsonl"
        self.assertTrue(f.exists())
        rec = json.loads(f.read_text(encoding="utf-8").strip())
        self.assertEqual(rec["mode"], "parse")
        self.assertEqual(rec["status"], 400)
        self.assertEqual(rec["exc"], "builtins.ValueError")

    def test_none_dir_drops_silently(self):
        from cgbench.trial_log import record_upstream_error
        record_upstream_error("t2", exc=None, status=None,
                              message="x", mode="stream",
                              log_dir=None)  # must not raise


class TestBackendClassifier(unittest.TestCase):
    """The proxy's Anthropic-backend flag must come from the SINGLE
    classifier (config.is_anthropic_backend_url) — a duplicated check
    could drift (case / query handling) and silently change the
    forwarded request headers (2026-09-01)."""

    def _proxy_flag(self, url):
        from cgbench.bridge_proxy import BridgeProxy
        p = BridgeProxy(backend_url=url, api_key="k", model_name="m")
        return p._is_anthropic_backend

    def test_matches_config_classifier(self):
        from cgbench.config import is_anthropic_backend_url
        urls = [
            "https://api.deepseek.com/anthropic",
            "https://api.anthropic.com",
            "https://API.ANTHROPIC.COM",          # case-insensitive
            "https://api.deepseek.com/v1",
            "https://api.deepseek.com/anthropic?x=1",  # query ignored
            "https://open.bigmodel.cn/api/paas/v4/",
            "",
        ]
        for u in urls:
            self.assertEqual(self._proxy_flag(u),
                             is_anthropic_backend_url(u),
                             f"url {u!r}")


class TestTimeoutOrphanCleanup(unittest.TestCase):
    """A task timeout only kills the docker exec
    CLIENT — the container-side agent may keep running.  The runner must
    close the proxy (block the orphan's post-timeout accounting) and
    kill the in-container agent processes BEFORE the post-run hook
    (whose tar/extract/verify must not race a live agent's writes)."""

    class _FakeEnv:
        def __init__(self, calls):
            self._calls = calls

        async def start(self):
            pass

        async def close(self):
            pass

        async def freeze(self):
            return {'ok':True,'method':'fixture_engine_stop'}

        async def exec(self, cmd, **kwargs):
            self._calls.append(list(cmd))
            s = " ".join(str(x) for x in cmd)
            if "command -v" in s:
                return types.SimpleNamespace(returncode=0, stdout="claude",
                                             stderr="", timed_out=False)
            if cmd == ["mkdir", "-p", "/tmp/cg-claude-code-home"]:
                return types.SimpleNamespace(returncode=0, stdout="",
                                             stderr="", timed_out=False)
            if cmd and cmd[0] == "python" \
                    and "# cgbench-quiesce" in " ".join(cmd):
                # the kill script (["python", "-c", <script>])
                return types.SimpleNamespace(returncode=0, stdout='{"ok": true}',
                                             stderr="", timed_out=False)
            # the agent CLI exec → timed out
            return types.SimpleNamespace(returncode=-1, stdout="",
                                         stderr="[timed out]",
                                         timed_out=True)

    class _FakeProxy:
        def __init__(self, calls):
            self._calls = calls
            self._trials = {}

        def new_trial(self, *args, **kwargs):
            pass

        def finish_stream_recovery(self, trial_id, *, agent_exit_code):
            pass

        def stream_recovery_status(self, trial_id):
            return {}

        async def start(self):
            return 1

        def endpoint_url(self):
            return "http://host.docker.internal:1"

        async def close(self):
            self._calls.append("proxy.close")

        def stop_trial(self, trial_id):
            self._calls.append("proxy.stop_trial")

        async def drain_trial(self, trial_id):
            self._calls.append("proxy.drain_trial")

    @staticmethod
    def _mk_env_module(fake_env, calls):
        import asyncio
        import types as _t
        from cgbench.environments import quiesce_task_processes

        async def _hook(env, outcome, sample, output_dir, run_subdir=""):
            calls.append("hook")
            folder = output_dir / 'task001'
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'hook_result.json').write_text(json.dumps({'passed': False, 'code_bytes': 0}), encoding='utf-8')

        async def _fw(exec_fn, url, *, log=None):
            return "active"

        m = _t.SimpleNamespace(
            build_docker_volumes=lambda record: {},
            build_docker_environment=lambda *a, **k: fake_env,
            build_docker_instruction=lambda *a, **k: "instr",
            docker_post_run_hook=_hook,
            _apply_container_firewall=_fw,
            _task_host_out=lambda output_dir, label, run_subdir="": \
                output_dir / label,
            quiesce_task_processes=quiesce_task_processes,
        )
        return m

    def test_timeout_closes_proxy_and_kills_before_hook(self):
        import asyncio
        import tempfile
        from pathlib import Path
        from unittest import mock
        from cgbench.runner import run_one_task, TaskConfig

        calls = []
        fake_env = self._FakeEnv(calls)
        fake_proxy = self._FakeProxy(calls)
        fake_mod = self._mk_env_module(fake_env, calls)
        record = {"task_id": 1, "seq_num": 1, "difficulty": "easy",
                  "target_hard": 90, "gen_file": "generator/task001.py",
                  "data_file": "tasks/task001.json"}
        with tempfile.TemporaryDirectory() as td:
            cfg = TaskConfig(framework="claude-code", model_name="m",
                             api_url="http://x", api_key="k", timeout=1.0,
                             output_dir=Path(td), max_output_tokens=100000,
                             sample_interval=0)
            with mock.patch("cgbench.runner._env", fake_mod), \
                 mock.patch("cgbench.runner.BridgeProxy",
                            return_value=fake_proxy):
                result = run_one_task(record, cfg)
        self.assertNotEqual(result["status"], "error", result.get("error"))
        # the kill exec is ["python", "-c", <script>] — join so the
        # script index (2) never matters
        kill_idx = [i for i, c in enumerate(calls)
                    if isinstance(c, list) and c
                    and "# cgbench-quiesce" in " ".join(str(x) for x in c)]
        self.assertEqual(len(kill_idx), 1,
                         "exactly one in-container kill exec")
        hook_idx = calls.index("hook")
        self.assertLess(calls.index("proxy.close"), hook_idx,
                        "proxy close precedes the hook")
        self.assertLess(kill_idx[0], hook_idx,
                        "in-container kill precedes the hook")


class TestProxyCloseIdempotent(unittest.TestCase):
    """BridgeProxy.close() must be idempotent —
    the runner closes the proxy early on an agent timeout and the
    finally block closes it again."""

    def test_double_close_noop(self):
        import asyncio
        from cgbench.bridge_proxy import BridgeProxy

        async def _go():
            p = BridgeProxy(backend_url="http://127.0.0.1:1", api_key="k",
                            model_name="m")
            await p.start()
            await p.close()
            await p.close()  # must not raise

        asyncio.run(_go())


class TestExecLiveness(unittest.TestCase):
    """2026-09-09: a container removed/stopped underneath a running
    ``docker exec`` leaves the client parked forever — the task hangs
    until its multi-hour exec timeout and writes no artifacts.  The
    liveness watchdog inspects the container and kills the client."""

    class _FakePopen:
        def __init__(self):
            self.killed = False

        def kill(self):
            self.killed = True

    def _fake_env(self, gone_after):
        """A started DockerEnv whose liveness probe reports running for
        the first ``gone_after`` calls, then gone."""
        from cgbench import environments as env_mod
        e = env_mod.DockerEnv(image="x", working_dir="/w", volumes={})
        e._started = True
        state = {"n": 0}

        async def _is_running():
            state["n"] += 1
            return state["n"] <= gone_after

        e.is_running = _is_running
        return e, state

    def test_exec_aborts_and_flags_when_container_gone(self):
        import asyncio
        from cgbench import environments as env_mod
        e, state = self._fake_env(gone_after=0)
        holder = {}

        async def _fake_subprocess(cmd, *, input=None, timeout=None,
                                   executor=None, on_start=None):
            proc = TestExecLiveness._FakePopen()
            holder["proc"] = proc
            if on_start is not None:
                on_start(proc)
            for _ in range(200):
                if proc.killed:
                    return types.SimpleNamespace(
                        returncode=-9, stdout="", stderr="", timed_out=False)
                await asyncio.sleep(0.01)
            raise AssertionError("watchdog never killed the exec client")

        _orig = env_mod._run_subprocess
        env_mod._run_subprocess = _fake_subprocess
        try:
            r = asyncio.run(e.exec(["sleep", "1"], timeout=60,
                                   liveness_poll=0.01))
        finally:
            env_mod._run_subprocess = _orig
        self.assertTrue(r.container_gone)
        self.assertTrue(holder["proc"].killed)
        self.assertGreaterEqual(state["n"], 1)

    def test_exec_without_watchdog_leaves_flag_false(self):
        import asyncio
        from cgbench import environments as env_mod
        e, _ = self._fake_env(gone_after=0)

        async def _fake_subprocess(cmd, *, input=None, timeout=None,
                                   executor=None, on_start=None):
            return types.SimpleNamespace(returncode=0, stdout="ok",
                                         stderr="", timed_out=False)

        _orig = env_mod._run_subprocess
        env_mod._run_subprocess = _fake_subprocess
        try:
            r = asyncio.run(e.exec(["true"], timeout=10))
        finally:
            env_mod._run_subprocess = _orig
        self.assertFalse(r.container_gone)
        self.assertEqual(r.stdout, "ok")

    def test_subprocess_timeout_returns_flag_on_posix_bytes(self):
        """A timed-out exec must RETURN the ``timed_out`` result, never raise.

        POSIX ``TimeoutExpired`` carries BYTES even under ``text=True``
        — only ``subprocess.run``'s ``_mswindows`` branch re-communicates
        and re-assigns str.  Concatenating that bytes with
        ``"\\n[timed out]"`` raised ``TypeError: can't concat str to
        bytes`` from INSIDE the timeout handler, so ``_run_subprocess``
        raised instead of returning ``timed_out=True``: the runner then
        skipped both the orphan-kill cleanup and the post-run hook, and
        the task ended as an error result over an empty dir — no trace,
        no transcript, no progress curve (30
        runs at the 8h cap, all five artifacts lost).  Windows never saw
        it, which is why it survived this long.
        """
        import asyncio
        import subprocess as sp
        from cgbench import environments as env_mod

        class _BytesPopen:
            returncode = -9

            def __init__(self, *a, **k):
                self._killed = False

            def communicate(self, input=None, timeout=None):
                if not self._killed:
                    self._killed = True
                    # POSIX shape: byte payload on the timeout exception.
                    raise sp.TimeoutExpired("x", 1, output=b"partial",
                                            stderr=b"upstream stalled")
                return "", ""

            def kill(self):
                pass

        _orig = sp.Popen
        sp.Popen = _BytesPopen
        try:
            r = asyncio.run(env_mod._run_subprocess(["x"], timeout=1))
        finally:
            sp.Popen = _orig

        self.assertTrue(r.timed_out)
        self.assertIsInstance(r.stdout, str)
        self.assertIsInstance(r.stderr, str)
        self.assertIn("partial", r.stdout)
        self.assertIn("upstream stalled", r.stderr)
        self.assertIn("[timed out]", r.stderr)

    def test_is_running_unknown_vs_gone(self):
        """``None`` (probe failed) must never read as "gone" — a Docker
        daemon restart would otherwise abort every healthy task."""
        import asyncio
        from cgbench import environments as env_mod
        # real is_running — the probe responses below are the input
        e = env_mod.DockerEnv(image="x", working_dir="/w", volumes={})

        def _probe(rc, stdout="", stderr=""):
            async def _fake(cmd, *, input=None, timeout=None,
                            executor=None, on_start=None):
                return types.SimpleNamespace(returncode=rc, stdout=stdout,
                                             stderr=stderr, timed_out=False)
            return _fake

        _orig = env_mod._run_subprocess
        try:
            env_mod._run_subprocess = _probe(0, "true")
            self.assertTrue(asyncio.run(e.is_running()))
            env_mod._run_subprocess = _probe(0, "false")
            self.assertFalse(asyncio.run(e.is_running()))
            env_mod._run_subprocess = _probe(
                1, "", "Error: No such object: cgbm-deadbeef")
            self.assertFalse(asyncio.run(e.is_running()))
            env_mod._run_subprocess = _probe(
                1, "", "error during connect: daemon not running")
            self.assertIsNone(asyncio.run(e.is_running()))
        finally:
            env_mod._run_subprocess = _orig


class TestImports(unittest.TestCase):
    """Every cgbench module imports without a third-party proxy layer:
    the whole package is first-party — no third-party bridge layer."""

    def test_all_modules_import(self):
        import cgbench
        from cgbench import (bridge_guard, bridge_proxy, budget, cli,
                             config, dataset, environments, logging_utils,
                             main, probe, progress, recorder, reporting,
                             runner, runners, candidate_store, external_judge, tracing, trial_log,
                             wire)
        self.assertTrue(hasattr(cgbench, "__file__"))


if __name__ == "__main__":
    unittest.main(verbosity=2)


def fixture_stat_records(text):
    files=[]
    for row in text.split('\0'):
        fields=row.split(None,2)
        if len(fields)!=3:continue
        try:files.append({'bytes':int(fields[0]),'mtime':float(fields[1]),'file':fields[2]})
        except ValueError:pass
    return files
