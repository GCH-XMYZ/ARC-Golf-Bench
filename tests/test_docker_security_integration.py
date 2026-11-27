"""Opt-in real-Docker acceptance for the agent sandbox capabilities.

Set ``CG_TEST_DOCKER=1`` to enable.  The default unittest discovery skips
this module, so normal offline regression runs do not require Docker.
The test uses only a scratch host file and a disposable container; it does
not run any agent or call a model API.
"""
import asyncio
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
import uuid
from pathlib import Path

from cgbench.environments import build_docker_environment


def _docker_ready() -> bool:
    if os.environ.get("CG_TEST_DOCKER") != "1" or not shutil.which("docker"):
        return False
    try:
        result = subprocess.run(
            ["docker", "image", "inspect", "code-golf-agent:latest"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
        )
    except Exception:
        return False
    return result.returncode == 0


@unittest.skipUnless(_docker_ready(),
                     "set CG_TEST_DOCKER=1 and build code-golf-agent:latest")
class TestDockerSecurityIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_caps_iptables_and_readonly_bind_remount(self):
        with tempfile.TemporaryDirectory() as directory:
            protected = Path(directory) / "protected.txt"
            protected.write_text("original", encoding="utf8")
            env = build_docker_environment(
                {str(protected.resolve()): {
                    "bind": "/workspace/protected.txt", "mode": "ro"}},
                timeout=60, memory_limit="1g",
            )
            try:
                await env.start()

                # NET_ADMIN must be effective: create/flush/delete a chain.
                ipt = await env.exec(
                    ["bash", "-c",
                     "iptables -N CGBM_ACCEPT_TEST && "
                     "iptables -A CGBM_ACCEPT_TEST -j ACCEPT && "
                     "iptables -F CGBM_ACCEPT_TEST && "
                     "iptables -X CGBM_ACCEPT_TEST && echo iptables-ok"],
                    timeout=30,
                )
                self.assertEqual(ipt.returncode, 0, ipt.stderr)
                self.assertIn("iptables-ok", ipt.stdout)

                # No CAP_SYS_ADMIN: the ro host bind cannot be remounted
                # and cannot be written through.
                remount = await env.exec(
                    ["bash", "-c",
                     "mount -o remount,rw /workspace/protected.txt "
                     "2>/dev/null; "
                     "printf tampered > /workspace/protected.txt "
                     "2>/dev/null; echo rc=$?"],
                    timeout=30,
                )
                self.assertIn("rc=1", remount.stdout)
                self.assertEqual(protected.read_text(encoding="utf8"),
                                 "original")
            finally:
                await env.close()

    async def test_worker_status_and_worker_file_modes(self):
        from cgbench import external_judge
        from cgbench.artifacts import atomic_bytes
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "candidate.py"
            atomic_bytes(source, b"p=lambda g:g\n", mode=0o644)
            image = external_judge.image_facts()[0]
            code, out, err, status = await asyncio.to_thread(
                external_judge.run_worker,
                "cgbm-worker-test-" + uuid.uuid4().hex[:8],
                image, source, b"[[1]]\n", folder, threading.Event(),
                None, external_judge.WORKER,
            )
            self.assertEqual(code, 0, err.decode("utf8", "replace"))
            self.assertEqual(out.decode("utf8").strip(), '[0, [[1]], ""]')
            self.assertTrue(status.get("started"), status)
            self.assertTrue(status.get("finished"), status)

    @unittest.skipUnless(os.name == "posix",
                         "0600 candidate semantics are POSIX-specific")
    async def test_unreadable_candidate_is_status_error(self):
        from cgbench import external_judge
        from cgbench.artifacts import atomic_bytes
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "candidate.py"
            atomic_bytes(source, b"p=lambda g:g\n")  # POSIX default 0600
            image = external_judge.image_facts()[0]
            code, out, err, status = await asyncio.to_thread(
                external_judge.run_worker,
                "cgbm-worker-test-" + uuid.uuid4().hex[:8],
                image, source, b"[[1]]\n", folder, threading.Event(),
                None, external_judge.WORKER,
            )
            self.assertNotEqual(code, 0)
            self.assertEqual(out, b"")
            self.assertIn("candidate preflight failed", status.get("error", ""))
