"""Parameter policy and local bridge regression tests, no suppliers."""
import asyncio,json,sys,tempfile,unittest
from pathlib import Path
from tests.echo_backend import EchoBackend
from cgbench.param_policy import apply_param_policy
from cgbench.bridge_proxy import BridgeProxy
from cgbench.recorder import TrialRecorder
class ParamPolicyTest(unittest.TestCase):
    """The explicit control layer maps each (family × protocol) to the
    register's pinned values (docs/glm_qwen_parameter_register.md §3)."""

    def test_glm_anthropic_pins(self):
        body = {"model": "glm-5.3-flash", "max_tokens": 128000,
                "stream": True,
                "thinking": {"type": "adaptive", "display": "omitted"},
                "output_config": {"effort": "low", "format": {"type": "json_schema"}},
                "messages": [{"role": "user", "content": "hi"}]}
        out = apply_param_policy(body, model="glm-5.3-flash",
                                 protocol="anthropic")
        self.assertEqual(out["thinking"], {"type": "enabled"})
        self.assertEqual(out["output_config"],
                         {"effort": "max", "format": {"type": "json_schema"}})
        self.assertEqual(body["output_config"]["effort"], "low")
        # sampling is unpinned (2026-10-04): the vendor default applies
        self.assertNotIn("temperature", out)
        self.assertNotIn("top_p", out)
        self.assertEqual(out["max_tokens"], 128000)
        # the input body is never mutated
        self.assertEqual(body["thinking"],
                         {"type": "adaptive", "display": "omitted"})

    def test_qwen_anthropic_pins_highest_effort_without_budget(self):
        # Effort and budget are mutually exclusive on the actual API.
        # max maps to Qwen3.8's highest effective tier, xhigh.
        out = apply_param_policy({"model": "qwen3.8-flash"},
                                 model="qwen3.8-flash",
                                 protocol="anthropic")
        self.assertEqual(out["max_tokens"], 128000)
        self.assertEqual(out["thinking"], {"type": "enabled"})
        self.assertEqual(out["output_config"]["effort"], "max")
        forced = apply_param_policy({"model": "qwen3.8-flash",
                                     "max_tokens": 64,
                                     "thinking_budget": 1024,
                                     "thinking": {"type": "enabled", "budget_tokens": 1024},
                                     "output_config": {"effort": "low"}},
                                    model="qwen3.8-flash",
                                    protocol="anthropic")
        self.assertEqual(forced["max_tokens"], 128000)  # not trusted
        self.assertEqual(forced["thinking"], {"type": "enabled"})
        self.assertNotIn("thinking_budget", forced)
        self.assertEqual(forced["output_config"]["effort"], "max")

    def test_qwen_anthropic_replaces_client_effort_preserves_format(self):
        """Replace a lower client effort without losing structured output."""
        out = apply_param_policy(
            {"model": "qwen3.8-flash",
             "output_config": {"effort": "low", "format": {"type": "json_schema"}},
             "thinking": {"type": "adaptive", "display": "omitted"}},
            model="qwen3.8-flash", protocol="anthropic")
        self.assertEqual(out["output_config"],
                         {"effort": "max", "format": {"type": "json_schema"}})
        self.assertEqual(out["thinking"], {"type": "enabled"})
        glm = apply_param_policy(
            {"model": "glm-5.3-flash", "output_config": {"effort": "max"}},
            model="glm-5.3-flash", protocol="anthropic")
        self.assertEqual(glm["output_config"], {"effort": "max"})



    def test_responses_pins_merge_reasoning(self):
        out = apply_param_policy({"model": "glm-5.3-flash",
                                  "reasoning": {"summary": "auto"}},
                                 model="glm-5.3-flash",
                                 protocol="openai-responses")
        self.assertEqual(out["reasoning"],
                         {"summary": "auto", "effort": "max"})
        self.assertNotIn("temperature", out)  # unpinned (2026-10-04)
        self.assertNotIn("top_p", out)
        self.assertEqual(out["max_output_tokens"], 128000)

    def test_output_cap_enforced_on_both_routes(self):
        """The harness's 128000 is a contract, not a client choice:
        anthropic ``max_tokens`` and responses ``max_output_tokens``
        overwrite a client-sent value — the CLI's 128000 came from the
        harness env, and a future CLI build / custom agent must not
        drift it.

        Scope: the three families that have an anthropic cell.  GPT is
        covered by ``test_gpt_responses_pins`` /
        ``test_gpt_chat_pins_use_max_completion_tokens`` instead — it
        has no anthropic route, and its chat cap is spelled
        ``max_completion_tokens`` (``max_tokens`` is a 400 there, so it
        is dropped rather than overwritten)."""
        for model in ("glm-5.3-flash", "qwen3.8-flash",
                      "deepseek-flash"):
            a = apply_param_policy({"model": model, "max_tokens": 64000,
                                    "max_output_tokens": 64000,
                                    "max_completion_tokens": 64000},
                                   model=model, protocol="anthropic")
            self.assertEqual(a["max_tokens"], 128000)
            self.assertNotIn("max_output_tokens", a)      # foreign alias
            self.assertNotIn("max_completion_tokens", a)  # foreign alias
            r = apply_param_policy({"model": model,
                                    "max_output_tokens": 64000,
                                    "max_tokens": 64000,
                                    "max_completion_tokens": 64000},
                                   model=model,
                                   protocol="openai-responses")
            self.assertEqual(r["max_output_tokens"], 128000)
            self.assertNotIn("max_tokens", r)             # foreign alias
            self.assertNotIn("max_completion_tokens", r)  # foreign alias
            r2 = apply_param_policy({"model": model}, model=model,
                                    protocol="openai-responses")
            self.assertEqual(r2["max_output_tokens"], 128000)



    # ── GPT family (added 2026-10-11 with the codex × GPT route) ──────
    # The pinned values below are the endpoint-verification README §6.5
    # required before GPT could enter the main matrix.  Every assertion
    # traces to a measured 4xx/200 against api.openai.com on that date.

    def test_gpt_responses_pins(self):
        """codex × GPT carries the Responses shape verbatim: codex's own
        ``reasoning`` dict survives (``context: "all_turns"``), the
        effort is pinned to the top rung of the Responses grid, a
        reasoning SUMMARY is requested — codex does not ask for one on a
        GPT-family name, so without this pin GPT runs would record no
        reasoning at all while the other families do — the per-call cap
        is the model's ceiling, and retention is forced off."""
        body = {"model": "gpt-5.6-luna", "stream": True,
                "input": [{"type": "message", "role": "user",
                           "content": [{"type": "input_text",
                                        "text": "hi"}]}],
                "reasoning": {"effort": "low", "context": "all_turns"},
                "store": True, "max_output_tokens": 4096}
        out = apply_param_policy(body, model="gpt-5.6-luna",
                                 protocol="openai-responses")
        # effort overwritten, context preserved (the merge, not replace),
        # summary added so the trace gets a reasoning block like every
        # other family's
        self.assertEqual(out["reasoning"],
                         {"effort": "max", "context": "all_turns",
                          "summary": "auto"})
        self.assertEqual(out["max_output_tokens"], 128000)
        self.assertEqual(out["store"], False)
        # input body never mutated
        self.assertEqual(body["reasoning"],
                         {"effort": "low", "context": "all_turns"})
        self.assertEqual(body["store"], True)
        self.assertEqual(body["max_output_tokens"], 4096)

    def test_gpt_responses_summary_survives_a_missing_reasoning_dict(self):
        """The summary pin must work when codex sends NO ``reasoning``
        block at all (the merge target is created, not required)."""
        out = apply_param_policy({"model": "gpt-5.6-luna"},
                                 model="gpt-5.6-luna",
                                 protocol="openai-responses")
        self.assertEqual(out["reasoning"],
                         {"effort": "max", "summary": "auto"})


    def test_gpt_strips_text_verbosity_only(self):
        """codex hard-codes ``text.verbosity="low"`` for GPT-family names
        only, which would make GPT runs systematically terser than every
        other row of the matrix.  The removal is surgical: a sibling
        ``text.format`` (a custom agent's JSON mode) survives, and an
        emptied ``text`` disappears so the trace's params audit shows
        the parameter as absent rather than as ``{}``."""
        with_format = apply_param_policy(
            {"model": "gpt-5.6-luna", "text": {"verbosity": "low",
                                               "format": {"type": "text"}}},
            model="gpt-5.6-luna", protocol="openai-responses")
        self.assertEqual(with_format["text"], {"format": {"type": "text"}})
        emptied = apply_param_policy(
            {"model": "gpt-5.6-luna", "text": {"verbosity": "low"}},
            model="gpt-5.6-luna", protocol="openai-responses")
        self.assertNotIn("text", emptied)

    def test_gpt_anthropic_gateway_pins_effort(self):
        """A GPT Anthropic gateway needs an explicit effort carrier (2.1.1)."""
        body = {"model": "gpt-5.6-luna", "max_tokens": 1000,
                "messages": [{"role": "user", "content": "hi"}]}
        pinned = apply_param_policy(body, model="gpt-5.6-luna", protocol="anthropic")
        self.assertEqual(pinned["output_config"]["effort"], "max")
        self.assertEqual(pinned["thinking"], {"type": "adaptive", "display": "summarized"})
        self.assertEqual(pinned["max_tokens"], 128000)
        self.assertEqual(body["max_tokens"], 1000)




class RecorderParamsTest(unittest.TestCase):
    """The trace gains the controlled-parameter snapshot + stop_reason
    (register §G)."""

    def test_request_params_and_response_stop_reason(self):
        rec = TrialRecorder(framework="t", trial_id="x",
                            model_name="glm-5.3-flash")
        rec.begin_turn()
        rec.record_request({"model": "glm-5.3-flash", "max_tokens": 128000,
                            "temperature": 1.0, "top_p": 1.0,
                            "thinking": {"type": "enabled"},
                            "reasoning": {"effort": "max"},
                            "stream": True, "messages": []},
                           protocol="anthropic")
        ev = rec.trace()["events"][-1]
        self.assertEqual(ev["params"]["max_tokens"], 128000)
        self.assertEqual(ev["params"]["thinking"], {"type": "enabled"})
        # The responses-route strength key (pinned for all three
        # families; added to the snapshot 2026-10-06) is auditable too.
        self.assertEqual(ev["params"]["reasoning"], {"effort": "max"})
        rec.record_response(rec.make_message_for_text("x"), input_tokens=1,
                            output_tokens=2, stop_reason="max_tokens")
        ev2 = rec.trace()["events"][-1]
        self.assertEqual(ev2["stop_reason"], "max_tokens")

    def test_gpt_route_params_are_auditable(self):
        """The GPT-family controlled parameters land in the snapshot
        (2026-10-11): ``reasoning`` (effort + summary), the responses cap
        spelling, ``store`` and ``include``.

        ``text`` is the interesting one — it must appear when the body
        still HAS it (a sibling ``text.format`` survives the policy's
        surgical verbosity removal) and be truly absent when it does
        not, because the snapshot's rule is "only keys PRESENT in the
        body are captured": a fabricated entry would misreport a
        parameter the model never received."""
        rec = TrialRecorder(framework="codex", trial_id="g",
                            model_name="gpt-5.6-luna")
        rec.begin_turn()
        rec.record_request(
            {"model": "gpt-5.6-luna",
             "reasoning": {"effort": "max", "context": "all_turns",
                           "summary": "auto"},
             "max_output_tokens": 128000, "store": False,
             "include": ["reasoning.encrypted_content"],
             "text": {"format": {"type": "json_schema"}},
             "stream": True, "input": []},
            protocol="openai-responses")
        params = rec.trace()["events"][-1]["params"]
        self.assertEqual(params["reasoning"]["effort"], "max")
        self.assertEqual(params["reasoning"]["summary"], "auto")
        self.assertEqual(params["max_output_tokens"], 128000)
        self.assertEqual(params["store"], False)
        self.assertEqual(params["include"],
                         ["reasoning.encrypted_content"])
        self.assertEqual(params["text"], {"format": {"type": "json_schema"}})

        # ...and an absent key stays absent
        rec.begin_turn()
        rec.record_request({"model": "gpt-5.6-luna", "store": False},
                           protocol="openai-responses")
        params2 = rec.trace()["events"][-1]["params"]
        self.assertNotIn("text", params2)
        self.assertNotIn("include", params2)

class BridgePolicyIntegrationTest(unittest.IsolatedAsyncioTestCase):
    """End-to-end: a claude-shaped request through the REAL proxy chain
    reaches the capture backend with the pinned values, and the trace
    snapshot matches what the backend received."""

    async def test_policy_applied_end_to_end(self):
        import httpx

        with tempfile.TemporaryDirectory() as tmp:
            echo = EchoBackend(log_dir=tmp, model="glm-5.3-flash")
            eport = await echo.start(host="127.0.0.1", port=0)
            proxy = BridgeProxy(backend_url=f"http://127.0.0.1:{eport}",
                                api_key="k", model_name="glm-5.3-flash")
            try:
                pport = await proxy.start()
                rec = TrialRecorder(framework="t", trial_id="t1",
                                    model_name="glm-5.3-flash")
                proxy.new_trial("t1", max_output_tokens=0, recorder=rec)
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(
                        f"http://127.0.0.1:{pport}/anthropic/v1/messages",
                        headers={"Authorization": "Bearer trial-t1"},
                        json={"model": "glm-5.3-flash",
                              "max_tokens": 128000, "stream": True,
                              "thinking": {"type": "adaptive",
                                           "display": "omitted"},
                              "messages": [{"role": "user",
                                            "content": "hi"}]})
                    self.assertEqual(resp.status_code, 200)
                record = json.loads(
                    (Path(tmp) / "requests.jsonl").read_text(
                        encoding="utf-8").strip().splitlines()[-1])
                self.assertEqual(record["model_field"], "glm-5.3-flash")
                self.assertEqual(record["body"]["thinking"],
                                 {"type": "enabled"})
                # sampling is unpinned (register §7-5): NOT on the wire
                self.assertNotIn("temperature", record["body"])
                self.assertNotIn("top_p", record["body"])
                events = rec.trace()["events"]
                ev_req = [e for e in events
                          if e.get("action") == "request"][-1]
                self.assertEqual(ev_req["params"]["thinking"],
                                 {"type": "enabled"})
                ev_resp = [e for e in events
                           if e.get("action") == "response"][-1]
                self.assertEqual(ev_resp["stop_reason"], "end_turn")
            finally:
                await proxy.close()
                await echo.close()

    async def test_qwen_search_switches_stripped_end_to_end(self):
        """Qwen + responses route through the REAL proxy chain: both web
        channels are closed on the wire — the parameter-channel switches
        (``enable_search`` / ``search_options``) are removed by the
        parameter policy, and the tool-declaration ``{"type":
        "web_search"}`` is removed by the type-aware strip; the
        responses seriality pin rides along."""
        import httpx

        with tempfile.TemporaryDirectory() as tmp:
            echo = EchoBackend(log_dir=tmp, model="qwen3.8-flash")
            eport = await echo.start(host="127.0.0.1", port=0)
            proxy = BridgeProxy(backend_url=f"http://127.0.0.1:{eport}",
                                api_key="k", model_name="qwen3.8-flash")
            try:
                pport = await proxy.start()
                rec = TrialRecorder(framework="codex", trial_id="t2",
                                    model_name="qwen3.8-flash")
                proxy.new_trial("t2", max_output_tokens=0, recorder=rec)
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(
                        f"http://127.0.0.1:{pport}/openai/v1/responses",
                        headers={"Authorization": "Bearer trial-t2"},
                        json={"model": "qwen3.8-flash", "stream": True,
                              "input": "hi",
                              "parallel_tool_calls": True,
                              "enable_search": True,
                              "search_options": {"forced_search": True},
                              "tools": [
                                  {"type": "web_search"},
                                  {"type": "function",
                                   "name": "exec_command"}]})
                    self.assertEqual(resp.status_code, 200)
                record = json.loads(
                    (Path(tmp) / "requests.jsonl").read_text(
                        encoding="utf-8").strip().splitlines()[-1])
                body = record["body"]
                # parameter channel (param_policy) and tool channel
                # (wire.strip_spawn_tools) are BOTH closed
                self.assertNotIn("enable_search", body)
                self.assertNotIn("search_options", body)
                self.assertEqual([t.get("type") for t in body["tools"]],
                                 ["function"])
                self.assertIs(body["parallel_tool_calls"], True)
                self.assertEqual(body["max_output_tokens"], 128000)
                self.assertEqual(body["reasoning"]["effort"], "max")
            finally:
                await proxy.close()
                await echo.close()

    async def test_qwen_anthropic_effort_without_budget_end_to_end(self):
        """The real proxy must promote low effort and remove both budgets."""
        import httpx

        with tempfile.TemporaryDirectory() as tmp:
            echo = EchoBackend(log_dir=tmp, model="qwen3.8-flash")
            eport = await echo.start(host="127.0.0.1", port=0)
            proxy = BridgeProxy(backend_url=f"http://127.0.0.1:{eport}",
                                api_key="k", model_name="qwen3.8-flash")
            try:
                pport = await proxy.start()
                rec = TrialRecorder(framework="claude-code", trial_id="t3",
                                    model_name="qwen3.8-flash")
                proxy.new_trial("t3", max_output_tokens=0, recorder=rec)
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(
                        f"http://127.0.0.1:{pport}/anthropic/v1/messages",
                        headers={"Authorization": "Bearer trial-t3"},
                        json={"model": "qwen3.8-flash",
                              "max_tokens": 128000, "stream": True,
                              "output_config": {"effort": "low"},
                              "thinking_budget": 1024,
                              "thinking": {"type": "adaptive",
                                           "display": "omitted", "budget_tokens": 1024},
                              "messages": [{"role": "user",
                                            "content": "hi"}]})
                    self.assertEqual(resp.status_code, 200)
                record = json.loads(
                    (Path(tmp) / "requests.jsonl").read_text(
                        encoding="utf-8").strip().splitlines()[-1])
                body = record["body"]
                self.assertEqual(body["output_config"], {"effort": "max"})
                self.assertEqual(body["thinking"], {"type": "enabled"})
                self.assertNotIn("thinking_budget", body)
                self.assertEqual(body["max_tokens"], 128000)
            finally:
                await proxy.close()
                await echo.close()

    async def test_gpt_codex_end_to_end(self):
        """codex × GPT through the REAL proxy chain (2026-10-11): the
        code-mode body keeps codex's nested tool declarations — minus
        the disabled ones — and picks up the harness pins (effort max,
        the 128000 cap, retention off) while losing the codex-side
        ``text.verbosity`` that would otherwise make GPT runs terser
        than every other family.

        This is the end-to-end counterpart of the unit pins: it proves
        the strip, the policy and the responses handler compose on the
        route without any one of them undoing another."""
        import httpx

        # The nested set carries a DISABLED definition on purpose: without
        # one, deleting the nested-site strip entirely would still pass
        # this test (the fixture would never exercise it).  ``web_search``
        # is the real escape-hatch candidate for this route.
        nested = {"type": "additional_tools", "role": "developer",
                  "tools": [{"type": "custom", "name": "exec",
                             "format": {"type": "text"}},
                            {"type": "function", "name": "wait"},
                            {"type": "web_search"}]}
        with tempfile.TemporaryDirectory() as tmp:
            echo = EchoBackend(log_dir=tmp, model="gpt-5.6-luna")
            eport = await echo.start(host="127.0.0.1", port=0)
            proxy = BridgeProxy(backend_url=f"http://127.0.0.1:{eport}",
                                api_key="k", model_name="gpt-5.6-luna")
            try:
                pport = await proxy.start()
                rec = TrialRecorder(framework="codex", trial_id="t4",
                                    model_name="gpt-5.6-luna")
                proxy.new_trial("t4", max_output_tokens=0, recorder=rec)
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(
                        f"http://127.0.0.1:{pport}/openai/v1/responses",
                        headers={"Authorization": "Bearer trial-t4"},
                        json={"model": "gpt-5.6-luna", "stream": True,
                              "store": True,
                              "input": [nested,
                                        {"type": "message", "role": "user",
                                         "content": [{"type": "input_text",
                                                      "text": "hi"}]}],
                              "tool_choice": "auto",
                              "reasoning": {"effort": "low",
                                            "context": "all_turns"},
                              "text": {"verbosity": "low"},
                              "include": ["reasoning.encrypted_content"]})
                    self.assertEqual(resp.status_code, 200)
                record = json.loads(
                    (Path(tmp) / "requests.jsonl").read_text(
                        encoding="utf-8").strip().splitlines()[-1])
                body = record["body"]
                # codex's nested tool declarations survive, minus the
                # disabled one — the nested-site strip is genuinely
                # exercised (drop it and this assertion fails)
                self.assertEqual(
                    [t.get("name") or t.get("type")
                     for t in body["input"][0]["tools"]], ["exec", "wait"])
                self.assertNotIn("web_search",
                                 str(body["input"][0]["tools"]))
                # harness pins
                self.assertEqual(body["reasoning"]["effort"], "max")
                self.assertEqual(body["reasoning"]["context"], "all_turns")
                self.assertEqual(body["max_output_tokens"], 128000)
                self.assertEqual(body["store"], False)
                self.assertNotIn("parallel_tool_calls", body)
                # the codex-side verbosity confound is gone
                self.assertNotIn("text", body)
                self.assertNotIn("temperature", body)
                self.assertNotIn("max_tokens", body)
                # the trace records the pinned effort (the audit trail)
                events = rec.trace()["events"]
                ev_req = [e for e in events
                          if e.get("action") == "request"][-1]
                self.assertEqual(ev_req["params"]["reasoning"]["effort"],
                                 "max")
                self.assertEqual(ev_req["params"]["store"], False)
                self.assertNotIn("text", ev_req["params"])
            finally:
                await proxy.close()
                await echo.close()
