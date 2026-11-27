"""Output-token cap gate (BudgetGate).

The token **budget** (a hard gate on total tokens) was retired — the
benchmark's standard is now the **output token count**: the gate only
accumulates each response's completion tokens and trips as soon as
``cap_tokens`` is reached (grace → cutoff).  No budget warning is
injected on the prompt side any more (see ``config._SAMPLING_HINT``);
curve sampling (taking the best solution in workdir/ every fixed number
of output tokens) is owned by ``progress.ProgressSampler`` — this module
owns only the cap gate itself.

``BudgetGate`` is the ACTIVE gate: the thin bridge proxy drives it
directly — ``decide()`` before forwarding a request, ``add_usage()``
after each response stream completes (the proxy relays the completion
token count to the progress sampler at the same time).  No separate
bridge-side accounting exists.

(The ``BudgetModel`` Model-wrapper test carrier and
``BudgetExceededError`` were removed — the production gate is now
tested directly by the smoke tests, and the proxy-level integration
tests cover its grace/cutoff end-to-end.)

Final candidate selection uses the independent judge in environments.py;
this module only owns the cap gate.
"""

import threading


#: Synthetic "grace turn" message (module-level single source — the
#: proxy's grace-response synthesis and the smoke-test paths share it).
#: Wording states the mechanism that actually runs (post-run salvage of
#: the best valid workdir/ candidate) so the agent stops instead of
#: fruitlessly retrying: this synthetic reply IS the model's final
#: output, and the very next API request is rejected.
CAP_MESSAGE = (
    "## ⛔ OUTPUT TOKEN CAP REACHED — RUN TERMINATING\n\n"
    "This task has consumed its per-task output-token cap. No further API "
    "requests can be made — every subsequent call is rejected.\n\n"
    "Your solution will be collected automatically after this run:\n"
    "- If `workdir/Final.py` exists and passes verification, it is used.\n"
    "- Otherwise the harness salvages the shortest VALID solution "
    "already present in `workdir/`.\n\n"
    "STOP now. Do not make any further attempts."
)


class BudgetGate:
    """Output-token cap state machine (bridge proxy).

    The thin proxy drives it directly — ``decide()`` before forwarding
    a request, ``add_usage()`` after each response stream completes.

    Semantics: the gate trips on **cumulative output
    (completion) tokens**, NOT total tokens — the benchmark's standard
    is output-token spend, and prompt tokens (which simply grow with the
    conversation) must not force an early cutoff.  The progress curve is
    sampled by ``ProgressSampler`` at fixed output-token intervals;
    this gate only enforces the safety cap.
    """

    def __init__(self, cap_tokens: int) -> None:
        if cap_tokens <= 0:
            raise ValueError("BudgetGate requires cap_tokens > 0")
        self._cap = cap_tokens
        #: Defensive only: a trial's gate is touched from its own event
        #: loop (handler coroutines + the runner's post-exec reads), so
        #: there is no real cross-thread concurrency today — the lock
        #: guards against a future multi-loop arrangement.
        self._lock = threading.Lock()
        self._cumulative_prompt = 0
        self._cumulative_completion = 0
        self._exceeded = False
        self._grace_given = False

    # ── Usage tracking ───────────────────────────────────────────────
    @property
    def prompt_tokens(self) -> int:
        return self._cumulative_prompt

    @property
    def completion_tokens(self) -> int:
        return self._cumulative_completion

    @property
    def total_tokens(self) -> int:
        return self._cumulative_prompt + self._cumulative_completion

    @property
    def exceeded(self) -> bool:
        return self._exceeded

    @property
    def at_cap(self) -> bool:
        """Read-only check for auxiliary calls, without consuming the grace turn."""
        return self._cumulative_completion >= self._cap

    def add_usage(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        with self._lock:
            self._cumulative_prompt += int(input_tokens or 0)
            self._cumulative_completion += int(output_tokens or 0)

    # ── Cap gate ─────────────────────────────────────────────────────
    def decide(self) -> str:
        """``'ok'`` (forward) | ``'grace'`` (first over-cap — deliver
        the synthetic OUTPUT TOKEN CAP REACHED turn) | ``'cutoff'``
        (reject).

        Decision: the ``cap - max_tokens`` pre-deduction is gone.  The
        old pre-deduction semantics (``total + max_tokens >= cap``) let
        a 1M budget trip at ~872K, wasting one max_tokens of headroom;
        the current semantics stop once **cumulative output tokens reach
        the cap** (prompt tokens are not counted).  The cost: the last
        response stream may push the cumulative count past the cap by up
        to one stream's output — a physical limit of streamed
        forwarding, which cannot be intercepted mid-stream (a hard
        truncation would produce a malformed response).
        """
        with self._lock:
            _trip = self._cumulative_completion >= self._cap
            if _trip:
                self._exceeded = True
                if not self._grace_given:
                    self._grace_given = True
                    return "grace"
                return "cutoff"
            return "ok"
