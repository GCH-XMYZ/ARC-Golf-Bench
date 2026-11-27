"""Bounded retries and health local to one experiment's upstream traffic."""
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
import math
import random
import threading
import time

RETRY_HTTP = frozenset({408, 429, 500, 502, 503, 504, 529})
FATAL_ACCOUNT_CODES = frozenset({'insufficient_quota', 'insufficient_balance', 'credit_balance_too_low',
                               'account_deactivated', 'billing_hard_limit_reached',
                               'organization_spend_limit_reached', 'workspace_spend_limit_reached'})
PERMANENT_ERROR_CODES = FATAL_ACCOUNT_CODES | {
    'invalid_request_error', 'invalid_prompt', 'authentication_error', 'invalid_api_key',
    'permission_error', 'permission_denied', 'not_found_error', 'model_not_found',
    'request_too_large', 'context_length_exceeded', 'content_filter', 'bio_policy',
    'misalignment_policy_violation', 'data_residency_mismatch',
}
TRANSIENT_BODY_CODES = {
    '/responses': frozenset({'server_error', 'rate_limit_exceeded', 'vector_store_timeout',
                             'slow_down', 'server_is_overloaded'}),
    '/v1/messages': frozenset({'api_error', 'overloaded_error', 'timeout_error', 'rate_limit_error'}),
}


def provider_error_codes(error):
    if not isinstance(error, dict):
        return set()
    details = error.get('details')
    detail_code = details.get('error_code') if isinstance(details, dict) else None
    return {value for value in (error.get('code'), error.get('type'), detail_code)
            if isinstance(value, str)}


def retryable_body_error(path, error, *, reported_status=None, retry_hint=None):
    """Classify an error envelope after a successful HTTP response."""
    codes = provider_error_codes(error)
    if retry_hint == 'false' or codes & PERMANENT_ERROR_CODES:
        return False
    if type(reported_status) is int and reported_status >= 400:
        return reported_status in RETRY_HTTP
    return bool(codes & TRANSIENT_BODY_CODES.get(path, frozenset()))


@dataclass(frozen=True)
class RetryPolicy:
    delays: tuple = (15., 30., 60.)
    jitter: float = .2
    max_wait: float = 300.

    def delay(self, index):
        return self.delays[index] * (1 + random.uniform(0, self.jitter))


def retry_after(value, now=None):
    if not value:
        return None
    try:
        seconds = float(value)
    except (ValueError, TypeError):
        try:
            seconds = parsedate_to_datetime(value).timestamp() - (time.time() if now is None else now)
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0., seconds) if math.isfinite(seconds) else None


class BackendHealth:
    """One instance per experiment; never logs credentials.

    Production batch jobs never share this object, including when they use
    the same model endpoint/key. A failure only blocks its own experiment.
    """
    def __init__(self, *, clock=time.monotonic, threshold=3, cooldown=30.):
        self.clock = clock
        self.threshold = threshold
        self.cooldown = cooldown
        self.lock = threading.Lock()
        self.until = 0.
        self.failures = 0
        self.epoch = 0
        self.probe = None
        self.fatal = None

    def admission(self, owner):
        with self.lock:
            if self.fatal:
                return 0., self.epoch, self.fatal
            wait = max(0., self.until - self.clock())
            if wait:
                return wait, self.epoch, None
            if self.failures >= self.threshold:
                if self.probe not in (None, owner):
                    return .25, self.epoch, None
                self.probe = owner
            return 0., self.epoch, None

    def defer(self, seconds):
        with self.lock:
            self.until = max(self.until, self.clock() + seconds)
            self.epoch += 1

    def failed(self, owner, fatal=None):
        with self.lock:
            self.failures += 1
            self.epoch += 1
            if self.probe == owner:
                self.probe = None
            if fatal:
                self.fatal = fatal
            if self.failures >= self.threshold:
                self.until = max(self.until, self.clock() + self.cooldown)

    def succeeded(self, owner, epoch):
        with self.lock:
            if self.epoch == epoch:
                self.failures = 0
                self.probe = None
            elif self.probe == owner:
                self.probe = None

    def release(self, owner):
        with self.lock:
            if self.probe == owner:
                self.probe = None
