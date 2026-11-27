import unittest

from cgbench.recorder import OpenAIResponsesStreamAggregator
from cgbench.retry_policy import retryable_body_error
from cgbench.wire_observation import WireObservation


class TestStreamRetryPolicy(unittest.TestCase):
    def test_flat_responses_error_is_preserved_and_classified(self):
        observer = WireObservation(OpenAIResponsesStreamAggregator())
        observer.on_chunk({'type':'error', 'code':'rate_limit_exceeded', 'message':'Slow down'})
        self.assertEqual(observer.stop_reason, 'api_error')
        self.assertEqual(observer.upstream_error['code'], 'rate_limit_exceeded')
        self.assertTrue(retryable_body_error('/responses', observer.upstream_error))
        self.assertFalse(observer.message()['metadata']['wire_observation']['complete'])

    def test_structured_permanent_cause_takes_precedence(self):
        for error, status in [
            ({'type':'rate_limit_error', 'details':{'error_code':'workspace_spend_limit_reached'}}, 429),
            ({'type':'api_error', 'code':'authentication_error'}, 500),
            ({'type':'api_error'}, 403),
        ]:
            with self.subTest(error=error, status=status):
                self.assertFalse(retryable_body_error('/v1/messages', error, reported_status=status))

    def test_unknown_error_requires_transient_status(self):
        error = {'code':'provider_specific_failure'}
        self.assertFalse(retryable_body_error('/responses', error))
        self.assertTrue(retryable_body_error('/responses', error, reported_status=504))
        self.assertFalse(retryable_body_error('/responses', error, reported_status=504, retry_hint='false'))
