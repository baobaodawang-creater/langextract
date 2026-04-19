# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for OpenAI Batch API functionality."""

import json
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from langextract.core import data
from langextract.providers import openai
from langextract.providers import openai_batch as ob


def create_mock_batch(
    batch_id="batch_abc123",
    status="completed",
    output_file_id="file_output_123",
):
  """Create a mock OpenAI Batch object for testing."""
  batch = mock.Mock()
  batch.id = batch_id
  batch.status = status
  batch.output_file_id = output_file_id
  batch.input_file_id = "file_input_123"
  batch.request_counts = mock.Mock()
  batch.request_counts.total = 2
  batch.request_counts.completed = 2
  batch.request_counts.failed = 0
  return batch


def _create_batch_response(custom_id, text_content):
  """Helper to create a batch output line in OpenAI format."""
  if not isinstance(text_content, str):
    text_content = json.dumps(text_content, separators=(",", ":"))
  return json.dumps({
      "custom_id": custom_id,
      "response": {
          "status_code": 200,
          "request_id": "req_123",
          "body": {
              "id": "chatcmpl_123",
              "object": "chat.completion",
              "choices": [
                  {
                      "index": 0,
                      "message": {
                          "role": "assistant",
                          "content": text_content,
                      },
                      "finish_reason": "stop",
                  }
              ],
          },
      },
  })


def _create_batch_error(custom_id, code, message):
  """Helper to create a batch output line with error."""
  return json.dumps({
      "custom_id": custom_id,
      "error": {
          "code": code,
          "message": message,
      },
  })


class TestOpenAIBatchAPI(absltest.TestCase):
  """Test OpenAI Batch API routing and functionality."""

  @mock.patch("openai.OpenAI")
  def test_batch_routing_enabled_threshold_met(self, mock_openai_class):
    """Test that batch API is used when enabled and threshold is met."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_client.files.create.return_value = mock.Mock(id="file_input_123")

    job = create_mock_batch()
    mock_client.batches.create.return_value = job
    mock_client.batches.retrieve.return_value = job

    mock_file_content = mock.Mock()
    mock_file_content.text = "\n".join([
        _create_batch_response("idx-0", {"ok": 1}),
        _create_batch_response("idx-1", {"ok": 2}),
    ])
    mock_client.files.content.return_value = mock_file_content

    model = openai.OpenAILanguageModel(
        model_id="gpt-4o-mini",
        api_key="test-key",
        batch={
            "enabled": True,
            "threshold": 2,
            "poll_interval": 1,
            "timeout": 10,
        },
    )
    prompts = ["p1", "p2"]
    outs = list(model.infer(prompts))

    self.assertLen(outs, 2)
    self.assertEqual(outs[0][0].output, '{"ok":1}')
    self.assertEqual(outs[1][0].output, '{"ok":2}')

    mock_client.files.create.assert_called()
    mock_client.batches.create.assert_called()
    mock_client.files.content.assert_called()

  @mock.patch("openai.OpenAI")
  def test_batch_create_called_with_correct_params(self, mock_openai_class):
    """Test that batches.create is called with correct OpenAI API parameters."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_client.files.create.return_value = mock.Mock(id="file_input_123")

    job = create_mock_batch()
    mock_client.batches.create.return_value = job
    mock_client.batches.retrieve.return_value = job

    mock_file_content = mock.Mock()
    mock_file_content.text = _create_batch_response("idx-0", {"result": "ok"})
    mock_client.files.content.return_value = mock_file_content

    model = openai.OpenAILanguageModel(
        model_id="gpt-4o-mini",
        api_key="test-key",
        batch={
            "enabled": True,
            "threshold": 1,
            "poll_interval": 1,
            "timeout": 10,
        },
    )
    list(model.infer(["test prompt"]))

    mock_client.batches.create.assert_called_once()
    call_kwargs = mock_client.batches.create.call_args.kwargs

    self.assertEqual(call_kwargs["input_file_id"], "file_input_123")
    self.assertEqual(call_kwargs["endpoint"], "/v1/chat/completions")
    self.assertEqual(call_kwargs["completion_window"], "24h")

  @mock.patch("openai.OpenAI")
  def test_batch_retrieve_polls_until_complete(self, mock_openai_class):
    """Test that batches.retrieve is called repeatedly until completion."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_client.files.create.return_value = mock.Mock(id="file_input_123")

    job_pending = create_mock_batch(status="in_progress")
    job_completed = create_mock_batch(status="completed")

    mock_client.batches.create.return_value = job_pending
    mock_client.batches.retrieve.side_effect = [
        job_pending,
        job_pending,
        job_completed,
    ]

    mock_file_content = mock.Mock()
    mock_file_content.text = _create_batch_response("idx-0", {"result": "ok"})
    mock_client.files.content.return_value = mock_file_content

    model = openai.OpenAILanguageModel(
        model_id="gpt-4o-mini",
        api_key="test-key",
        batch={
            "enabled": True,
            "threshold": 1,
            "poll_interval": 0.01,
            "timeout": 10,
        },
    )
    list(model.infer(["test prompt"]))

    self.assertGreaterEqual(mock_client.batches.retrieve.call_count, 2)

  @mock.patch("openai.OpenAI")
  def test_realtime_when_disabled(self, mock_openai_class):
    """Test that real-time API is used when batch is disabled."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client
    mock_response = mock.Mock()
    mock_response.choices = [
        mock.Mock(message=mock.Mock(content='{"ok":1}'))
    ]
    mock_client.chat.completions.create.return_value = mock_response

    model = openai.OpenAILanguageModel(
        model_id="gpt-4o-mini",
        api_key="test-key",
        batch={"enabled": False},
    )
    outs = list(model.infer(["hello"]))

    self.assertLen(outs, 1)
    self.assertEqual(outs[0][0].output, '{"ok":1}')
    mock_client.chat.completions.create.assert_called()
    mock_client.batches.create.assert_not_called()

  @mock.patch("openai.OpenAI")
  def test_realtime_when_below_threshold(self, mock_openai_class):
    """Test that real-time API is used when prompt count is below threshold."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client
    mock_response = mock.Mock()
    mock_response.choices = [
        mock.Mock(message=mock.Mock(content='{"ok":1}'))
    ]
    mock_client.chat.completions.create.return_value = mock_response

    model = openai.OpenAILanguageModel(
        model_id="gpt-4o-mini",
        api_key="test-key",
        batch={
            "enabled": True,
            "threshold": 10,
        },
    )
    outs = list(model.infer(["hello"]))

    self.assertLen(outs, 1)
    self.assertEqual(outs[0][0].output, '{"ok":1}')
    mock_client.chat.completions.create.assert_called()
    mock_client.batches.create.assert_not_called()

  @mock.patch("langextract.providers.openai.openai_batch.infer_batch")
  @mock.patch("openai.OpenAI")
  def test_batch_with_json_format(self, mock_openai_class, mock_infer_batch):
    """Test that batch API with JSON format passes schema_dict and system_instruction."""
    mock_infer_batch.return_value = ['{"name": "test"}']

    model = openai.OpenAILanguageModel(
        model_id="gpt-4o-mini",
        api_key="test-key",
        format_type=data.FormatType.JSON,
        batch={
            "enabled": True,
            "threshold": 1,
            "poll_interval": 1,
            "timeout": 10,
        },
    )

    outs = list(model.infer(["test prompt"]))

    self.assertLen(outs, 1)

    mock_infer_batch.assert_called_once()
    call_kwargs = mock_infer_batch.call_args.kwargs

    self.assertEqual(call_kwargs["schema_dict"], {"type": "object"})
    self.assertEqual(
        call_kwargs["system_instruction"],
        "You are a helpful assistant that responds in JSON format."
    )

  @mock.patch("langextract.providers.openai.openai_batch.infer_batch")
  @mock.patch("openai.OpenAI")
  def test_batch_with_yaml_format(self, mock_openai_class, mock_infer_batch):
    """Test that batch API with YAML format passes system_instruction."""
    mock_infer_batch.return_value = ['name: test']

    model = openai.OpenAILanguageModel(
        model_id="gpt-4o-mini",
        api_key="test-key",
        format_type=data.FormatType.YAML,
        batch={
            "enabled": True,
            "threshold": 1,
            "poll_interval": 1,
            "timeout": 10,
        },
    )

    list(model.infer(["test prompt"]))

    mock_infer_batch.assert_called_once()
    call_kwargs = mock_infer_batch.call_args.kwargs

    self.assertIsNone(call_kwargs["schema_dict"])
    self.assertEqual(
        call_kwargs["system_instruction"],
        "You are a helpful assistant that responds in YAML format."
    )

  @mock.patch("openai.OpenAI")
  def test_batch_error_handling(self, mock_openai_class):
    """Test that batch errors are properly handled and raised."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client
    mock_client.batches.create.side_effect = Exception("Batch API error")

    model = openai.OpenAILanguageModel(
        model_id="gpt-4o-mini",
        api_key="test-key",
        batch={
            "enabled": True,
            "threshold": 1,
        },
    )

    with self.assertRaisesRegex(Exception, "OpenAI Batch API error"):
      list(model.infer(["test prompt"]))

  @mock.patch("openai.OpenAI")
  def test_batch_failed_status_raises(self, mock_openai_class):
    """Test that batch with failed status raises exception."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_client.files.create.return_value = mock.Mock(id="file_input_123")

    job_failed = create_mock_batch(status="failed")
    job_failed.errors = {"message": "Server error"}

    mock_client.batches.create.return_value = create_mock_batch(status="in_progress")
    mock_client.batches.retrieve.return_value = job_failed

    model = openai.OpenAILanguageModel(
        model_id="gpt-4o-mini",
        api_key="test-key",
        batch={
            "enabled": True,
            "threshold": 1,
            "poll_interval": 0.01,
            "timeout": 10,
        },
    )

    with self.assertRaisesRegex(Exception, "OpenAI Batch job failed"):
      list(model.infer(["test prompt"]))

  @mock.patch("openai.OpenAI")
  def test_file_based_ordering(self, mock_openai_class):
    """Test that file-based results are returned in correct order."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    prompts = ["prompt 0", "prompt 1", "prompt 2"]

    mock_client.files.create.return_value = mock.Mock(id="file_input_123")

    job = create_mock_batch()
    mock_client.batches.create.return_value = job
    mock_client.batches.retrieve.return_value = job

    mock_file_content = mock.Mock()
    mock_file_content.text = "\n".join([
        _create_batch_response("idx-2", "response 2"),
        _create_batch_response("idx-0", "response 0"),
        _create_batch_response("idx-1", "response 1"),
    ])
    mock_client.files.content.return_value = mock_file_content

    model = openai.OpenAILanguageModel(
        model_id="gpt-4o-mini",
        api_key="test-key",
        batch={
            "enabled": True,
            "threshold": 1,
            "poll_interval": 1,
            "timeout": 10,
        },
    )

    results = list(model.infer(prompts))

    self.assertListEqual(
        [r[0].output for r in results],
        ["response 0", "response 1", "response 2"],
    )

  @mock.patch("openai.OpenAI")
  def test_max_prompts_per_job(self, mock_openai_class):
    """Test that requests are split into multiple batch jobs when they exceed max_prompts_per_job."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    prompts = ["p1", "p2", "p3", "p4", "p5"]
    max_prompts_per_job = 2

    mock_client.files.create.return_value = mock.Mock(id="file_input_123")

    job0 = create_mock_batch(output_file_id="file_out_0")
    job1 = create_mock_batch(output_file_id="file_out_1")
    job2 = create_mock_batch(output_file_id="file_out_2")

    mock_client.batches.create.side_effect = [job0, job1, job2]
    mock_client.batches.retrieve.side_effect = [job0, job1, job2]

    def files_content_side_effect(file_id):
      mock_content = mock.Mock()
      if file_id == "file_out_0":
        mock_content.text = "\n".join([
            _create_batch_response("idx-0", "r1"),
            _create_batch_response("idx-1", "r2"),
        ])
      elif file_id == "file_out_1":
        mock_content.text = "\n".join([
            _create_batch_response("idx-0", "r3"),
            _create_batch_response("idx-1", "r4"),
        ])
      elif file_id == "file_out_2":
        mock_content.text = _create_batch_response("idx-0", "r5")
      return mock_content

    mock_client.files.content.side_effect = files_content_side_effect

    model = openai.OpenAILanguageModel(
        model_id="gpt-4o-mini",
        api_key="test-key",
        batch={
            "enabled": True,
            "threshold": 1,
            "max_prompts_per_job": max_prompts_per_job,
            "poll_interval": 1,
            "timeout": 10,
        },
    )

    results = list(model.infer(prompts))

    self.assertEqual(mock_client.batches.create.call_count, 3)
    self.assertListEqual(
        [r[0].output for r in results], ["r1", "r2", "r3", "r4", "r5"]
    )

  @mock.patch("openai.OpenAI")
  def test_batch_item_error(self, mock_openai_class):
    """Test that batch item errors raise exception."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_client.files.create.return_value = mock.Mock(id="file_input_123")

    job = create_mock_batch()
    mock_client.batches.create.return_value = job
    mock_client.batches.retrieve.return_value = job

    mock_file_content = mock.Mock()
    mock_file_content.text = _create_batch_error("idx-0", "server_error", "Internal error")
    mock_client.files.content.return_value = mock_file_content

    model = openai.OpenAILanguageModel(
        model_id="gpt-4o-mini",
        api_key="test-key",
        batch={
            "enabled": True,
            "threshold": 1,
            "poll_interval": 1,
            "timeout": 10,
        },
    )

    with self.assertRaisesRegex(Exception, "OpenAI Batch item error"):
      list(model.infer(["test"]))

  @mock.patch("openai.OpenAI")
  def test_batch_item_error_ignored(self, mock_openai_class):
    """Test that batch item errors are ignored when ignore_item_errors=True."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_client.files.create.return_value = mock.Mock(id="file_input_123")

    job = create_mock_batch()
    mock_client.batches.create.return_value = job
    mock_client.batches.retrieve.return_value = job

    mock_file_content = mock.Mock()
    mock_file_content.text = "\n".join([
        _create_batch_error("idx-0", "server_error", "Internal error"),
        _create_batch_response("idx-1", "response 1"),
    ])
    mock_client.files.content.return_value = mock_file_content

    model = openai.OpenAILanguageModel(
        model_id="gpt-4o-mini",
        api_key="test-key",
        batch={
            "enabled": True,
            "threshold": 1,
            "poll_interval": 1,
            "timeout": 10,
            "ignore_item_errors": True,
        },
    )

    results = list(model.infer(["test1", "test2"]))

    self.assertEqual(results[0][0].output, "")
    self.assertEqual(results[1][0].output, "response 1")


class BatchConfigValidationTest(parameterized.TestCase):
  """Test BatchConfig validation logic."""

  @parameterized.named_parameters(
      dict(testcase_name="threshold_lt_1", threshold=0),
      dict(testcase_name="poll_interval_le_0", poll_interval=0),
      dict(testcase_name="timeout_le_0", timeout=0),
      dict(testcase_name="max_prompts_per_job_le_0", max_prompts_per_job=0),
  )
  def test_validation_errors(self, **overrides):
    """Verify validation errors for invalid config values."""
    with self.assertRaises(ValueError):
      ob.BatchConfig(**overrides)

  def test_completion_window_validation(self):
    """Verify completion_window must be '24h'."""
    with self.assertRaises(ValueError):
      ob.BatchConfig(completion_window="48h")

    ob.BatchConfig(completion_window="24h")

  def test_from_dict_with_none(self):
    """Test that from_dict(None) returns default config."""
    cfg = ob.BatchConfig.from_dict(None)
    self.assertFalse(cfg.enabled)
    self.assertEqual(cfg.threshold, 50)

  def test_from_dict_with_unknown_keys(self):
    """Test that unknown keys are ignored with warning."""
    with mock.patch("absl.logging.warning") as mock_warning:
      cfg = ob.BatchConfig.from_dict({
          "enabled": True,
          "unknown_key": "should_be_ignored",
      })
      self.assertTrue(cfg.enabled)
      mock_warning.assert_called_once()


class EmptyAndPaddingTest(absltest.TestCase):
  """Test empty prompt handling and result padding/trimming."""

  def test_empty_prompts_fast_path(self):
    """Verify empty prompts return immediately without API calls."""
    mock_client = mock.Mock()
    outs = ob.infer_batch(
        client=mock_client,
        model_id="gpt-4o-mini",
        prompts=[],
        schema_dict=None,
        gen_config={},
        cfg=ob.BatchConfig(
            enabled=True,
            poll_interval=1,
            timeout=10,
        ),
    )
    self.assertEqual(outs, [])
    mock_client.files.create.assert_not_called()

  @mock.patch("openai.OpenAI")
  def test_file_pad_to_expected_count(self, mock_openai_class):
    """Verify padding to maintain 1:1 alignment with input prompts."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_client.files.create.return_value = mock.Mock(id="file_input_123")

    job = create_mock_batch()
    mock_client.batches.create.return_value = job
    mock_client.batches.retrieve.return_value = job

    mock_file_content = mock.Mock()
    mock_file_content.text = _create_batch_response("idx-0", "only_one")
    mock_client.files.content.return_value = mock_file_content

    cfg = ob.BatchConfig(
        enabled=True,
        threshold=1,
        poll_interval=1,
        timeout=10,
    )
    outs = ob.infer_batch(
        client=mock_client,
        model_id="gpt-4o-mini",
        prompts=["p1", "p2"],
        schema_dict=None,
        gen_config={},
        cfg=cfg,
    )
    self.assertEqual(outs, ["only_one", ""])


class TestBuildRequestHelpers(absltest.TestCase):
  """Test helper functions for building requests."""

  def test_build_request_basic(self):
    """Test _build_request creates basic request structure."""
    request = ob._build_request(
        prompt="Hello world",
        model_id="gpt-4o-mini",
        schema_dict=None,
        gen_config={},
        system_instruction=None,
    )

    self.assertEqual(request["model"], "gpt-4o-mini")
    self.assertEqual(len(request["messages"]), 1)
    self.assertEqual(request["messages"][0]["role"], "user")
    self.assertEqual(request["messages"][0]["content"], "Hello world")

  def test_build_request_with_system_instruction(self):
    """Test _build_request with system instruction."""
    request = ob._build_request(
        prompt="Hello world",
        model_id="gpt-4o-mini",
        schema_dict=None,
        gen_config={},
        system_instruction="You are helpful",
    )

    self.assertEqual(len(request["messages"]), 2)
    self.assertEqual(request["messages"][0]["role"], "system")
    self.assertEqual(request["messages"][0]["content"], "You are helpful")

  def test_build_request_with_json_mode(self):
    """Test _build_request with JSON mode (schema_dict)."""
    request = ob._build_request(
        prompt="Extract data",
        model_id="gpt-4o-mini",
        schema_dict={"type": "object"},
        gen_config={},
        system_instruction=None,
    )

    self.assertIn("response_format", request)
    self.assertEqual(request["response_format"]["type"], "json_object")

  def test_build_request_with_gen_config(self):
    """Test _build_request passes gen_config parameters."""
    request = ob._build_request(
        prompt="Hello",
        model_id="gpt-4o-mini",
        schema_dict=None,
        gen_config={
            "temperature": 0.5,
            "max_output_tokens": 100,
            "top_p": 0.9,
        },
        system_instruction=None,
    )

    self.assertEqual(request["temperature"], 0.5)
    self.assertEqual(request["max_tokens"], 100)
    self.assertEqual(request["top_p"], 0.9)

  def test_extract_text(self):
    """Test _extract_text extracts content from OpenAI response format."""
    resp = {
        "choices": [
            {"message": {"content": "Extracted text here"}}
        ]
    }
    result = ob._extract_text(resp)
    self.assertEqual(result, "Extracted text here")

  def test_extract_text_none(self):
    """Test _extract_text returns None for invalid inputs."""
    self.assertIsNone(ob._extract_text(None))
    self.assertIsNone(ob._extract_text({}))
    self.assertIsNone(ob._extract_text({"choices": []}))

  def test_safe_get_nested(self):
    """Test _safe_get_nested traverses nested dicts/lists correctly."""
    data = {
        "choices": [
            {"message": {"content": "Hello world"}}
        ]
    }
    result = ob._safe_get_nested(data, "choices", 0, "message", "content")
    self.assertEqual(result, "Hello world")

  def test_safe_get_nested_returns_none_on_missing(self):
    """Test _safe_get_nested returns None for missing keys/indices."""
    data = {"a": 1}
    self.assertIsNone(ob._safe_get_nested(data, "b", "c"))
    self.assertIsNone(ob._safe_get_nested({"items": [1]}, "items", 10))


if __name__ == "__main__":
  absltest.main()
