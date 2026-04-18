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

"""Tests for DeepSeek provider.

DeepSeek API is fully compatible with OpenAI's API protocol.
All tests mock the openai SDK to avoid real API calls.
"""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from langextract import exceptions
from langextract.core import data
from langextract.core import types
from langextract.providers import deepseek
from langextract.providers import patterns
from langextract.providers import router


class TestDeepSeekPatterns(absltest.TestCase):
  """Test DeepSeek pattern matching."""

  def test_deepseek_patterns_match_correct_models(self):
    """Verify DeepSeek patterns match the right model IDs."""
    test_cases = [
        ("deepseek-chat", True),
        ("deepseek-reasoner", True),
        ("deepseek-coder", True),
        ("deepseek-chat-123", True),
        ("DeepSeek-Chat", False),
        ("gpt-4o", False),
        ("gemini-2.5-flash", False),
        ("llama3.2:1b", False),
    ]

    for model_id, should_match in test_cases:
      with self.subTest(model_id=model_id):
        matches = any(
            p.search(model_id) for p in [
                __import__('re').compile(pat) for pat in patterns.DEEPSEEK_PATTERNS
            ]
        )
        self.assertEqual(
            matches, should_match,
            f"Model {model_id} expected match={should_match} but got {matches}"
        )

  def test_deepseek_priority_higher_than_ollama(self):
    """Verify DeepSeek has higher priority than Ollama.

    Ollama also has deepseek-* patterns for local models, but official
    DeepSeek API models should take precedence when using model IDs like
    'deepseek-chat' which are official DeepSeek API models.
    """
    self.assertGreater(patterns.DEEPSEEK_PRIORITY, patterns.OLLAMA_PRIORITY)


class TestDeepSeekLanguageModelInitialization(absltest.TestCase):
  """Test DeepSeek provider initialization."""

  def test_default_model_id(self):
    """Test default model ID is deepseek-chat."""
    with mock.patch("openai.OpenAI") as mock_client_class:
      mock_client = mock.Mock()
      mock_client_class.return_value = mock_client

      model = deepseek.DeepSeekLanguageModel(api_key="test-key")

      self.assertEqual(model.model_id, "deepseek-chat")

  def test_default_base_url(self):
    """Test default base URL is DeepSeek's official API endpoint."""
    with mock.patch("openai.OpenAI") as mock_client_class:
      mock_client = mock.Mock()
      mock_client_class.return_value = mock_client

      model = deepseek.DeepSeekLanguageModel(api_key="test-key")

      self.assertEqual(model.base_url, "https://api.deepseek.com")

  def test_custom_base_url(self):
    """Test custom base URL can be provided."""
    with mock.patch("openai.OpenAI") as mock_client_class:
      mock_client = mock.Mock()
      mock_client_class.return_value = mock_client

      custom_url = "http://localhost:8000/v1"
      model = deepseek.DeepSeekLanguageModel(
          api_key="test-key",
          base_url=custom_url
      )

      self.assertEqual(model.base_url, custom_url)

  def test_no_api_key_raises_error(self):
    """Test that missing API key raises error."""
    with self.assertRaises(exceptions.InferenceConfigError) as context:
      deepseek.DeepSeekLanguageModel(api_key=None)

    self.assertIn("API key not provided", str(context.exception))

  def test_openai_package_not_installed_raises_error(self):
    """Test that missing openai package raises helpful error."""
    with mock.patch.dict("sys.modules", {"openai": None}):
      with self.assertRaises(exceptions.InferenceConfigError) as context:
        deepseek.DeepSeekLanguageModel(api_key="test-key")

      self.assertIn("openai package", str(context.exception))
      self.assertIn("langextract[openai]", str(context.exception))

  def test_default_format_type_json(self):
    """Test default format type is JSON."""
    with mock.patch("openai.OpenAI") as mock_client_class:
      mock_client = mock.Mock()
      mock_client_class.return_value = mock_client

      model = deepseek.DeepSeekLanguageModel(api_key="test-key")

      self.assertEqual(model.format_type, data.FormatType.JSON)

  def test_custom_format_type(self):
    """Test custom format type can be set."""
    with mock.patch("openai.OpenAI") as mock_client_class:
      mock_client = mock.Mock()
      mock_client_class.return_value = mock_client

      model = deepseek.DeepSeekLanguageModel(
          api_key="test-key",
          format_type=data.FormatType.YAML
      )

      self.assertEqual(model.format_type, data.FormatType.YAML)


class TestDeepSeekLanguageModelFenceOutput(absltest.TestCase):
  """Test fence_output behavior for DeepSeek."""

  def test_json_format_requires_no_fences(self):
    """Test JSON format returns False for requires_fence_output."""
    with mock.patch("openai.OpenAI") as mock_client_class:
      mock_client = mock.Mock()
      mock_client_class.return_value = mock_client

      model = deepseek.DeepSeekLanguageModel(
          api_key="test-key",
          format_type=data.FormatType.JSON
      )

      self.assertFalse(model.requires_fence_output)

  def test_yaml_format_requires_fences(self):
    """Test YAML format uses default fence behavior."""
    with mock.patch("openai.OpenAI") as mock_client_class:
      mock_client = mock.Mock()
      mock_client_class.return_value = mock_client

      model = deepseek.DeepSeekLanguageModel(
          api_key="test-key",
          format_type=data.FormatType.YAML
      )

      self.assertTrue(model.requires_fence_output)


class TestDeepSeekLanguageModelInference(parameterized.TestCase):
  """Test DeepSeek inference with mocked API calls."""

  @parameterized.named_parameters(
      ("chat", "deepseek-chat", 0.5),
      ("reasoner", "deepseek-reasoner", 0.0),
      ("coder", "deepseek-coder", 0.7),
  )
  @mock.patch("openai.OpenAI")
  def test_infer_basic(self, model_id, temperature, mock_openai_class):
    """Test basic inference with different model IDs."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_response = mock.Mock()
    mock_response.choices = [
        mock.Mock(message=mock.Mock(content='{"name": "Test", "value": 42}'))
    ]
    mock_client.chat.completions.create.return_value = mock_response

    model = deepseek.DeepSeekLanguageModel(
        model_id=model_id,
        api_key="test-key",
        temperature=temperature,
    )

    batch_prompts = ["Test prompt"]
    results = list(model.infer(batch_prompts))

    mock_client.chat.completions.create.assert_called_once()
    call_args = mock_client.chat.completions.create.call_args

    self.assertEqual(call_args.kwargs["model"], model_id)
    self.assertEqual(call_args.kwargs["temperature"], temperature)
    self.assertEqual(call_args.kwargs["n"], 1)

    expected_results = [
        [types.ScoredOutput(score=1.0, output='{"name": "Test", "value": 42}')]
    ]
    self.assertEqual(results, expected_results)

  @mock.patch("openai.OpenAI")
  def test_json_format_adds_response_format(self, mock_openai_class):
    """Test that JSON format adds response_format=json_object."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_response = mock.Mock()
    mock_response.choices = [
        mock.Mock(message=mock.Mock(content='{"result": "test"}'))
    ]
    mock_client.chat.completions.create.return_value = mock_response

    model = deepseek.DeepSeekLanguageModel(
        api_key="test-key",
        format_type=data.FormatType.JSON
    )

    list(model.infer(["test prompt"]))

    call_args = mock_client.chat.completions.create.call_args
    self.assertEqual(
        call_args.kwargs["response_format"], {"type": "json_object"}
    )

  @mock.patch("openai.OpenAI")
  def test_system_message_for_json(self, mock_openai_class):
    """Test that JSON format adds JSON system message."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_response = mock.Mock()
    mock_response.choices = [
        mock.Mock(message=mock.Mock(content='{"result": "test"}'))
    ]
    mock_client.chat.completions.create.return_value = mock_response

    model = deepseek.DeepSeekLanguageModel(
        api_key="test-key",
        format_type=data.FormatType.JSON
    )

    list(model.infer(["test prompt"]))

    call_args = mock_client.chat.completions.create.call_args
    messages = call_args.kwargs["messages"]

    self.assertEqual(len(messages), 2)
    self.assertEqual(messages[0]["role"], "system")
    self.assertIn("JSON format", messages[0]["content"])
    self.assertEqual(messages[1]["role"], "user")
    self.assertEqual(messages[1]["content"], "test prompt")

  @mock.patch("openai.OpenAI")
  def test_system_message_for_yaml(self, mock_openai_class):
    """Test that YAML format adds YAML system message."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_response = mock.Mock()
    mock_response.choices = [
        mock.Mock(message=mock.Mock(content="key: value"))
    ]
    mock_client.chat.completions.create.return_value = mock_response

    model = deepseek.DeepSeekLanguageModel(
        api_key="test-key",
        format_type=data.FormatType.YAML
    )

    list(model.infer(["test prompt"]))

    call_args = mock_client.chat.completions.create.call_args
    messages = call_args.kwargs["messages"]

    self.assertEqual(len(messages), 2)
    self.assertEqual(messages[0]["role"], "system")
    self.assertIn("YAML format", messages[0]["content"])

  @mock.patch("openai.OpenAI")
  def test_extra_kwargs_passed_to_api(self, mock_openai_class):
    """Test that extra kwargs are passed to DeepSeek API."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_response = mock.Mock()
    mock_response.choices = [
        mock.Mock(message=mock.Mock(content='{"result": "test"}'))
    ]
    mock_client.chat.completions.create.return_value = mock_response

    model = deepseek.DeepSeekLanguageModel(
        api_key="test-key",
        frequency_penalty=0.5,
        presence_penalty=0.7,
        seed=42,
        top_p=0.9,
    )

    list(model.infer(["test prompt"]))

    call_args = mock_client.chat.completions.create.call_args
    self.assertEqual(call_args.kwargs["frequency_penalty"], 0.5)
    self.assertEqual(call_args.kwargs["presence_penalty"], 0.7)
    self.assertEqual(call_args.kwargs["seed"], 42)
    self.assertEqual(call_args.kwargs["top_p"], 0.9)

  @mock.patch("openai.OpenAI")
  def test_runtime_kwargs_override_stored(self, mock_openai_class):
    """Test that runtime kwargs override stored kwargs."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_response = mock.Mock()
    mock_response.choices = [
        mock.Mock(message=mock.Mock(content='{"result": "test"}'))
    ]
    mock_client.chat.completions.create.return_value = mock_response

    model = deepseek.DeepSeekLanguageModel(
        api_key="test-key",
        temperature=0.5,
        seed=123,
    )

    list(model.infer(["test prompt"], temperature=0.8, seed=456))

    call_args = mock_client.chat.completions.create.call_args
    self.assertEqual(call_args.kwargs["temperature"], 0.8)
    self.assertEqual(call_args.kwargs["seed"], 456)

  @mock.patch("openai.OpenAI")
  def test_temperature_zero(self, mock_openai_class):
    """Verify temperature=0.0 is properly passed to the API."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_response = mock.Mock()
    mock_response.choices = [
        mock.Mock(message=mock.Mock(content='{"result": "test"}'))
    ]
    mock_client.chat.completions.create.return_value = mock_response

    model = deepseek.DeepSeekLanguageModel(
        api_key="test-key",
        temperature=0.0
    )

    list(model.infer(["test prompt"]))

    call_args = mock_client.chat.completions.create.call_args
    self.assertEqual(call_args.kwargs["temperature"], 0.0)
    self.assertEqual(call_args.kwargs["model"], "deepseek-chat")
    self.assertEqual(call_args.kwargs["n"], 1)

  @mock.patch("openai.OpenAI")
  def test_temperature_none_not_sent(self, mock_openai_class):
    """Test that temperature=None is not sent to the API."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_response = mock.Mock()
    mock_response.choices = [
        mock.Mock(message=mock.Mock(content='{"result": "test"}'))
    ]
    mock_client.chat.completions.create.return_value = mock_response

    model = deepseek.DeepSeekLanguageModel(
        api_key="test-key",
        temperature=None,
    )

    list(model.infer(["test prompt"]))

    call_args = mock_client.chat.completions.create.call_args
    self.assertNotIn("temperature", call_args.kwargs)

  @mock.patch("openai.OpenAI")
  def test_none_values_filtered(self, mock_openai_class):
    """Test that None values are not passed to the API."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_response = mock.Mock()
    mock_response.choices = [
        mock.Mock(message=mock.Mock(content='{"result": "test"}'))
    ]
    mock_client.chat.completions.create.return_value = mock_response

    model = deepseek.DeepSeekLanguageModel(
        api_key="test-key",
        top_p=0.9,
    )

    list(model.infer(["test prompt"], top_p=None, seed=None))

    call_args = mock_client.chat.completions.create.call_args
    self.assertNotIn("top_p", call_args.kwargs)
    self.assertNotIn("seed", call_args.kwargs)

  @mock.patch("openai.OpenAI")
  def test_max_output_tokens_mapped(self, mock_openai_class):
    """Test that max_output_tokens is mapped to max_tokens."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_response = mock.Mock()
    mock_response.choices = [
        mock.Mock(message=mock.Mock(content='{"result": "test"}'))
    ]
    mock_client.chat.completions.create.return_value = mock_response

    model = deepseek.DeepSeekLanguageModel(api_key="test-key")

    list(model.infer(["test prompt"], max_output_tokens=100))

    call_args = mock_client.chat.completions.create.call_args
    self.assertEqual(call_args.kwargs["max_tokens"], 100)

  @mock.patch("openai.OpenAI")
  def test_batch_inference_parallel(self, mock_openai_class):
    """Test batch inference with parallel execution."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    def mock_create(**kwargs):
      prompt_text = kwargs["messages"][-1]["content"]
      mock_response = mock.Mock()
      mock_response.choices = [
          mock.Mock(message=mock.Mock(content=f'{{"prompt": "{prompt_text}"}}'))
      ]
      return mock_response

    mock_client.chat.completions.create.side_effect = mock_create

    model = deepseek.DeepSeekLanguageModel(
        api_key="test-key",
        max_workers=2,
    )

    prompts = ["prompt 1", "prompt 2"]
    results = list(model.infer(prompts))

    self.assertEqual(len(results), 2)
    self.assertEqual(mock_client.chat.completions.create.call_count, 2)

  @mock.patch("openai.OpenAI")
  def test_api_error_wrapped(self, mock_openai_class):
    """Test that API errors are wrapped in InferenceRuntimeError."""
    mock_client = mock.Mock()
    mock_openai_class.return_value = mock_client

    mock_client.chat.completions.create.side_effect = Exception(
        "API rate limit exceeded"
    )

    model = deepseek.DeepSeekLanguageModel(api_key="test-key")

    with self.assertRaises(exceptions.InferenceRuntimeError) as context:
      list(model.infer(["test prompt"]))

    self.assertIn("DeepSeek API error", str(context.exception))
    self.assertIn("API rate limit exceeded", str(context.exception))


class TestDeepSeekLanguageModelParseOutput(absltest.TestCase):
  """Test parse_output method."""

  def test_parse_output_json(self):
    """Test JSON parsing."""
    with mock.patch("openai.OpenAI") as mock_client_class:
      mock_client = mock.Mock()
      mock_client_class.return_value = mock_client

      model = deepseek.DeepSeekLanguageModel(
          api_key="test-key", format_type=data.FormatType.JSON
      )

      output = '{"key": "value", "number": 42}'
      parsed = model.parse_output(output)
      self.assertEqual(parsed, {"key": "value", "number": 42})

      with self.assertRaises(ValueError) as context:
        model.parse_output("invalid json")
      self.assertIn("Failed to parse output as JSON", str(context.exception))

  def test_parse_output_yaml(self):
    """Test YAML parsing."""
    with mock.patch("openai.OpenAI") as mock_client_class:
      mock_client = mock.Mock()
      mock_client_class.return_value = mock_client

      model = deepseek.DeepSeekLanguageModel(
          api_key="test-key", format_type=data.FormatType.YAML
      )

      output = "key: value\nnumber: 42"
      parsed = model.parse_output(output)
      self.assertEqual(parsed, {"key": "value", "number": 42})

      with self.assertRaises(ValueError) as context:
        model.parse_output("invalid: yaml: bad")
      self.assertIn("Failed to parse output as YAML", str(context.exception))


class TestDeepSeekRouterIntegration(absltest.TestCase):
  """Test DeepSeek integration with router."""

  def setUp(self):
    super().setUp()
    router.clear()

  def tearDown(self):
    super().tearDown()
    router.clear()

  @mock.patch("openai.OpenAI")
  def test_deepseek_model_resolves_to_deepseek_provider(self, _):
    """Test that deepseek-chat model resolves to DeepSeekLanguageModel."""
    from langextract.providers import builtin_registry
    from langextract.providers import patterns as p

    router.register_lazy(
        *p.DEEPSEEK_PATTERNS,
        target="langextract.providers.deepseek:DeepSeekLanguageModel",
        priority=p.DEEPSEEK_PRIORITY,
    )

    provider_class = router.resolve("deepseek-chat")
    self.assertEqual(provider_class.__name__, "DeepSeekLanguageModel")

  @mock.patch("openai.OpenAI")
  def test_deepseek_reasoner_resolves_to_deepseek_provider(self, _):
    """Test that deepseek-reasoner model resolves to DeepSeekLanguageModel."""
    from langextract.providers import patterns as p

    router.register_lazy(
        *p.DEEPSEEK_PATTERNS,
        target="langextract.providers.deepseek:DeepSeekLanguageModel",
        priority=p.DEEPSEEK_PRIORITY,
    )

    provider_class = router.resolve("deepseek-reasoner")
    self.assertEqual(provider_class.__name__, "DeepSeekLanguageModel")


if __name__ == "__main__":
  absltest.main()
