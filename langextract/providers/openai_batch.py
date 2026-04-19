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

"""OpenAI Batch API helper module for LangExtract.

This module provides batch inference support using the OpenAI SDK.
It handles:
- File-based batch submission for all batch sizes
- Job polling and result extraction
- JSON mode for structured output
- Order preservation across batch processing
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import dataclasses
import json
import logging as std_logging
import os
import tempfile
import time
from typing import Any, Callable

from absl import logging

from langextract.core import exceptions

_MIME_TYPE_JSON = "application/json"
_EXT_JSONL = ".jsonl"
_KEY_IDX = "idx-"
_UNSET = object()

_TERMINAL_FAIL = frozenset({
    "failed",
    "expired",
    "cancelled",
})
_TERMINAL_OK = frozenset({
    "completed",
})


@dataclasses.dataclass(slots=True, frozen=True)
class BatchConfig:
  """Define and validate OpenAI Batch API configuration.

  Attributes:
    enabled: Whether batch mode is enabled.
    threshold: Minimum prompts to trigger batch processing.
    poll_interval: Seconds between job status checks.
    timeout: Maximum seconds to wait for job completion.
    max_prompts_per_job: Max prompts allowed in one batch job.
    ignore_item_errors: If True, continue on per-item errors.
    completion_window: Time window for batch completion ("24h" is currently the only option).
    on_job_create: Optional callback when batch job is created.
  """

  enabled: bool = False
  threshold: int = 50
  poll_interval: int = 60
  timeout: int = 86400
  max_prompts_per_job: int = 50000
  ignore_item_errors: bool = False
  completion_window: str = "24h"
  on_job_create: Callable[[Any], None] | None = None

  def __post_init__(self):
    """Validate numeric knobs early."""

    validations = [
        (self.threshold >= 1, "batch.threshold must be >= 1"),
        (self.poll_interval > 0, "batch.poll_interval must be > 0"),
        (self.timeout > 0, "batch.timeout must be > 0"),
        (self.max_prompts_per_job > 0, "batch.max_prompts_per_job must be > 0"),
        (self.completion_window in ("24h",), 'batch.completion_window must be "24h"'),
    ]
    for is_valid, error_msg in validations:
      if not is_valid:
        raise ValueError(error_msg)

  @classmethod
  def from_dict(cls, d: dict | None) -> BatchConfig:
    """Create BatchConfig from dictionary, using defaults for missing keys."""
    if d is None:
      return cls()
    valid_keys = {f.name for f in dataclasses.fields(cls)}
    filtered_dict = {k: v for k, v in d.items() if k in valid_keys}

    unknown = sorted(set(d.keys()) - valid_keys)
    if unknown:
      logging.warning(
          "Ignoring unknown batch config keys: %s", ", ".join(unknown)
      )
    cfg = cls(**filtered_dict)
    if cfg.on_job_create is None:
      object.__setattr__(cfg, "on_job_create", _default_job_create_callback)
    return cfg


def _default_job_create_callback(job: Any) -> None:
  """Default callback to log batch job details."""
  logging.info("OpenAI Batch job created successfully: %s", job.id)
  logging.info("Job Status: %s", job.status)
  logging.info(
      "Batch Console URL: https://platform.openai.com/batches/%s",
      job.id,
  )


def _build_request(
    prompt: str,
    model_id: str,
    schema_dict: dict | None,
    gen_config: dict,
    system_instruction: str | None = None,
) -> dict:
  """Build a single batch request for OpenAI Batch API.

  Constructs a properly formatted request dictionary for batch processing.
  Each request in the JSONL file follows the OpenAI chat completions format.

  Args:
    prompt: The text prompt to send to the model.
    model_id: The OpenAI model ID (e.g., "gpt-4o-mini").
    schema_dict: Optional JSON schema for structured output.
    gen_config: Generation configuration parameters (temperature, etc.).
    system_instruction: Optional system instruction text.

  Returns:
    A dictionary formatted for OpenAI Batch API JSONL input, containing:
      * custom_id: Identifier for tracking the request.
      * method: HTTP method ("POST").
      * url: API endpoint ("/v1/chat/completions").
      * body: The chat completions request body.
  """
  messages = []
  if system_instruction:
    messages.append({"role": "system", "content": system_instruction})
  messages.append({"role": "user", "content": prompt})

  body: dict[str, Any] = {
      "model": model_id,
      "messages": messages,
  }

  if schema_dict:
    body["response_format"] = {
        "type": "json_object",
    }

  for key, value in gen_config.items():
    if value is not None:
      if key == "max_output_tokens":
        body["max_tokens"] = value
      else:
        body[key] = value

  return body


def _write_jsonl(
    requests: Sequence[dict],
    custom_ids: Sequence[str],
) -> str:
  """Write requests to a temporary JSONL file for OpenAI Batch API.

  Args:
    requests: List of request body dictionaries.
    custom_ids: List of custom IDs for tracking (1:1 with requests).

  Returns:
    Path to the created temporary JSONL file.
  """
  with tempfile.NamedTemporaryFile(
      "w", suffix=_EXT_JSONL, delete=False, encoding="utf-8"
  ) as f:
    path = f.name
    for custom_id, req_body in zip(custom_ids, requests):
      line = {
          "custom_id": custom_id,
          "method": "POST",
          "url": "/v1/chat/completions",
          "body": req_body,
      }
      f.write(json.dumps(line, ensure_ascii=False) + "\n")
  return path


def _submit_batch(
    client: Any,
    requests: Sequence[dict],
    custom_ids: Sequence[str],
    completion_window: str,
    cfg: BatchConfig,
) -> Any:
  """Submit a batch job to OpenAI Batch API.

  Args:
    client: OpenAI client instance.
    requests: List of request body dictionaries.
    custom_ids: List of custom IDs for tracking.
    completion_window: Completion window ("24h").
    cfg: Batch configuration.

  Returns:
    OpenAI Batch object from the API.
  """
  path = None
  try:
    path = _write_jsonl(requests, custom_ids)

    with open(path, "rb") as f:
      batch_input_file = client.files.create(
          file=f,
          purpose="batch",
      )

    logging.info("Uploaded batch input file: %s", batch_input_file.id)

    batch = client.batches.create(
        input_file_id=batch_input_file.id,
        endpoint="/v1/chat/completions",
        completion_window=completion_window,
    )

    if cfg.on_job_create:
      try:
        cfg.on_job_create(batch)
      except Exception as e:
        logging.warning("Batch job creation callback failed: %s", e)

    return batch
  finally:
    if path and os.path.exists(path):
      try:
        os.unlink(path)
      except OSError:
        pass


def _poll_completion(
    client: Any,
    batch: Any,
    cfg: BatchConfig,
) -> Any:
  """Poll batch job until completion or timeout.

  Args:
    client: OpenAI client instance for polling job status.
    batch: Batch object returned from client.batches.create().
    cfg: Batch configuration including timeout and poll_interval.

  Returns:
    Completed batch object.

  Raises:
    InferenceRuntimeError: If the job enters a failed terminal state.
    TimeoutError: If the job does not complete within cfg.timeout.
  """
  start = time.time()
  batch_id = batch.id

  while True:
    batch = client.batches.retrieve(batch_id)
    status = batch.status

    if status in _TERMINAL_OK:
      return batch

    if status in _TERMINAL_FAIL:
      error_details = getattr(batch, "errors", None) or "(no error details)"
      raise exceptions.InferenceRuntimeError(
          f"OpenAI Batch job failed: status={status}, id={batch_id}, "
          f"errors={error_details}"
      )

    if time.time() - start > cfg.timeout:
      try:
        client.batches.cancel(batch_id)
      except Exception as e:
        logging.warning("Failed to cancel timed-out batch job %s: %s", batch_id, e)
      raise exceptions.InferenceRuntimeError(
          f"OpenAI Batch job timed out after {cfg.timeout}s: {batch_id}"
      )

    request_counts = getattr(batch, "request_counts", None)
    if request_counts:
      total = request_counts.total
      completed = request_counts.completed
      failed = request_counts.failed
      logging.info(
          "OpenAI Batch job is running... (Status: %s, %d/%d completed, %d failed)",
          status, completed, total, failed
      )
    else:
      logging.info("OpenAI Batch job is running... (Status: %s)", status)

    time.sleep(cfg.poll_interval)


def _safe_get_nested(data: dict, *keys) -> Any:
  """Safely traverse nested dictionaries/lists.

  Args:
    data: The dict to traverse.
    *keys: Keys/indices to access. Use integers for list indices.

  Returns:
    The value at the path, or None if any key doesn't exist.
  """
  current = data
  for key in keys:
    if current is None:
      return None
    if isinstance(key, int):
      if not isinstance(current, list) or len(current) <= key:
        return None
      current = current[key]
    else:
      if not isinstance(current, dict):
        return None
      current = current.get(key)
  return current


def _extract_text(resp: dict[str, Any] | None) -> str | None:
  """Extract text from OpenAI batch API response.

  Args:
    resp: Response dictionary from batch output.

  Returns:
    Extracted text string, or None if not found.
  """
  if resp is None:
    return None

  text = _safe_get_nested(resp, "choices", 0, "message", "content")
  return text if isinstance(text, str) else None


def _parse_batch_line(
    line: str,
    outputs: dict[int, str],
    cfg: BatchConfig,
) -> None:
  """Parse a single line from OpenAI batch output JSONL."""
  try:
    obj = json.loads(line)
  except json.JSONDecodeError:
    return

  error = obj.get("error")
  if error and not cfg.ignore_item_errors:
    raise exceptions.InferenceRuntimeError(f"OpenAI Batch item error: {error}")

  custom_id = obj.get("custom_id", "")

  resp = _safe_get_nested(obj, "response", "body")
  text = _extract_text(resp) or ""

  try:
    idx = int(str(custom_id).rsplit(_KEY_IDX, maxsplit=1)[-1])
  except (ValueError, IndexError):
    idx = max(outputs.keys(), default=-1) + 1
  outputs[idx] = text


def _extract_from_file(
    client: Any,
    batch: Any,
    cfg: BatchConfig,
    expected_count: int,
) -> list[str]:
  """Extract text outputs from OpenAI batch results, preserving order.

  Args:
    client: OpenAI client instance for downloading result file.
    batch: Completed batch object with result location.
    cfg: Batch configuration including error handling settings.
    expected_count: Number of prompts submitted (for order preservation).

  Returns:
    List of text outputs corresponding 1:1 to input prompts. Missing results
    are padded with empty strings.

  Raises:
    InferenceRuntimeError: If batch is missing output file or item has error.
  """
  outputs_by_idx: dict[int, str] = {}

  output_file_id = getattr(batch, "output_file_id", None)
  if not output_file_id:
    raise exceptions.InferenceRuntimeError(
        "OpenAI Batch job missing output_file_id"
    )

  logging.info(
      "OpenAI Batch API: Downloading results from file: %s", output_file_id
  )

  file_content = client.files.content(output_file_id)
  content_text = file_content.text

  for line in content_text.splitlines():
    if not line.strip():
      continue
    _parse_batch_line(line, outputs_by_idx, cfg)

  logging.info("OpenAI Batch API: Parsed %d results", len(outputs_by_idx))
  return [outputs_by_idx.get(i, "") for i in range(expected_count)]


def infer_batch(
    client: Any,
    model_id: str,
    prompts: Sequence[str],
    schema_dict: dict | None,
    gen_config: dict,
    cfg: BatchConfig,
    system_instruction: str | None = None,
) -> list[str]:
  """Execute batch inference on multiple prompts using the OpenAI Batch API.

  This function provides file-based batch processing via OpenAI. It:
  - Creates JSONL file with prompts
  - Uploads file to OpenAI
  - Submits batch job
  - Polls for job completion
  - Extracts and returns results

  Args:
    client: OpenAI client instance.
    model_id: Model identifier (e.g., "gpt-4o-mini", "gpt-4o").
    prompts: Sequence of prompts to process in batch.
    schema_dict: Optional JSON schema for structured output. When provided,
        enables JSON mode.
    gen_config: Generation configuration parameters (temperature, top_p, etc.).
    cfg: Batch configuration including thresholds, timeouts, and error handling.
    system_instruction: Optional system instruction text.

  Returns:
    List of text outputs corresponding 1:1 to input prompts. Missing results
    are padded with empty strings.

  Raises:
    InferenceRuntimeError: If batch job fails or individual items have errors
        (when cfg.ignore_item_errors is False).
    TimeoutError: If batch job doesn't complete within cfg.timeout seconds.
  """
  if not prompts:
    return []

  std_logging.getLogger("httpx").setLevel(std_logging.WARNING)
  std_logging.getLogger("httpcore").setLevel(std_logging.WARNING)

  logging.info("OpenAI Batch API: Processing %d prompts", len(prompts))

  display_base = f"langextract-batch-{int(time.time())}"

  def _process_batch(
      batch_prompts: Sequence[tuple[int, str]],
      display: str,
  ) -> dict[int, str]:
    """Submit batch job, poll completion, and extract results.

    Returns:
      Dict mapping original index to result text.
    """
    indices = [idx for idx, _ in batch_prompts]
    prompts_only = [p for _, p in batch_prompts]

    requests = [
        _build_request(
            p, model_id, schema_dict, gen_config, system_instruction
        )
        for p in prompts_only
    ]
    custom_ids = [f"{_KEY_IDX}{idx}" for idx in indices]

    batch = _submit_batch(
        client=client,
        requests=requests,
        custom_ids=custom_ids,
        completion_window=cfg.completion_window,
        cfg=cfg,
    )
    batch = _poll_completion(client, batch, cfg)
    logging.info("OpenAI Batch job completed successfully.")
    results = _extract_from_file(
        client, batch, cfg, expected_count=len(batch_prompts)
    )

    mapped_results = {}
    for (orig_idx, _), result in zip(batch_prompts, results):
      mapped_results[orig_idx] = result

    return mapped_results

  prompts_to_process = list(enumerate(prompts))
  new_results: dict[int, str] = {}

  if (
      cfg.max_prompts_per_job
      and len(prompts_to_process) > cfg.max_prompts_per_job
  ):
    chunk_size = cfg.max_prompts_per_job
    for chunk_num, i in enumerate(
        range(0, len(prompts_to_process), chunk_size)
    ):
      chunk_items = prompts_to_process[i : i + chunk_size]
      chunk_results = _process_batch(
          chunk_items, f"{display_base}-part-{chunk_num}"
      )
      new_results.update(chunk_results)
  else:
    new_results = _process_batch(prompts_to_process, display_base)

  final_outputs = [new_results.get(i, "") for i in range(len(prompts))]
  return final_outputs
