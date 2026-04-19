# OpenAI Batch API Guide

The OpenAI Batch API offers significant cost savings (~50%) for large, non-time-critical workloads compared to the real-time API. `langextract` seamlessly integrates this with automatic routing and fault tolerance, using a similar interface to the Vertex AI Batch API.

**[OpenAI Batch API Documentation →](https://platform.openai.com/docs/guides/batch)**

## Overview

OpenAI's Batch API works differently from real-time inference:

1. **Prepare**: Create a JSONL file with all your requests
2. **Upload**: Upload the file to OpenAI's servers
3. **Submit**: Create a batch job referencing the uploaded file
4. **Wait**: Poll for completion (typically within 24 hours, often faster)
5. **Retrieve**: Download results from the output file

**Cost Benefit**: Batch API costs are 50% lower than the standard API. For example:
- Real-time `gpt-4o-mini`: $0.150 / 1M input tokens, $0.600 / 1M output tokens
- Batch `gpt-4o-mini`: $0.075 / 1M input tokens, $0.300 / 1M output tokens

## Real-World Example: Processing Shakespeare

This example demonstrates how to process a large text using the OpenAI Batch API.

```python
import requests
import textwrap
import langextract as lx
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("openai_batch_process.log"),
        logging.StreamHandler()
    ]
)

url = "https://www.gutenberg.org/files/1513/1513-0.txt"
print(f"Downloading {url}...")
text = requests.get(url).text

text_subset = text[:60000]
print(f"Processing first {len(text_subset)} characters...")

prompt = textwrap.dedent("""\
    Extract characters and emotions from the text.
    Use exact text from the input for extraction_text.""")

examples = [
    lx.data.ExampleData(
        text="ROMEO. But soft! What light through yonder window breaks?",
        extractions=[
            lx.data.Extraction(extraction_class="character", extraction_text="ROMEO"),
            lx.data.Extraction(extraction_class="emotion", extraction_text="But soft!"),
        ]
    )
]

batch_config = {
    "enabled": True,
    "threshold": 10,
    "poll_interval": 60,
    "timeout": 86400,
    "ignore_item_errors": False,
}

results = lx.extract(
    text_or_documents=text_subset,
    prompt_description=prompt,
    examples=examples,
    model_id="gpt-4o-mini",
    max_char_buffer=500,
    batch_length=1000,
    language_model_params={
        "batch": batch_config
    }
)

print(f"Extracted {len(results.extractions)} entities.")
print("First 5 extractions:")
for extraction in results.extractions[:5]:
    print(f"- {extraction.extraction_class}: {extraction.extraction_text}")
```

## Batch Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enabled` | `False` | Set to `True` to enable batch mode |
| `threshold` | `50` | Minimum number of prompts to trigger batch processing |
| `poll_interval` | `60` | Seconds between job status checks |
| `timeout` | `86400` | Maximum seconds to wait for job completion (default: 24 hours) |
| `max_prompts_per_job` | `50000` | Maximum prompts per batch job (OpenAI allows up to 50,000) |
| `ignore_item_errors` | `False` | If `True`, continue processing even if some items fail |
| `completion_window` | `"24h"` | Currently only `"24h"` is supported by OpenAI |

## Key Features

### 1. Automatic Routing
`langextract` automatically switches between real-time and batch APIs based on your `threshold`:
- **< Threshold**: Uses real-time API for immediate results
- **>= Threshold**: Uses Batch API for cost savings

### 2. Order Preservation
Results are automatically aligned to preserve the original order of your prompts, even though OpenAI may process them out of order.

### 3. API Alignment with Vertex AI Batch
The OpenAI Batch API interface in `langextract` uses the same pattern as the Vertex AI Batch API, making it easy to switch between providers:

```python
# Vertex AI Batch
language_model_params={
    "vertexai": True,
    "project": "your-gcp-project",
    "location": "us-central1",
    "batch": {
        "enabled": True,
        "threshold": 10,
        "enable_caching": True,
        "retention_days": 30,
    }
}

# OpenAI Batch (similar interface!)
language_model_params={
    "batch": {
        "enabled": True,
        "threshold": 10,
    }
}
```

## Tracking Job Status

When running a batch job, `langextract` provides clear log feedback with a direct link to the OpenAI Platform:

```text
INFO - OpenAI Batch job created successfully: batch_abc123
INFO - Job Status: validating
INFO - Batch Console URL: https://platform.openai.com/batches/batch_abc123
INFO - OpenAI Batch job is running... (Status: in_progress, 50/100 completed, 0 failed)
INFO - OpenAI Batch job is running... (Status: finalizing)
INFO - OpenAI Batch job completed successfully.
```

You can also monitor your batch jobs in the [OpenAI Platform Console](https://platform.openai.com/batches).

## Error Handling

### Job-Level Errors
If the entire batch job fails (e.g., invalid input file, API errors), an `InferenceRuntimeError` is raised with details.

### Item-Level Errors
By default, if any individual request in the batch fails, the entire extraction will raise an error. You can change this behavior with `ignore_item_errors=True`:

```python
batch_config = {
    "enabled": True,
    "threshold": 10,
    "ignore_item_errors": True,  # Continue even if some items fail
}
```

With `ignore_item_errors=True`, failed items will return empty strings instead of halting the entire process.

## Supported Models

OpenAI Batch API supports these chat completion models (as of 2025):
- `gpt-4o` and `gpt-4o-mini`
- `gpt-4-turbo` and `gpt-4-turbo-preview`
- `gpt-3.5-turbo-0125` and newer

Check the [OpenAI Batch API documentation](https://platform.openai.com/docs/guides/batch) for the latest supported models.

## Tips for Cost Optimization

1. **Use Appropriate `threshold`**: Set a threshold that balances cost savings and turnaround time. For development, you might use a lower threshold (e.g., 10); for production, consider 50+.

2. **Larger Batches are More Efficient**: The Batch API has fixed overhead per job. Grouping more prompts into fewer jobs is more efficient.

3. **Batch Jobs Take Time**: Plan for up to 24 hours for completion. For time-sensitive tasks, use the real-time API instead.

4. **Consider `gpt-4o-mini` for Batch**: For most extraction tasks, `gpt-4o-mini` provides excellent quality at a fraction of the cost of larger models, especially when using batch mode.

## Comparison: Real-time vs Batch

| Aspect | Real-time API | Batch API |
|--------|---------------|-----------|
| **Latency** | Immediate (seconds) | Delayed (minutes to 24 hours) |
| **Cost** | Standard | 50% discount |
| **Best For** | Interactive apps, small batches | Large-scale processing, non-time-critical tasks |
| **LangExtract Config** | Default behavior | `batch={"enabled": True, ...}` |

## Switching Between Providers

Because `langextract` uses a consistent batch interface across providers, you can easily switch:

```python
# Using Gemini with Vertex AI Batch
result = lx.extract(
    ...,
    model_id="gemini-2.5-flash",
    language_model_params={
        "vertexai": True,
        "project": "your-gcp-project",
        "location": "us-central1",
        "batch": {"enabled": True, "threshold": 10, "enable_caching": True, "retention_days": 30}
    }
)

# Using OpenAI with Batch API
result = lx.extract(
    ...,
    model_id="gpt-4o-mini",
    language_model_params={
        "batch": {"enabled": True, "threshold": 10}
    }
)
```
