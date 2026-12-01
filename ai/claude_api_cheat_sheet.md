# Claude API Cheat Sheet

> Practical reference extracted from **Building with the Claude API**. Verify model names, tool-version strings, and API behavior against current Anthropic documentation before production use.

## 1. Setup and first request

### Install and configure

```bash
pip install anthropic python-dotenv
```

`.env`:

```dotenv
ANTHROPIC_API_KEY="your-api-key-here"
```

- Add `.env` to `.gitignore`; never hard-code or commit API keys.
- Initialize the client:

```python
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()
client = Anthropic()
model = "claude-sonnet-4-0"
```

### Minimal request

```python
message = client.messages.create(
    model=model,
    max_tokens=1000,
    messages=[
        {"role": "user", "content": "Explain quantum computing in one sentence."}
    ],
)

text = message.content[0].text
```

### Core parameters

| Parameter | Purpose |
|---|---|
| `model` | Model identifier to use. |
| `max_tokens` | Upper safety limit for generated tokens; not a target length. |
| `messages` | Conversation history, using `user` and `assistant` roles. |
| `system` | Optional behavior, role, and policy instructions. |
| `temperature` | Controls variability; use deliberately for the task. |
| `stop_sequences` | Stops generation when a specified sequence appears. |
| `tools` | Tool schemas Claude may invoke. |

## 2. Conversations and system prompts

### Stateless API: manage history yourself

Claude does not retain conversation history between requests. For a multi-turn interaction:

1. Append the user message.
2. Send the complete history.
3. Append Claude’s full response as an `assistant` message.
4. Append the next user message.
5. Send the full history again.

```python
def add_user_message(messages, text):
    messages.append({"role": "user", "content": text})

def add_assistant_message(messages, text):
    messages.append({"role": "assistant", "content": text})

def chat(messages, system=None, temperature=1.0, stop_sequences=None):
    params = {
        "model": model,
        "max_tokens": 1000,
        "messages": messages,
        "temperature": temperature,
    }
    if system:
        params["system"] = system
    if stop_sequences:
        params["stop_sequences"] = stop_sequences
    return client.messages.create(**params)
```

When a response contains tools or multiple content blocks, append the **entire** `response.content`, not only extracted text.

### System prompts

Use system prompts to establish a stable role, tone, constraints, and workflow:

```python
system = """
You are a patient math tutor. Do not immediately provide the final answer.
Guide the student step by step with hints and questions.
"""
response = chat(messages, system=system)
```

Only include `system` when it has a value; avoid sending `system=None` if unsupported by the API call.

### Temperature guidance

| Range | Typical use |
|---|---|
| `0.0–0.3` | Factual answers, coding, extraction, moderation. |
| `0.4–0.7` | Summaries, education, constrained problem solving. |
| `0.8–1.0` | Brainstorming, creative writing, marketing, jokes. |

Temperature changes probabilities; it does not guarantee a different output.

## 3. Streaming

Streaming improves perceived latency by delivering generated content incrementally.

### Simplified text streaming

```python
with client.messages.stream(
    model=model,
    max_tokens=1000,
    messages=messages,
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
    final_message = stream.get_final_message()
```

Use `stream.get_final_message()` when you need the complete response for storage or downstream processing.

### Important events

- `message_start`: message begins.
- `content_block_start`: content block begins.
- `content_block_delta`: generated content chunks; text is usually here.
- `content_block_stop`: block ends.
- `message_delta`: message metadata/final state.
- `message_stop`: message ends.

## 4. Clean structured output

Claude may wrap JSON or code in Markdown and add commentary. For raw structured output, combine:

1. A clear output-only instruction.
2. Assistant-message prefilling.
3. A stop sequence.
4. Parsing and validation in application code.

```python
import json

messages = [
    {"role": "user", "content": "Generate a short EventBridge rule as JSON."},
    {"role": "assistant", "content": "```json"},
]
response = chat(messages, stop_sequences=["```"])
obj = json.loads(response.content[0].text.strip())
```

This pattern also applies to Python, regex, CSV, lists, and other formats. Do not trust model output merely because it looks structured—parse and validate it.

## 5. Prompt engineering

### High-value prompt structure

A robust prompt commonly contains:

1. **Direct action:** start with `Write`, `Create`, `Generate`, `Analyze`, or `Identify`.
2. **Task and context:** state what the model must accomplish and what information it should use.
3. **Output requirements:** specify format, length, fields, tone, and exclusions.
4. **Process steps:** for complex tasks, require a systematic workflow or checklist.
5. **Examples:** show representative input/output pairs, especially failure cases.
6. **Delimiters:** use XML-like tags around variable data and examples.

Weak: `What should this person eat?`

Better: `Generate a one-day meal plan for an athlete that meets the athlete’s dietary restrictions.`

### Be specific

Output guidelines should define:

- Required sections or fields.
- Exact format and length.
- Required facts, calculations, or constraints.
- Tone and audience.
- Prohibited commentary or formatting.

For difficult problems, add process steps such as identifying assumptions, considering alternatives, checking constraints, and validating the final result.

### XML-style delimiters

Use descriptive tags to separate instructions, data, code, and documentation:

```text
<athlete_information>
Height: 188 cm
Weight: 82 kg
Goal: Build muscle
Restrictions: Vegetarian
</athlete_information>

Generate a meal plan using the athlete information above.
```

Useful tags include `<user_data>`, `<sales_records>`, `<my_code>`, `<docs>`, `<sample_input>`, and `<ideal_output>`.

### One-shot and multi-shot examples

Examples are particularly valuable for:

- Edge cases and sarcasm.
- Exact JSON or code formats.
- Desired tone and style.
- Ambiguous inputs.

Use one example to establish a pattern; use multiple examples to cover distinct cases. Prefer high-scoring examples from evaluation runs, and explain why an ideal output is good.

## 6. Prompt evaluation

### Evaluation loop

1. Define the goal and success criteria.
2. Write a baseline prompt.
3. Build a representative dataset.
4. Run every case through the prompt.
5. Grade outputs with code, model, or human graders.
6. Compute metrics and inspect failures.
7. Change one prompt element at a time.
8. Re-run and keep measurable improvements.

Do not rely on one or two manual tests; production users generate unexpected inputs.

### Minimal evaluation architecture

```python
def run_prompt(test_case):
    prompt = f"""
    Solve the following task:
    {test_case['task']}
    """
    response = chat([{"role": "user", "content": prompt}])
    return response.content[0].text

def run_eval(dataset):
    results = []
    for test_case in dataset:
        output = run_prompt(test_case)
        results.append({"test_case": test_case, "output": output})
    return results
```

Use small datasets, such as 2–3 cases, during development; expand for final validation. Limit concurrency initially to avoid rate limits.

### Grader types

| Grader | Best for | Caveat |
|---|---|---|
| Code grader | Parsing, syntax, length, required/forbidden strings, format. | Limited semantic judgment. |
| Model grader | Helpfulness, completeness, instruction following, safety, task fit. | Can be variable or biased. |
| Human grader | Nuanced quality, relevance, depth, and overall judgment. | Slow and expensive. |

Define criteria before grading. For generated code, separate **format**, **syntax**, and **task correctness**.

### Syntax validators

```python
import ast, json, re

def validate_json(text):
    try:
        json.loads(text.strip())
        return 10
    except json.JSONDecodeError:
        return 0

def validate_python(text):
    try:
        ast.parse(text.strip())
        return 10
    except SyntaxError:
        return 0

def validate_regex(text):
    try:
        re.compile(text.strip())
        return 10
    except re.error:
        return 0
```

A simple combined score is:

```python
score = (model_score + syntax_score) / 2
```

Adjust weights to match product priorities. Track averages, per-case scores, failure categories, and regressions—not just one headline score.

## 7. Tool use

### What tools solve

Tools let Claude access current data or perform actions through your application. The standard loop is:

1. Send the user request plus tool schemas.
2. Claude returns a `tool_use` request.
3. Your server validates arguments and executes the function.
4. Your server sends a matching `tool_result`.
5. Claude produces a final response or requests another tool.

Claude does not execute your Python functions automatically; your application owns execution, permissions, validation, and side effects.

### Tool function best practices

- Use descriptive function and parameter names.
- Validate required and allowed inputs.
- Return structured, serializable results.
- Provide actionable error messages; Claude may correct and retry.
- Enforce authorization, timeouts, rate limits, and idempotency for side effects.
- Treat tool arguments as untrusted input.

```python
from datetime import datetime

def get_current_datetime(date_format="%Y-%m-%d %H:%M:%S"):
    if not date_format:
        raise ValueError("date_format cannot be empty")
    return datetime.now().strftime(date_format)
```

### Tool schema anatomy

```python
get_current_datetime_schema = {
    "name": "get_current_datetime",
    "description": (
        "Return the current date and time in the requested format. "
        "Use this when an exact current timestamp is needed."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "date_format": {
                "type": "string",
                "description": "Python strftime format string.",
                "default": "%Y-%m-%d %H:%M:%S",
            }
        },
        "required": [],
    },
}
```

A schema has `name`, a detailed `description`, and `input_schema` containing types, properties, descriptions, defaults, and required fields.

### Handling tool messages

A tool-enabled response can contain text and one or more `tool_use` blocks. Preserve the entire assistant content:

```python
messages.append({"role": "assistant", "content": response.content})
```

For every tool request, return a matching result:

```python
tool_result = {
    "type": "tool_result",
    "tool_use_id": tool_request.id,
    "content": json.dumps(tool_output),
    "is_error": False,
}
messages.append({"role": "user", "content": [tool_result]})
```

The `tool_use_id` must exactly match the originating request. If execution fails, send `is_error: True` with a useful error message.

### Tool loop and routing

Continue until `response.stop_reason != "tool_use"`:

```python
def text_from_message(message):
    return "\n".join(
        block.text for block in message.content if block.type == "text"
    )

def run_tool(name, tool_input):
    if name == "get_current_datetime":
        return get_current_datetime(**tool_input)
    raise ValueError(f"Unknown tool: {name}")

def run_conversation(messages, tools):
    while True:
        response = chat(messages, tools=tools)
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            return response

        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            try:
                output = run_tool(block.name, block.input)
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(output),
                    "is_error": False,
                })
            except Exception as exc:
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": f"Error: {exc}",
                    "is_error": True,
                })
        messages.append({"role": "user", "content": results})
```

Claude may issue multiple tool calls in one response; process every `tool_use` block and return one corresponding result per ID.

## 8. Built-in tools and fine-grained calling

### Web search

The built-in web search tool can retrieve current or specialized information. Enable it in the organization settings first, then provide the appropriate schema, for example:

```python
web_search_schema = {
    "type": "web_search_20250305",
    "name": "web_search",
    "max_uses": 5,
    "allowed_domains": ["nih.gov"],  # optional restriction
}
```

Use `max_uses` to cap searches. Domain restrictions are useful for authoritative-source workflows. The response may contain search queries, result blocks, and citation blocks; render citations and sources in the UI.

### Text editor tool

The text editor tool can view files/directories, inspect line ranges, replace text, create files, insert text, and undo edits. Claude supplies the tool knowledge, but your application must implement file operations and enforce sandboxing and permissions. The schema stub depends on the model/tool version, so consult current Anthropic documentation before deployment.

### Fine-grained tool calling

Normal tool streaming may buffer until complete top-level JSON key/value pairs are validated. Fine-grained calling reduces buffering by disabling API-side JSON validation:

- Enables more immediate argument chunks.
- Requires robust handling of incomplete or invalid JSON.
- Use only when responsiveness matters and your parser can recover safely.

```python
try:
    parsed_args = json.loads(snapshot)
except json.JSONDecodeError:
    # Wait for more chunks or handle malformed input safely.
    pass
```

## 9. Production checklist

- [ ] Store the API key in a secret manager or environment variable.
- [ ] Pin and regularly review SDK/model versions.
- [ ] Set an appropriate `max_tokens` limit.
- [ ] Keep conversation history bounded or summarize old turns.
- [ ] Validate and parse all structured model output.
- [ ] Define prompt evaluation datasets and regression tests.
- [ ] Use code graders for syntax/format and model graders for semantics.
- [ ] Preserve complete multi-block messages when using tools.
- [ ] Match every `tool_result` to its exact `tool_use_id`.
- [ ] Validate tool arguments and authorize side effects server-side.
- [ ] Handle tool failures, retries, timeouts, rate limits, and unknown tools.
- [ ] Add logging, tracing, cost tracking, and redaction of sensitive data.
- [ ] Use streaming when latency affects UX; store the final assembled message.
- [ ] Confirm current Anthropic documentation for model names, tool versions, and organization-level features.

## Quick mental model

**Prompt → response blocks → optional tool execution → tool results → repeat → final text.**

The most reliable Claude applications combine explicit instructions, structured context, representative examples, automated evaluation, strict output validation, and carefully controlled tool execution.
