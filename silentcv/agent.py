"""The agent loop: ask the model, run the tool it chose, show it the result, repeat."""

import json

from .llm import ContextTooLong, InvalidToolCall

SYSTEM = """You are an engineer who repairs a computer vision project. You work in a Linux sandbox with \
one CPU core and no internet. Use the tools to read the code, run experiments and change files. Each \
command runs in a new shell that starts in the project folder and is stopped after {seconds} seconds. \
Call `submit` when the project is repaired. You have {turns} turns."""

OUTPUT_LIMIT = 6000


def tool(name, description, **parameters):
    properties = {k: {"type": "string", "description": v} for k, v in parameters.items()}
    schema = {"type": "object", "properties": properties, "required": list(parameters)}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


TOOLS = [
    tool("bash", "Run a shell command and return its output.", command="The command to run"),
    tool("write_file", "Create or replace a text file.", path="Path of the file", content="The whole new content"),
    tool("submit", "Finish. The project is graded as it is now."),
]


def shorten(text):
    """Keep the start and the end of long output. Errors are usually at the end."""
    if len(text) <= OUTPUT_LIMIT:
        return text
    half = OUTPUT_LIMIT // 2
    return f"{text[:half]}\n... {len(text) - OUTPUT_LIMIT} characters left out ...\n{text[-half:]}"


def call_tool(sandbox, name, arguments, seconds):
    """Run one tool. Mistakes by the model become text that it can read and learn from."""
    try:
        values = json.loads(arguments or "{}")
        if name == "bash":
            return shorten(sandbox.run(values["command"], seconds))
        if name == "write_file":
            sandbox.write_file(values["path"], values["content"])
            return "written"
        return f"error: there is no tool called {name}"
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as error:
        return f"error: bad arguments for {name}: {error!r}"


def solve(client, sandbox, instruction, trace, attempt=0, turns=40, seconds=120):
    """Work on one task. Returns why the loop ended and how many turns and tokens it used."""
    messages = [
        {"role": "system", "content": SYSTEM.format(turns=turns, seconds=seconds)},
        {"role": "user", "content": instruction},
    ]
    used = {"stop": "turn_limit", "turns": 0, "input_tokens": 0, "output_tokens": 0}
    for _ in range(turns):
        with trace.span("chat", **{"gen_ai.request.model": client.model}) as span:
            try:
                response, cached = client.chat(messages, TOOLS, attempt)
            except ContextTooLong:
                used["stop"] = "context_full"
                return used
            except InvalidToolCall as problem:  # costs a turn, like every other mistake by the model
                span["silentcv.invalid_call"] = str(problem)
                used["turns"] += 1
                messages.append({"role": "user", "content": "Your last tool call was not valid. Write it again."})
                continue
            message, usage = response["choices"][0]["message"], response.get("usage") or {}
            calls = message.get("tool_calls") or []
            span["gen_ai.usage.input_tokens"] = usage.get("prompt_tokens", 0)
            span["gen_ai.usage.output_tokens"] = usage.get("completion_tokens", 0)
            span["silentcv.cached"] = cached
            span["silentcv.text"] = message.get("content") or ""
            span["silentcv.reasoning"] = message.get("reasoning") or message.get("reasoning_content") or ""
        used["turns"] += 1
        used["input_tokens"] += usage.get("prompt_tokens", 0)
        used["output_tokens"] += usage.get("completion_tokens", 0)
        answer = {"role": "assistant", "content": message.get("content") or ""}
        messages.append(answer | ({"tool_calls": calls} if calls else {}))
        if not calls:
            messages.append({"role": "user", "content": "Use a tool, or call `submit` if you are done."})
        for call in calls:
            name, arguments = call["function"]["name"], call["function"]["arguments"]
            if name == "submit":
                used["stop"] = "submitted"
                return used
            with trace.span("execute_tool", **{"gen_ai.tool.name": name}) as span:
                span["silentcv.arguments"] = arguments
                span["silentcv.result"] = result = call_tool(sandbox, name, arguments, seconds)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    return used
