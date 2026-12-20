import json
import textwrap

import jsonschema

from cs329z_hw1.types import ParsedResponse, ToolCall, ToolResult, ToolSpec

TOOL_OPEN_TAG: str = "<tool_call>"
TOOL_CLOSE_TAG: str = "</tool_call>"


class ToolRegistry:
    def __init__(self, init_tools: list[ToolSpec]) -> None:
        self.tool_by_name: dict[str, ToolSpec] = {
            tool.name: tool for tool in init_tools
        }

    def add_tool(self, tool_spec: ToolSpec) -> None:
        self.tool_by_name[tool_spec.name] = tool_spec

    def schemas(self) -> list[dict]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in self.tool_by_name.values()
        ]

    def validate(self, name: str, args: dict) -> ToolResult | None:
        # check by name
        if name not in self.tool_by_name:
            return ToolResult(
                status="unknown_tool", content="No tool registered under that name"
            )

        tool = self.tool_by_name[name]

        # check JSON format
        validator = jsonschema.Draft202012Validator(tool.parameters)
        if not validator.is_valid(args):
            return ToolResult(status="invalid_args", content="Invalid tool args")

        return None

    def execute(self, name: str, args: dict) -> ToolResult:
        validation_result = self.validate(name, args)
        if validation_result:
            return validation_result

        tool = self.tool_by_name[name]

        try:
            tool_output = tool.fn(**args)
        except Exception as exc:
            return ToolResult(status="tool_error", content=f"{exc}")

        return ToolResult(status="ok", content=f"{tool_output}")


def render_tools(schemas: list[dict]) -> str:

    reply = textwrap.dedent(f"""\
PROTOCOL FOR EMITTING TOOL CALLS:
When a tool is appropriate or requested, call it by outputting a single <tool_call> tag containing a JSON object with "name" (str) and "args" (dict):

<tool_call>{{"name": "tool_name", "args": {{"arg_name": "value"}}}}</tool_call>

Only use tool names and argument keys/types allowed by the schemas below. Do not invent tools or arguments.

There should be only one tool call in the reply!

You have access to the following tools. :
        {json.dumps(schemas, indent=2)}
""")

    return reply


def format_tool_call(text: str, call: ToolCall) -> str:
    json_call = {"name": call.name, "args": call.args}
    encoded_call = f"""
      {text}{TOOL_OPEN_TAG}{json.dumps(json_call)}{TOOL_CLOSE_TAG}
    """
    return encoded_call


def parse_response(text: str) -> ParsedResponse:
    tool_open_idx = text.find(TOOL_OPEN_TAG)

    # no encoded tool
    if tool_open_idx == -1:
        return ParsedResponse(text=text, tool_call=None, error=None)

    # start...<tool_call>
    text_start = text[:tool_open_idx].lstrip()
    # {tool call}</tool_call> end...
    text_remainder = text[tool_open_idx:]

    decoder = json.JSONDecoder()
    tool_call_str: dict

    # fetch tool_call as encoded JSON
    try:
        json_start_idx = len(TOOL_OPEN_TAG)
        tool_call_str, json_obj_end_idx = decoder.raw_decode(
            text_remainder[json_start_idx:].lstrip()
        )
    except json.JSONDecodeError as exc:
        print(f"{exc}")
        return ParsedResponse(
            text=text,
            tool_call=None,
            error=f"{exc}",
        )

    # remainder has to start with </tool_call>
    post_tool_call_idx = json_start_idx + json_obj_end_idx
    post_tool_call_str = text_remainder[post_tool_call_idx:].lstrip()
    if not post_tool_call_str.startswith(TOOL_CLOSE_TAG):
        return ParsedResponse(text=text, tool_call=None, error=None)

    # get name and args
    name = tool_call_str.get("name")
    args = tool_call_str.get("args", {})

    # invalid encoding of json
    if not isinstance(name, str) or not isinstance(args, dict):
        return ParsedResponse(
            text=text,
            tool_call=None,
            error=f"Invalid tool encoding: {tool_call_str}",
        )

    # multiple tags
    if TOOL_OPEN_TAG in text_remainder[json_start_idx:].lstrip()[json_obj_end_idx:]:
        return ParsedResponse(
            text=text,
            tool_call=None,
            error="There should be only one tool call in the reply!",
        )

    no_call_text = text_start.strip().replace(
        f"{TOOL_OPEN_TAG}{tool_call_str}{TOOL_CLOSE_TAG}", ""
    )
    return ParsedResponse(
        text=no_call_text,
        tool_call=ToolCall(name=name, args=args),
        error=None,
    )
