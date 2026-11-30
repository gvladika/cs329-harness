import jsonschema

from cs329z_hw1.types import ToolResult, ToolSpec


class ToolRegistry:
    def __init__(self, init_tools: list[ToolSpec]) -> None:
        self.tools: list[ToolSpec] = list(init_tools)
        self.tool_by_name: dict[str, ToolSpec] = {
            tool.name: tool for tool in self.tools
        }

    def add_tool(self, tool_spec: ToolSpec) -> None:
        if tool_spec.name not in self.tool_by_name:
            self.tools.append(tool_spec)
            self.tool_by_name[tool_spec.name] = tool_spec
        else:
            self.tools = [
                tool_spec if t.name == tool_spec.name else t for t in self.tools
            ]
            self.tool_by_name[tool_spec.name] = tool_spec

    def schemas(self) -> list[dict]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in self.tools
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
