import jsonschema

from cs329z_hw1.types import ToolResult, ToolSpec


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
