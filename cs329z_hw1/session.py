from cs329z_hw1.llm import OutputTruncated
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.types import (
    AgentConfig,
    AgentResult,
    LMCallable,
    ParsedResponse,
    ToolResult,
)
from cs329z_hw1.registry import ToolRegistry, render_tools, parse_response


SYSTEM_MSG = "You are an assistant whose purpose is to help user requests."


class AgentSession:
    def __init__(
        self, lm: LMCallable, tool_registry: ToolRegistry, config: AgentConfig
    ) -> None:
        self.lm: LMCallable = lm
        self.mode = "auto"
        self.tool_registry: ToolRegistry = tool_registry
        self.config = config

        sys_msg = {
            "role": "system",
            "content": SYSTEM_MSG + render_tools(tool_registry.schemas()),
        }

        self.messages: list[dict] = [sys_msg]
        self.transcript: list[dict] = []

    def send(self, user_message: str) -> AgentResult:
        # store user input
        self._append_messages("user", user_message)
        self._append_transcript("user", user_message)

        total_tokens = 0
        num_of_turns = 0
        num_of_errors = 0
        status = "done"
        reply = ""

        # main loop
        while True:
            # check for max turns
            if num_of_turns == self.config.max_turns:
                status = "max_turns"
                break

            # check for token total
            if total_tokens >= self.config.token_budget:
                status = "token_budget"
                break

            # check for accumulated errors
            if num_of_errors == 3:
                status = "malformed"
                break

            # increase turn counter
            num_of_turns += 1

            # sum input
            input_tokens = count_message_tokens(self.messages)

            # LLM invocation
            try:
                reply = self.lm(self.messages)
            except OutputTruncated as exc:
                num_of_errors += 1
                # record error msg
                error_msg = f"LM invocation threw OutputTruncated: {exc}"
                self.transcript.append(
                    {
                        "type": "error",
                        "content": error_msg,
                    }
                )
                # add message to msgs
                self._append_messages("assistant", error_msg)
                continue

            print("reply", reply)

            # sum output and add all to total
            output_tokens = count_tokens(reply)
            total_tokens += input_tokens + output_tokens

            # log reply
            self._append_messages("assistant", reply)
            self._append_transcript("assistant", reply)

            # parse the response
            parsed_response: ParsedResponse = parse_response(reply)
            if parsed_response.error:
                num_of_errors += 1
                # record error msg
                error_msg = f"LM returned unparsable reply. Error is the following: {parsed_response.error}"
                self.transcript.append(
                    {
                        "type": "error",
                        "content": error_msg,
                    }
                )
                # add message to msgs
                self._append_messages("user", error_msg)
                continue

            # no tool call, we're done
            if parsed_response.tool_call is None:
                status = "done"
                break

            # there's a tool call to proces
            tool_call = parsed_response.tool_call

            # append to transcript
            self.transcript.append(
                {
                    "type": "tool_call",
                    "name": tool_call.name,
                    "args": tool_call.args,
                }
            )

            # execute tool
            tool_result: ToolResult = self.tool_registry.execute(
                tool_call.name, tool_call.args
            )

            # append tool result to transcript
            self.transcript.append(
                {
                    "type": "tool_result",
                    "name": tool_call.name,
                    "status": tool_result.status,
                    "content": tool_result.content,
                }
            )

            # handle errors
            if tool_result.status in ["unknown_tool", "invalid_args"]:
                num_of_errors += 1
                # record error msg
                error_msg = f"Tool execution exited with status {tool_result.status}. Error details: {tool_result.content}"
                self.transcript.append(
                    {
                        "type": "error",
                        "content": error_msg,
                    }
                )
                # add message to msgs
                self._append_messages("user", error_msg)
                continue

            # turn was successful
            num_of_errors = 0

            ## add to messages
            tool_msg = f"""
                Tool result from {tool_call.name}:
                Status: {tool_result.status}
                Content: {tool_result.content}
            """
            self._append_messages("user", tool_msg)

        return AgentResult(text=reply, status=status, transcript=self.transcript.copy())

    def transcript(self) -> list[dict]:
        return self.transcript

    def set_mode(self, mode: str) -> None:
        # "confirm" or "auto"
        self.mode = mode

    def _append_messages(self, role: str, msg: str) -> None:
        self.messages.append(
            {
                "role": role,
                "content": msg,
            }
        )

    def _append_transcript(self, role: str, msg: str) -> None:
        self.transcript.append(
            {
                "type": role,
                "content": msg,
            }
        )
