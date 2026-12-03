import json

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
            "role": "assistant",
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
        status = "done"
        reply = ""

        # main loop
        while True:
            # check for max turns
            if num_of_turns == self.config.max_turns:
                status = "max_turns"
                break

            # check for token total
            if total_tokens > self.config.token_budget:
                status = "token_budget"
                break

            # LLM invocation
            reply = self.lm(self.messages)
            print("reply", reply)

            # log reply
            self._append_messages("assistant", reply)
            self._append_transcript("assistant", reply)

            # parse the response
            parsed_response: ParsedResponse = parse_response(reply)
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

            ## add to messages
            self._append_messages("assistant", tool_result.content)

            # increase turn counter
            num_of_turns += 1

            # increase token budget
            total_tokens += count_message_tokens(self.messages) + count_tokens(reply)

        return AgentResult(text=reply, status=status, transcript=self.transcript)

    def transcript(self) -> list[dict]:
        print("returning", self.transcript)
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
