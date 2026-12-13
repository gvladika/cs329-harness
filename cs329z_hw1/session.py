import re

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


SYSTEM_MSG = """
You are Cardinal, an assistant with access to an email
archive, company documents, and other tools.

When a user requests information that requires a tool,
you must invoke the appropriate tool using the specified
tool-calling protocol.

Do not merely describe an intended tool invocation.
Do not simulate tool execution or invent tool results.

If you need to search, read, or compute something,
emit an actual tool call and wait for its result.

Only provide a final answer when you have obtained
the information necessary to answer the user's request,
or an actual tool result indicates that you cannot proceed.
"""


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
            "content": SYSTEM_MSG + "\n\n" + render_tools(tool_registry.schemas()),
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

            debug_messages(self.messages)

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

            print("debug> LLM reply:" + reply)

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

            # no tool call, we're done unless reply was incomplete
            if parsed_response.tool_call is None:
                if is_incomplete_answer(parsed_response.text):
                    self._append_messages(
                        "user",
                        "Continue. Execute the action you just described "
                        "by emitting a valid tool call.",
                    )
                    continue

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


def debug_messages(
    messages: list[dict],
    show_system: bool = False,
) -> None:
    print(f"\n=== LLM INPUT | {count_message_tokens(messages)} tokens ===")

    for i, msg in enumerate(messages):
        role = msg["role"].upper()
        content = msg["content"]

        print(f"\n--- [{i}] {role} | {count_tokens(content)} tokens ---")

        if msg["role"] == "system" and not show_system:
            print("[System prompt omitted]")
        else:
            print(content)

    print("\n" + "=" * 80)


def is_incomplete_answer(text: str) -> bool:
    patterns = [
        r"\bi['’]ll (look|search|check|find|read|retrieve)",
        r"\blet me (look|search|check|find|read)",
        r"\bi will (look|search|check|find|read)",
    ]

    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)
