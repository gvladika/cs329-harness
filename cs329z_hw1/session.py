import json
import re
from typing import List

from cs329z_hw1.llm import OutputTruncated
from cs329z_hw1.tokens import CHARS_PER_TOKEN, count_message_tokens, count_tokens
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

MAX_OUTPUT_TOKENS = 1300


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
        user_input_idx = len(self.messages) - 1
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

            # check context size
            if not input_tokens <= self.config.context_budget:
                self.compact(user_input_idx)
                user_input_idx = 2
                input_tokens = count_message_tokens(self.messages)
                assert input_tokens <= self.config.context_budget

            # debug_messages(self.messages)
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

            # print("debug> LLM reply:" + reply)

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

            # truncate tool output if too large
            if count_tokens(tool_result.content) > MAX_OUTPUT_TOKENS:
                limit = MAX_OUTPUT_TOKENS * CHARS_PER_TOKEN
                tool_result.content = tool_result.content[:limit]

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

    def compact(self, user_msg_idx: int):
        print(
            f"---- compact. total msgs: {len(self.messages)}, user_msg_idx: {user_msg_idx}"
        )
        print(f"User msg: {self.messages[user_msg_idx]}")

        compact_prompt: List[dict] = []

        # reserved layout
        sys_msg: list[dict] = [self.messages[0]]
        last_user_msg: list[dict] = [self.messages[user_msg_idx]]

        reserved_context = (
            count_message_tokens(sys_msg)
            + count_message_tokens(last_user_msg)
            + count_message_tokens([{"role": "user", "content": "Summary: "}])
        )
        if (len(self.messages) - user_msg_idx) > 2:
            reserved_context += count_message_tokens(self.messages[-2:])

        available_context = self.config.context_budget - reserved_context
        available_len = available_context * CHARS_PER_TOKEN

        aux_system = f"Summarize the following conversation for an agent that will continue working on it. Preserve user constraints, important facts, decisions, unresolved tasks and relevant tool findings. Summary should be at most {available_len} characters long."
        compact_prompt.append({"role": "system", "content": aux_system})

        # from sys_msg to last_user_msg
        msgs_for_summary = []
        msgs_for_summary.extend(self.messages[1:user_msg_idx])
        if (len(self.messages) - user_msg_idx) > 2:
            msgs_for_summary.extend(self.messages[user_msg_idx + 1 : -2])
        aux_user = f"{json.dumps(msgs_for_summary)}"
        compact_prompt.append({"role": "user", "content": aux_user})

        summary = self.config.aux_lm(compact_prompt)
        if len(summary) > available_len:
            summary = summary[:available_len]
        new_msgs = []
        new_msgs.append(self.messages[0])
        new_msgs.append({"role": "user", "content": f"Summary: {summary}"})
        new_msgs.append(self.messages[user_msg_idx])
        if (len(self.messages) - user_msg_idx) > 2:
            new_msgs.extend(self.messages[-2:])

        self.messages = new_msgs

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
    pattern = (
        r"\b(i['’]ll|let me|i will)\s+"
        r"(look|search|check|find|read|retrieve|"
        r"count|inspect|print|calculate|compute|run|execute)\b"
    )

    return bool(re.search(pattern, text, re.IGNORECASE))
