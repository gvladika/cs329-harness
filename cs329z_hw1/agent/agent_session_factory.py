from typing import Optional

from cs329z_hw1.agent.tools.emails import EmailTools
from cs329z_hw1.agent.tools.docs import DocsTool
from cs329z_hw1.agent.tools.terminal import TerminalTool
from cs329z_hw1.agent.tools.interactive import ask_user
from cs329z_hw1.agent.tools.memory import recall, remember
from cs329z_hw1.cardinal import CARDINAL_TOOLS, cardinal_spec
from cs329z_hw1.registry import ToolRegistry
from cs329z_hw1.session import AgentSession
from cs329z_hw1.types import AgentConfig, LMCallable, ToolSpec


def create_agent_session(
    lm: LMCallable,
    tools: Optional[list[ToolSpec]],
    config: AgentConfig,
) -> AgentSession:
    if tools is None:
        aux_lm = config.aux_lm if config.aux_lm is not None else lm
        session_tools = _compose_cardinal_tools(aux_lm, config)
    else:
        session_tools = tools.copy()
        if config.user is not None:
            session_tools.append(
                cardinal_spec("ask_user", "Tool used for ask_user", ask_user)
            )
        if config.memory_dir is not None:
            session_tools.append(
                cardinal_spec("remember", "Tool used for remember", remember)
            )
            session_tools.append(
                cardinal_spec("recall", "Tool used for recall", recall)
            )

    tool_registry = ToolRegistry(session_tools)
    agent_session = AgentSession(lm, tool_registry, config)
    return agent_session


def _compose_cardinal_tools(aux_lm: LMCallable, config: AgentConfig) -> list[ToolSpec]:
    freg = _function_registry(aux_lm, config)

    c_tools = [
        cardinal_spec(tool_name, freg[tool_name]["desc"], freg[tool_name]["func"])
        for tool_name in CARDINAL_TOOLS
    ]
    return c_tools


def _function_registry(aux_lm: LMCallable, config: AgentConfig) -> dict:
    email_tools = EmailTools(aux_lm)
    docs_tools = DocsTool()
    terminal_tool = TerminalTool(config.workspace, config.terminal_timeout)
    return {
        "search_emails": {
            "desc": "Search the email archive using BM25 keyword retrieval. Returns ranked matching emails with IDs, subjects, senders, dates.",
            "func": email_tools.search_emails,
        },
        "read_email": {
            "desc": "Retrieve the full contents of an email by its unique email ID.",
            "func": email_tools.read_email,
        },
        "email_qa": {
            "desc": "Answer factual questions about the email archive using up to three retrieval hops. Returns an answer and supporting email IDs.",
            "func": email_tools.email_qa,
        },
        "daily_digest": {
            "desc": "Generate a prioritized summary of all emails from a specified date in YYYY-MM-DD format.",
            "func": email_tools.daily_digest,
        },
        "search_docs": {
            "desc": "Search the docs using BM25 keyword retrieval. Returns ranked matching docs with IDs, titles and shor snippets.",
            "func": docs_tools.search_docs,
        },
        "read_doc": {
            "desc": "Retrieve the one part of contents of a doc by its unique doc id. Returns DocWindow object with the retrieved text, along with start line, end line and total number of lines",
            "func": docs_tools.read_doc,
        },
        "run_terminal": {
            "desc": """
                Execute a shell command in the sandboxed workspace.

                The workspace contains:
                - emails.jsonl: the complete email archive
                - docs/: company documents

                Use this tool for computation, aggregation, data
                analysis, and inspecting files.

                Python is available through python3 -c '...'.
                Here-documents and command substitution are not
                supported.

                Large outputs may be truncated and saved to a file
                for further inspection.
                """,
            "func": terminal_tool.run_terminal_tool,
        },
        "remember": {"desc": "defwe", "func": remember},
        "recall": {"desc": "defwe", "func": recall},
        "ask_user": {"desc": "defwe", "func": ask_user},
    }
