from typing import Optional

from cs329z_hw1.agent.tools.docs import read_doc, search_docs
from cs329z_hw1.agent.tools.emails import EmailTools
from cs329z_hw1.agent.tools.interactive import ask_user
from cs329z_hw1.agent.tools.memory import recall, remember
from cs329z_hw1.agent.tools.terminal import (
    run_terminal,
)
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
        session_tools = _compose_cardinal_tools()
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


def _compose_cardinal_tools() -> list[ToolSpec]:
    freg = _function_registry()

    c_tools = [
        cardinal_spec(tool_name, f"Tool used for {tool_name}", freg[tool_name])
        for tool_name in CARDINAL_TOOLS
    ]
    return c_tools


def _function_registry() -> dict:
    email_tools = EmailTools()
    return {
        "search_emails": email_tools.search_emails,
        "read_email": email_tools.read_email,
        "email_qa": email_tools.email_qa,
        "daily_digest": email_tools.daily_digest,
        "search_docs": search_docs,
        "read_doc": read_doc,
        "run_terminal": run_terminal,
        "remember": remember,
        "recall": recall,
        "ask_user": ask_user,
    }
