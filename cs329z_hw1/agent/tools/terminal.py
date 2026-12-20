from cs329z_hw1.sandbox import TerminalResult, run_terminal
from cs329z_hw1.tokens import CHARS_PER_TOKEN, count_tokens

MAX_OUTPUT_TOKENS = 2000


class TerminalTool:
    def __init__(self, workspace, terminal_timeout) -> None:
        self.workspace = workspace
        self.terminal_timeout = terminal_timeout

    def run_terminal_tool(self, cmd: str) -> str:
        terminal_result = run_terminal(
            cmd, workspace=self.workspace, timeout=self.terminal_timeout
        )

        if terminal_result.timed_out:
            raise Exception("cmd execution timed out")

        if terminal_result.rejected:
            raise Exception(
                f"cmd execution was rejected with following reason: {terminal_result.reason}"
            )

        if terminal_result.exit_code > 0:
            pass

        prefix = (
            "cmd was succesffully executed with:\n"
            if terminal_result.exit_code == 0
            else "cmd execution exited with:\n"
        )
        exit_code = f"Exit code: {terminal_result.exit_code}\n"
        suffix = (
            ""
            if terminal_result.exit_code == 0
            else f"rejection reason: {terminal_result.reason}"
        )

        observation = (
            f"{prefix}{exit_code}"
            f"STDOUT:\n{terminal_result.stdout}\n"
            f"STDERR:\n{terminal_result.stderr}\n"
            f"{suffix}"
        )

        if count_tokens(observation) > MAX_OUTPUT_TOKENS:
            reserved_len = (
                len(prefix)
                + len(exit_code)
                + len(suffix)
                + len("STDOUT:\n\n")
                + len("STDERR:\n\n")
            )
            stdout_trunc, stderr_trunc = self._truncate_output(
                terminal_result, reserved_len
            )
            observation = (
                f"{prefix}{exit_code}"
                f"STDOUT:\n{stdout_trunc}\n"
                f"STDERR:\n{stderr_trunc}\n"
                f"{suffix}"
            )

        if terminal_result.exit_code > 0:
            raise Exception(observation)

        return observation

    def _truncate_output(
        self, terminal_result: TerminalResult, reserved_len: int
    ) -> tuple:
        remaining = MAX_OUTPUT_TOKENS * CHARS_PER_TOKEN - reserved_len

        stderr_available_len = remaining // 2
        stderr_trunced = (
            terminal_result.stderr[:stderr_available_len]
            if len(terminal_result.stderr) > stderr_available_len
            else terminal_result.stderr
        )

        stdout_available_len = remaining - len(stderr_trunced)
        stdout_trunced = (
            terminal_result.stdout[:stdout_available_len]
            if len(terminal_result.stdout) > stdout_available_len
            else terminal_result.stdout
        )

        return stdout_trunced, stderr_trunced
