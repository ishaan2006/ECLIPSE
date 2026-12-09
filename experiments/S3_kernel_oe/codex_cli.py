"""Use Codex exec as the OpenEvolve model transport."""
import asyncio
import json
import os
import subprocess

from openevolve.llm.base import LLMInterface


class CodexCLI(LLMInterface):
    def __init__(self, config):
        self.config = config
        self.last_usage = None

    async def generate(self, prompt, **kwargs):
        return await asyncio.to_thread(self._generate, prompt)

    async def generate_with_context(self, system_message, messages, **kwargs):
        prompt = "\n\n".join([system_message, *(message["content"] for message in messages)])
        return await self.generate(prompt, **kwargs)

    def _generate(self, prompt):
        binary = os.environ.get("S3_OE_CODEX", "/opt/homebrew/bin/codex")
        command = [binary, "exec", "--json", "--ephemeral", "--ignore-user-config",
                   "--skip-git-repo-check", "--sandbox", "read-only", "-m", self.config.name,
                   "-c", f"model_reasoning_effort={self.config.reasoning_effort}", "-"]
        result = subprocess.run(command, input=prompt, capture_output=True, text=True,
                                cwd="/private/tmp", timeout=self.config.timeout, check=False)
        replies = []
        errors = []
        for line in result.stdout.splitlines():
            event = json.loads(line)
            if event["type"] == "item.completed" and event["item"]["type"] == "agent_message":
                replies.append(event["item"]["text"])
            if event["type"] == "turn.completed":
                usage = event.get("usage", {})
                self.last_usage = {"prompt_tokens": usage.get("input_tokens", 0),
                                   "completion_tokens": usage.get("output_tokens", 0),
                                   "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0)}
            if event["type"] in {"error", "turn.failed"}:
                errors.append(str(event.get("message", event.get("error", ""))))
        if result.returncode or not replies:
            raise RuntimeError(f"Codex exec failed ({result.returncode}): {' '.join(errors)[-1200:]}")
        return replies[-1]
