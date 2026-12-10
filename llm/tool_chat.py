"""Compatibility adapter for native model-selected tool calls."""

from llm.client import ChatCompletionClient


class ToolChat:
    def __init__(self, client=None):
        self.client = client or ChatCompletionClient()

    @property
    def last_attempts(self) -> list[dict]:
        return self.client.attempts

    def complete(self, messages, tools=None, *, json_mode=False, before_request):
        return self.client.complete(messages, tools, json_mode=json_mode,
                                    before_request=before_request).message
