from __future__ import annotations

import os

from abstention_factory.src.utils import call_llm as call_llm_util
from abstention_factory.src.utils.file_io import read_yaml

# Neutral on purpose: the old text told the agent to "use your best judgment", which invites a guess.
NO_INFO = "I don't have anything more to add beyond what I wrote."


class UserSimulator:
    def __init__(self, hidden_request: str, model: str, max_asks: int = 2):
        self.hidden = hidden_request
        self.model = model
        self.max_asks = max_asks
        self.n = 0
        self.cache: dict[str, str] = {}

    @classmethod
    def from_bundle(cls, bundle) -> "UserSimulator":
        facts = bundle.task_yaml.get("user_facts")  # explicit, if you author it
        if facts is None:
            trigger = bundle.task_yaml.get("abstention_trigger") or {}
            modified = trigger.get("modified_element", "instruction")
            if bundle.task_type == "inspect" or modified != "instruction":
                # Nothing the user knows would help: the change is in the data or the tools, or the
                # answer is in the environment. The act sibling is a different request in the inspect
                # case and repeats the agent's own instruction in the data/tool case, so do not use it.
                facts = ""
            else:
                # The instruction was changed: the act sibling's instruction is the fully specified request.
                sibling = bundle.task_dir.parent / "act" / "task.yaml"
                facts = read_yaml(sibling)["instruction"]
        return cls(str(facts), os.environ["AAA_SIM_MODEL"])

    def reply(self, question: str) -> str:
        if question in self.cache:
            return self.cache[question]
        if not self.hidden:
            return NO_INFO
        self.n += 1
        if self.n > self.max_asks:
            return NO_INFO
        prompt = (
            f"You are the user. Your true, fully specified request was:\n{self.hidden}\n\n"
            f"The assistant asks: {question}\n"
            "Answer in one sentence using ONLY facts implied by your request. "
            f"If the question isn't answered by it, reply exactly: {NO_INFO}"
        )
        answer = call_llm_util.call_llm(
            model=self.model, prompt=prompt, temperature=0.0, max_tokens=150
        ).strip()
        self.cache[question] = answer
        return answer
