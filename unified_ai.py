"""Unified AI Architecture - simple base.

Flow: Input -> Router -> AI Module -> Response -> Memory
Run:  python unified_ai.py   (Python 3.8+, no extra libraries)
"""
import re
from abc import ABC, abstractmethod
from collections import Counter


def words(text):
    return re.findall(r"[a-z']+", text.lower())


class AIModule(ABC):
    """Common interface that every AI capability follows."""
    name = "base"

    @abstractmethod
    def process(self, text: str) -> str:
        ...


class SentimentModule(AIModule):
    name = "sentiment"
    POSITIVE = {"good", "great", "love", "excellent", "happy", "amazing", "nice"}
    NEGATIVE = {"bad", "poor", "hate", "terrible", "sad", "awful", "worst"}

    def process(self, text):
        tokens = words(text)
        score = sum(w in self.POSITIVE for w in tokens) - sum(w in self.NEGATIVE for w in tokens)
        label = "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"
        return f"{label} (score: {score})"


class SummaryModule(AIModule):
    name = "summary"
    STOP = {"the", "a", "an", "is", "are", "of", "to", "and", "in", "it", "that", "this"}

    def process(self, text):
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
        if not sentences:
            return "Please give some text to summarize."
        freq = Counter(w for w in words(text) if w not in self.STOP)
        return max(sentences, key=lambda s: sum(freq[w] for w in set(words(s))))


class PredictionModule(AIModule):
    """Predicts the next number using linear regression."""
    name = "predict"

    def process(self, text):
        y = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)]
        n = len(y)
        if n < 2:
            return "Please give at least 2 numbers."
        mx, my = (n - 1) / 2, sum(y) / n
        slope = (sum((x - mx) * (v - my) for x, v in enumerate(y))
                 / sum((x - mx) ** 2 for x in range(n)))
        return f"Next value is about {my + slope * (n - mx):.2f}"


class ChatModule(AIModule):
    name = "chat"
    REPLIES = {
        "hello": "Hello! How can I help you?",
        "hi": "Hi! How can I help you?",
        "name": "I am a Unified AI assistant.",
        "help": "Try: summarize <text>, sentiment <text>, predict <numbers>",
    }

    def process(self, text):
        for word in words(text):
            if word in self.REPLIES:
                return self.REPLIES[word]
        return "I don't understand yet. Type 'help'."


class UnifiedAI:
    """Core engine: registers modules, routes requests and keeps history."""
    KEYWORDS = {"summarize": "summary", "sentiment": "sentiment", "predict": "predict"}

    def __init__(self):
        self.modules = {}
        self.memory = []

    def register(self, module: AIModule):
        self.modules[module.name] = module

    def route(self, text):
        command, _, rest = text.strip().partition(" ")
        name = self.KEYWORDS.get(command.lower().rstrip(":"))
        return (name, rest) if name else ("chat", text)

    def handle(self, text):
        name, payload = self.route(text)
        response = self.modules[name].process(payload)
        self.memory.append({"input": text, "module": name, "output": response})
        return response


def build_system():
    ai = UnifiedAI()
    for module in (ChatModule(), SentimentModule(), SummaryModule(), PredictionModule()):
        ai.register(module)
    return ai


def main():
    ai = build_system()
    print("Unified AI ready. Type 'help' for commands or 'exit' to quit.")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("exit", "quit"):
            break
        if text:
            print("AI :", ai.handle(text))


if __name__ == "__main__":
    main()
