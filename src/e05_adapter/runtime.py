"""Process-local hooks shared by the collector and the patched environment."""


class Runtime:
    tokenizer = None


runtime = Runtime()
