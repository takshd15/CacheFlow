"""Estimates how long a worker needs to read a prompt.

The formula was fitted to the Week 1 measurements on one GPU. One fixed cost per token
did not fit, because later tokens of a prompt cost more than earlier ones. How it was
fitted: experiments/week1/notes.md
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReadingTime:
    fixed_ms: float
    ms_per_prompt_token: float
    ms_per_uncached_token: float
    # Multiplied by (prompt_tokens² - cached_tokens²): later tokens cost more.
    ms_per_squared_token: float

    def estimate_ms(self, prompt_tokens: int, cached_tokens: int) -> float:
        return (
            self.fixed_ms
            + self.ms_per_prompt_token * prompt_tokens
            + self.ms_per_uncached_token * (prompt_tokens - cached_tokens)
            + self.ms_per_squared_token * (prompt_tokens**2 - cached_tokens**2)
        )
