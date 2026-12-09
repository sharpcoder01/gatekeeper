from math import ceil

from gatekeeper.cascade import rejection_reason
from gatekeeper.config import Settings
from gatekeeper.features import message_text
from training.prepare_data import Pair


def usage(pair: Pair, small: bool) -> tuple[int, int]:
    recorded = pair.small_tokens if small else pair.frontier_tokens
    if recorded is not None:
        return recorded
    text = pair.small_response if small else pair.frontier_response
    prompt = sum(4 + ceil(len(message_text(msg.content).encode("utf-8")) / 4) for msg in pair.request.messages)
    return prompt, ceil(len(text.encode("utf-8")) / 4)


def cost(pair: Pair, settings: Settings, small: bool) -> float | None:
    recorded = pair.small_cost_usd if small else pair.frontier_cost_usd
    if recorded is not None:
        return recorded
    prices = settings.small_prices if small else settings.frontier_prices
    return prices.cost(*usage(pair, small)) if prices.input or prices.output else None


def small_cascades(pair: Pair, settings: Settings) -> bool:
    payload = {"choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": pair.small_response}}]}
    return rejection_reason(pair.request, payload, settings.min_response_words) is not None
