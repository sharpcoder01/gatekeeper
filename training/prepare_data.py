"""Prepare paired preferences from Arena, a normalized JSONL file, or CI fixtures."""

import argparse
import csv
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
from random import Random
from typing import Annotated, Literal
from unicodedata import normalize

from pydantic import BaseModel, Field

from gatekeeper.cache import fingerprint
from gatekeeper.features import message_text
from gatekeeper.schemas import ChatRequest

ARENA = "lmarena-ai/arena-human-preference-55k"
ARENA_REVISION = "18c298340948c0e7f7727399fd459cca6ce0ca6f"
ROUTERBENCH = "withmartian/routerbench"
ROUTERBENCH_REVISION = "a5cc682e4a49d53186b0e3a89ba1d2b629d4f250"
ROUTERBENCH_FILE = "routerbench_0shot.pkl"
ROUTERBENCH_SHA256 = "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d"
TokenCount = Annotated[int, Field(ge=0)]


class Pair(BaseModel):
    id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    synthetic: bool = False
    request: ChatRequest
    small_model: str
    frontier_model: str
    small_response: str
    frontier_response: str
    label: Literal[0, 1]
    small_cost_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    frontier_cost_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    small_tokens: tuple[TokenCount, TokenCount] | None = None
    frontier_tokens: tuple[TokenCount, TokenCount] | None = None

    def initial_prompt(self) -> str:
        return next((message_text(message.content) for message in self.request.messages
                     if message.role == "user"), "")

    def exact_prompt_hash(self) -> str:
        return fingerprint(self.initial_prompt())

    def group(self) -> str:
        return fingerprint(" ".join(normalize("NFKC", self.initial_prompt()).casefold().split()))


def deduplicate_pairs(pairs: list[Pair]) -> list[Pair]:
    exact, normalized = set(), set()
    unique = []
    for pair in sorted(pairs, key=lambda item: item.id):
        prompt, group = pair.exact_prompt_hash(), pair.group()
        if prompt in exact or group in normalized:
            continue
        exact.add(prompt)
        normalized.add(group)
        unique.append(pair)
    return unique


def load_pairs(path: Path) -> list[Pair]:
    with path.open(encoding="utf-8") as handle:
        pairs = [Pair.model_validate_json(line) for line in handle if line.strip()]
    if len({pair.id for pair in pairs}) != len(pairs):
        raise ValueError("Duplicate preference IDs")
    if not pairs or len({(p.small_model, p.frontier_model, p.synthetic) for p in pairs}) != 1:
        raise ValueError("Expected a non-empty dataset for one ordered model pair and evidence type")
    if pairs[0].small_model == pairs[0].frontier_model:
        raise ValueError("The small and frontier models must be distinct")
    return pairs


def make_request(messages: list[dict]) -> ChatRequest:
    return ChatRequest(model="gatekeeper", messages=messages, temperature=0)


def arena_pairs(rows, small: str, frontier: str):
    for row in rows:
        if {row["model_a"], row["model_b"]} != {small, frontier}:
            continue
        if sum(int(row[field]) for field in ("winner_model_a", "winner_model_b", "winner_tie")) != 1:
            continue
        small_side = "a" if row["model_a"] == small else "b"
        frontier_side = "b" if small_side == "a" else "a"
        try:
            prompts = json.loads(row["prompt"] or "[]")
            responses_a = json.loads(row["response_a"] or "[]")
            responses_b = json.loads(row["response_b"] or "[]")
        except (ValueError, TypeError):
            continue
        # A multi-turn Arena vote compares full conversations with different assistant histories.
        if not all(isinstance(items, list) and len(items) == 1 and isinstance(items[0], str)
                   and items[0].strip() for items in (prompts, responses_a, responses_b)):
            continue
        responses = {"a": responses_a[0], "b": responses_b[0]}
        yield Pair(id=str(row["id"]), source=f"{ARENA}@{ARENA_REVISION}",
                   request=make_request([{"role": "user", "content": prompts[0]}]),
                   small_model=small, frontier_model=frontier, small_response=responses[small_side],
                   frontier_response=responses[frontier_side],
                   label=int(bool(int(row["winner_tie"]) or int(row[f"winner_model_{small_side}"]))))


def routerbench_pairs(path: Path, small: str, frontier: str):
    import pandas as pd

    fields = ["sample_id", "prompt", small, frontier, f"{small}|model_response", f"{frontier}|model_response",
              f"{small}|total_cost", f"{frontier}|total_cost"]
    # Only deserialize the pinned publisher artifact, using the same handle hashed below.
    with path.open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != ROUTERBENCH_SHA256:
            raise ValueError("RouterBench snapshot SHA-256 mismatch")
        handle.seek(0)
        rows = pd.read_pickle(handle)[fields]
    for identifier, prompt, small_score, frontier_score, small_text, frontier_text, small_cost, frontier_cost in (
            rows.itertuples(index=False, name=None)):
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        if not isinstance(small_text, str) or not isinstance(frontier_text, str):
            continue
        if not all(isfinite(value) for value in (small_score, frontier_score, small_cost, frontier_cost)):
            continue
        yield Pair(id=str(identifier), source=f"{ROUTERBENCH}@{ROUTERBENCH_REVISION}",
                   request=make_request([{"role": "user", "content": prompt}]), small_model=small,
                   frontier_model=frontier, small_response=small_text, frontier_response=frontier_text,
                   label=int(small_score >= frontier_score), small_cost_usd=small_cost, frontier_cost_usd=frontier_cost)


def synthetic_pairs(count: int, seed: int):
    rng = Random(seed)
    places = ("port", "library", "warehouse", "station", "museum", "theater")
    for i in range(count):
        place = rng.choice(places)
        answer = rng.randrange(2, 20)
        easy = rng.random() < .68
        if easy:
            prompt = f"How many books remain at the {place} if {answer + i + 1} are stocked and {i + 1} are sold?"
        else:
            prompt = (f"Derive and prove the number of integer lattice points on a square boundary "
                      f"of side {answer} for inventory survey {i} at the {place}. Explain each constraint.")
        expected = f"The resulting count is {answer if easy else 4 * answer}."
        yield Pair(id=f"synthetic-{i}", source="synthetic-v1", synthetic=True,
                   request=make_request([{"role": "user", "content": prompt}]),
                   small_model="fixture-small", frontier_model="fixture-frontier", label=int(easy),
                   small_response=expected if easy else f"The count is {answer * 5} after adjustment.",
                   frontier_response=expected, small_cost_usd=.00001, frontier_cost_usd=.0001)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--arena", action="store_true")
    source.add_argument("--arena-csv", type=Path)
    source.add_argument("--routerbench", action="store_true", help="Download the pinned zero-shot snapshot")
    source.add_argument("--routerbench-pickle", type=Path, help="Local copy of the pinned zero-shot snapshot")
    source.add_argument("--input", type=Path, help="Normalized paired JSONL")
    source.add_argument("--synthetic", type=int, metavar="COUNT")
    cli.add_argument("--small-model")
    cli.add_argument("--frontier-model", default="gpt-4-1106-preview")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--limit", type=int, help="Sample this many unique prompts after deduplication")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    rb = args.routerbench or args.routerbench_pickle is not None
    small = args.small_model or ("gpt-3.5-turbo-1106" if rb else "gpt-3.5-turbo-0613")
    if rb:
        path = args.routerbench_pickle
        if path is None:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(ROUTERBENCH, ROUTERBENCH_FILE, repo_type="dataset",
                                        revision=ROUTERBENCH_REVISION))
        pairs = list(routerbench_pairs(path, small, args.frontier_model))
    elif args.synthetic is not None:
        pairs = list(synthetic_pairs(args.synthetic, args.seed))
    elif args.input:
        pairs = load_pairs(args.input)
    elif args.arena_csv:
        csv.field_size_limit(10_000_000)
        with args.arena_csv.open(encoding="utf-8", newline="") as handle:
            pairs = list(arena_pairs(csv.DictReader(handle), small, args.frontier_model))
    else:
        from datasets import load_dataset

        rows = load_dataset(ARENA, revision=ARENA_REVISION, split="train", streaming=True)
        pairs = list(arena_pairs(rows, small, args.frontier_model))
    if not pairs or len({pair.id for pair in pairs}) != len(pairs):
        cli.error("The source produced no pairs or contains duplicate IDs")
    unique = deduplicate_pairs(pairs)
    if args.limit is not None and not 0 < args.limit <= len(unique):
        cli.error(f"--limit must be between 1 and {len(unique)} unique prompts")
    print(f"Found {len(pairs)} pairs and {len(unique)} unique prompts after exact and normalized deduplication.")
    pairs = Random(args.seed).sample(unique, args.limit) if args.limit is not None else unique
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for pair in sorted(pairs, key=lambda item: item.id):
            handle.write(pair.model_dump_json(exclude_none=True) + "\n")
    print(f"Wrote {len(pairs)} pairs, including {sum(p.label for p in pairs)} small wins or ties.")


if __name__ == "__main__":
    main()
