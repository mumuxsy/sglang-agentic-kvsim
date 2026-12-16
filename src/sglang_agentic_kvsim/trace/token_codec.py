from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict

from sglang_agentic_kvsim.trace.schema import AgenticSession, AgenticTurn, HashScope, TraceMetadata


def _splitmix64(state: int) -> int:
    z = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


def token_ids_sha256(token_ids: list[int]) -> str:
    hasher = hashlib.sha256()
    if token_ids:
        hasher.update(struct.pack(f"<{len(token_ids)}I", *token_ids))
    return hasher.hexdigest()


def longest_common_prefix_len(left: list[int], right: list[int]) -> int:
    limit = min(len(left), len(right))
    idx = 0
    while idx < limit and left[idx] == right[idx]:
        idx += 1
    return idx


class DeterministicBlockTokenCodec:
    def __init__(
        self,
        *,
        block_size: int = 64,
        hash_id_scope: HashScope = HashScope.LOCAL,
        vocab_token_min: int = 1000,
        vocab_token_max: int = 31000,
        output_token_min: int = 31000,
        output_token_max: int = 32000,
        max_cached_blocks: int = 65536,
    ) -> None:
        if block_size < 4:
            raise ValueError(f"block_size must be >= 4 for injective header, got {block_size}")
        if vocab_token_max - vocab_token_min < 1000:
            raise ValueError("vocab token range must contain at least 1000 distinct tokens")
        if output_token_max <= output_token_min:
            raise ValueError("output token range must be non-empty")
        if not (output_token_max <= vocab_token_min or output_token_min >= vocab_token_max):
            raise ValueError("output token range must be disjoint from prompt vocab token range")
        self.block_size = block_size
        self.hash_id_scope = hash_id_scope
        self.vocab_token_min = vocab_token_min
        self.vocab_span = vocab_token_max - vocab_token_min
        self.output_token_min = output_token_min
        self.output_span = output_token_max - output_token_min
        self.max_cached_blocks = max_cached_blocks
        self._scope_index: dict[str, int] = {}
        self._block_cache: OrderedDict[tuple[int, int], tuple[int, ...]] = OrderedDict()

    @classmethod
    def from_metadata(cls, metadata: TraceMetadata) -> DeterministicBlockTokenCodec:
        return cls(
            block_size=metadata.block_size,
            hash_id_scope=metadata.hash_id_scope,
            vocab_token_min=metadata.vocab_token_min,
            vocab_token_max=metadata.vocab_token_max,
            output_token_min=metadata.output_token_min,
            output_token_max=metadata.output_token_max,
        )

    def scope_number(self, scope_id: str) -> int:
        if self.hash_id_scope == HashScope.GLOBAL:
            return 0
        existing = self._scope_index.get(scope_id)
        if existing is not None:
            return existing
        digest = hashlib.blake2b(scope_id.encode("utf-8"), digest_size=8).digest()
        scope_num = (int.from_bytes(digest, "little") % (self.vocab_span * self.vocab_span - 1)) + 1
        self._scope_index[scope_id] = scope_num
        return scope_num

    def encode_block(self, scope_id: str, block_id: int) -> tuple[int, ...]:
        if block_id < 0:
            raise ValueError(f"block_id must be non-negative, got {block_id}")
        scope_num = self.scope_number(scope_id)
        cache_key = (scope_num, block_id)
        cached = self._block_cache.get(cache_key)
        if cached is not None:
            self._block_cache.move_to_end(cache_key)
            return cached

        base = self.vocab_token_min
        span = self.vocab_span
        header = [
            base + (scope_num // span) % span,
            base + (scope_num % span),
            base + (block_id // span) % span,
            base + (block_id % span),
        ]
        seed = (scope_num << 32) ^ (block_id & 0xFFFFFFFF)
        tokens = header
        state = seed & 0xFFFFFFFFFFFFFFFF
        for _ in range(self.block_size - 4):
            state = _splitmix64(state)
            tokens.append(base + (state % span))
        block_tuple = tuple(tokens)
        self._block_cache[cache_key] = block_tuple
        if len(self._block_cache) > self.max_cached_blocks:
            self._block_cache.popitem(last=False)
        return block_tuple

    def materialize_turn_input_ids(self, session: AgenticSession, turn: AgenticTurn) -> list[int]:
        if turn.input_token_ids is not None:
            return list(turn.input_token_ids)
        if not turn.hash_ids:
            raise ValueError(f"Turn {turn.turn_id} has neither input_token_ids nor hash_ids")
        needed_blocks = (turn.input_len + self.block_size - 1) // self.block_size
        if len(turn.hash_ids) < needed_blocks:
            raise ValueError(
                f"Turn {turn.turn_id} needs {needed_blocks} blocks for input_len={turn.input_len}, "
                f"found {len(turn.hash_ids)}"
            )
        tokens: list[int] = []
        remaining = turn.input_len
        for block_id in turn.hash_ids[:needed_blocks]:
            block = self.encode_block(session.scope_id, block_id)
            if remaining >= self.block_size:
                tokens.extend(block)
                remaining -= self.block_size
            else:
                tokens.extend(block[:remaining])
                remaining = 0
                break
        return tokens

    def synthesize_non_colliding_output_ids(self, request_key: str, output_len: int) -> list[int]:
        if output_len <= 0:
            return []
        digest = hashlib.blake2b(request_key.encode("utf-8"), digest_size=8).digest()
        state = int.from_bytes(digest, "little")
        base = self.output_token_min
        span = self.output_span
        out: list[int] = []
        for _ in range(output_len):
            state = _splitmix64(state)
            out.append(base + (state % span))
        return out
