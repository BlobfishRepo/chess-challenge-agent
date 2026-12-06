"""Typed grammar-prefix constraints for Hugging Face sequence generation.

The recognizer derives function names and ordinary signatures from the grammar
registry.  It deliberately remains a decoding guard, not a second authority:
the existing parser, validator, serializer, and TranslationResult enforce the
final result.
"""

from __future__ import annotations

from collections import OrderedDict
from string import ascii_letters, digits
from dataclasses import dataclass
import re
from typing import Iterable

from chess_app.grammar import challenge_text, parse_challenge, validate_challenge
from chess_app.grammar.registry import FUNCTIONS, SYMBOL_TYPES, ValueType
from chess_app.nlp.contracts import MAX_GRAMMAR_BYTES, parse_model_output


class ConstrainedDecodingError(ValueError):
    def __init__(self, message: str, prefix: str = ""):
        super().__init__(message)
        self.prefix = prefix


class _TokenTrieNode:
    __slots__ = ("children", "token_ids")
    def __init__(self):
        self.children: dict[str, _TokenTrieNode] = {}
        self.token_ids: list[int] = []


def _terminal(value: str) -> str:
    return "=" + value


_NUMBER = re.compile(r"[+-]?(?:\d+\.\d+|\d+)")
_NUMBER_PREFIX = re.compile(r"[+-]?(?:\d+(?:\.\d*)?)?")
_SQUARE = re.compile(r"[a-h][1-8]")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_IDENT_CONTINUATION = frozenset(ascii_letters + digits + "_")
_BINDER_TAIL = re.compile(r"\b(?:EXISTS|FORALL)\s*\(\s*[A-Za-z_][A-Za-z_0-9]*$")
_REJECTION_REASON = re.compile(r"^(?:AMBIGUOUS|UNSUPPORTED)(?:\s|$)")


@dataclass(frozen=True)
class _State:
    lhs: str
    rhs: tuple[str, ...]
    dot: int
    origin: int


class GrammarPrefixRecognizer:
    """Recognize prefixes of statically typed Grammar v1.1 model outputs."""

    _CHART_CACHE_LIMIT = 256
    _STATUS_CACHE_LIMIT = 8192

    def __init__(self, max_grammar_bytes: int = MAX_GRAMMAR_BYTES):
        self.max_grammar_bytes = max_grammar_bytes
        self.productions = self._build_productions()
        self._chart_cache: OrderedDict[tuple[str, ...], list[set[_State]]] = OrderedDict()
        self._status_cache: dict[str, tuple[bool, bool]] = {}
        self._sealed_lex_cache: dict[str, tuple[str, ...]] = {}
        self._scope_cache: dict[tuple[str, ...], tuple[bool, set[str]]] = {}

    def reset_caches(self) -> None:
        self._chart_cache.clear()
        self._status_cache.clear()
        self._sealed_lex_cache.clear()
        self._scope_cache.clear()

    @staticmethod
    def _build_productions() -> dict[str, list[tuple[str, ...]]]:
        p: dict[str, list[tuple[str, ...]]] = {}

        def add(lhs: str, *alternatives: tuple[str, ...]) -> None:
            p.setdefault(lhs, []).extend(alternatives)

        def literal(value: str) -> str:
            return _terminal(value)

        def call(name: str, *args: str) -> tuple[str, ...]:
            rhs: list[str] = [literal(name), literal("(")]
            for index, arg in enumerate(args):
                if index: rhs.append(literal(","))
                rhs.append(arg)
            rhs.append(literal(")"))
            return tuple(rhs)

        add("START", (literal("CHALLENGE"), literal("("), "RULES", literal(")")))
        add("RULES", (), ("RULE", "MORE_RULES"))
        add("MORE_RULES", (), (literal(","), "RULE", "MORE_RULES"))

        for kind in ("FORBID", "ACHIEVE", "AT_END"):
            add("RULE", call(kind, "BOOL"))
        for kind in ("BEFORE", "WHEN"):
            add("RULE", call(kind, "BOOL", "BOOL"))
        add("RULE", (literal("SEQUENCE"), literal("("), "BOOL", literal(","), "BOOL", "MORE_BOOLS", literal(")")))
        add("MORE_BOOLS", (), (literal(","), "BOOL", "MORE_BOOLS"))
        add("RULE", call("WITHIN", "POSINT", "BOOL"))
        add("RULE", call("WITHIN_AFTER", "POSINT", "BOOL", "BOOL"))
        add("RULE", (literal("EACH_BLOCK"), literal("("), "POSINT", literal(","),
                     literal("ACHIEVE"), literal("("), "BOOL", literal(")"), literal(")")))

        add("TURN", (literal("T"),), call("PREVIOUS_TURN", "TURN", "PLAYER"))
        add("PLAYER", (literal("SELF"),), (literal("OPP"),), call("ACTOR", "TURN"))
        add("MAN", ("#VAR",), call("MAN", "TURN"))
        add("MTYPE", *((literal(name),) for name in ("PAWN", "KNIGHT", "BISHOP", "ROOK", "QUEEN", "KING")))
        add("MTYPE", call("TYPE", "MAN"), call("CAPTURED_TYPE", "TURN"))
        add("GROUP", *((literal(name),) for name in ("MINOR", "MAJOR", "PIECE", "ALL")))
        add("SQUARE", ("#SQUARE",), call("FROM", "TURN"), call("TO", "TURN"), call("SQUARE", "MAN"))
        add("FILE", *((literal(name),) for name in "ABCDEFGH"))
        add("FILE", call("FILE", "SQUARE"))
        add("COLOR", (literal("LIGHT"),), (literal("DARK"),), call("COLOR", "SQUARE"))
        add("COLLECTION", call("MANS", "PLAYER", "MTYPE_OR_GROUP"))
        add("MTYPE_OR_GROUP", ("MTYPE",), ("GROUP",))

        add("NUMBER", ("#NUMBER",))
        for name, args in {
            "TURN_NUMBER": ("TURN",), "PLAYER_TURN_NUMBER": ("TURN",), "RANK": ("SQUARE",),
            "DISTANCE": ("SQUARE", "SQUARE"), "DELTA_FILE": ("TURN",), "DELTA_RANK": ("TURN",),
            "ABS": ("NUMBER",), "ADD": ("NUMBER", "NUMBER"), "SUB": ("NUMBER", "NUMBER"),
            "MOD": ("NUMBER", "NONZERO_NUMBER"), "COUNT_MANS": ("PLAYER", "MTYPE_OR_GROUP"),
            "COUNT_EVENTS": ("BOOL",),
        }.items():
            add("NUMBER", call(name, *args))
        add("NONZERO_NUMBER", ("#NONZERO",), *[rhs for rhs in p["NUMBER"] if rhs != ("#NUMBER",)])
        add("POSINT", ("#POSINT",))

        for name in ("CAPTURE", "CHECK", "CASTLE", "CHECKMATE", "EN_PASSANT"):
            add("BOOL", call(name, "TURN"))
        for name in ("ATTACKED", "DEFENDED"):
            add("BOOL", call(name, "MAN"))
        add("BOOL", call("NOT", "BOOL"), call("EVER_OCCURRED", "BOOL"))
        add("BOOL", (literal("AND"), literal("("), "BOOL", literal(","), "BOOL", "MORE_BOOLS", literal(")")))
        add("BOOL", (literal("OR"), literal("("), "BOOL", literal(","), "BOOL", "MORE_BOOLS", literal(")")))
        for name in ("GT", "LT", "GTE", "LTE"):
            add("BOOL", call(name, "NUMBER", "NUMBER"))
        add("BOOL", call("IN", "MTYPE", "GROUP"))
        add("BOOL", call("DEFINED", "OPTIONAL"))
        add("OPTIONAL", call("PREVIOUS_TURN", "TURN", "PLAYER"), call("CAPTURED_TYPE", "TURN"))
        add("BOOL", call("EXISTS", "#BIND", "COLLECTION", "BOOL"), call("FORALL", "#BIND", "COLLECTION", "BOOL"))
        comparable = ("TURN", "PLAYER", "MAN", "MTYPE", "GROUP", "SQUARE", "FILE", "NUMBER", "BOOL", "COLOR", "COLLECTION")
        for name in ("EQ", "NEQ"):
            for value_type in comparable:
                add("BOOL", call(name, value_type, value_type))

        # Fail loudly if the authoritative registry gains an ordinary function
        # that this typed production builder did not account for.
        represented = {token[1:] for alternatives in p.values() for rhs in alternatives
                       for token in rhs if token.startswith("=") and token[1:] in FUNCTIONS}
        missing = set(FUNCTIONS) - represented
        if missing:
            raise RuntimeError(f"Constrained grammar is missing registered functions: {sorted(missing)}")
        return p

    def _lex(self, text: str) -> tuple[list[str], str | None, str | None]:
        # Trie siblings usually differ only in the last lexeme. A separator
        # seals everything before it, independently of subsequent characters.
        split = max(text.rfind(char) for char in "(), \t\n\r") + 1
        if split < 2:
            return self._lex_uncached(text)
        sealed = text[:split]
        tokens = self._sealed_lex_cache.get(sealed)
        if tokens is None:
            scanned, partial, kind = self._lex_uncached(sealed)
            if kind is not None or partial is not None:
                return self._lex_uncached(text)
            tokens = tuple(scanned)
            if len(self._sealed_lex_cache) >= self._CHART_CACHE_LIMIT:
                self._sealed_lex_cache.clear()
            self._sealed_lex_cache[sealed] = tokens
        suffix, partial, kind = self._lex_uncached(text[split:])
        return [*tokens, *suffix], partial, kind

    @staticmethod
    def _lex_uncached(text: str) -> tuple[list[str], str | None, str | None]:
        tokens: list[str] = []
        position = 0
        while position < len(text):
            if text[position].isspace():
                position += 1
                continue
            char = text[position]
            if char in "(),":
                tokens.append(char); position += 1; continue
            match = _IDENT.match(text, position)
            if match:
                value = match.group(0); position += len(value)
                if position == len(text): return tokens, value, "ident"
                tokens.append(value); continue
            match = _NUMBER.match(text, position)
            if match:
                value = match.group(0); position += len(value)
                if position == len(text): return tokens, value, "number"
                tokens.append(value); continue
            tail = text[position:]
            if _NUMBER_PREFIX.fullmatch(tail): return tokens, tail, "number"
            return tokens, tail, "bad"
        return tokens, None, None

    @staticmethod
    def _matches(symbol: str, token: str) -> bool:
        if symbol.startswith("="): return token == symbol[1:]
        if symbol == "#NUMBER": return bool(_NUMBER.fullmatch(token))
        if symbol == "#NONZERO": return bool(_NUMBER.fullmatch(token)) and float(token) != 0
        if symbol == "#POSINT": return token.isdigit() and int(token) >= 1
        if symbol == "#SQUARE": return bool(_SQUARE.fullmatch(token))
        if symbol in {"#VAR", "#BIND"}: return bool(_IDENT.fullmatch(token)) and token not in SYMBOL_TYPES and token not in FUNCTIONS
        return False

    @staticmethod
    def _variable_context(tokens: list[str]) -> tuple[bool, set[str]]:
        """Validate completed identifiers and return variables usable now."""
        known = set(SYMBOL_TYPES) | set(FUNCTIONS) | {
            "CHALLENGE", "FORBID", "ACHIEVE", "AT_END", "BEFORE", "SEQUENCE",
            "WHEN", "WITHIN", "WITHIN_AFTER", "EACH_BLOCK",
        }
        stack: list[dict] = []
        previous = ""
        for token in tokens:
            if token == "(":
                stack.append({"name": previous, "argument": 0, "binding": None})
            elif token == ",":
                if stack: stack[-1]["argument"] += 1
            elif token == ")":
                if stack: stack.pop()
            elif _IDENT.fullmatch(token) and not _SQUARE.fullmatch(token) and token not in known:
                current = stack[-1] if stack else None
                if current and current["name"] in {"EXISTS", "FORALL"} and current["argument"] == 0:
                    current["binding"] = token
                elif not any(frame["binding"] == token and frame["argument"] >= 2 for frame in stack):
                    return False, set()
            previous = token
        usable = {frame["binding"] for frame in stack if frame["binding"] and frame["argument"] >= 2}
        return True, usable

    def _scoped_variables(self, tokens: list[str]) -> tuple[bool, set[str]]:
        key = tuple(tokens)
        if key not in self._scope_cache:
            if len(self._scope_cache) >= self._CHART_CACHE_LIMIT:
                self._scope_cache.clear()
            self._scope_cache[key] = self._variable_context(tokens)
        return self._scope_cache[key]

    def _closure(self, states: set[_State], chart: list[set[_State]], index: int) -> set[_State]:
        agenda = list(states)
        predicted: set[str] = set()
        nullable: set[str] = set()

        def enqueue(candidate: _State) -> None:
            if candidate not in states:
                states.add(candidate)
                agenda.append(candidate)

        while agenda:
            state = agenda.pop()
            if state.dot < len(state.rhs):
                symbol = state.rhs[state.dot]
                if symbol in self.productions and symbol not in predicted:
                    predicted.add(symbol)
                    for rhs in self.productions[symbol]:
                        enqueue(_State(symbol, rhs, 0, index))
                # A waiting state can arrive after its nullable child completed.
                if symbol in nullable:
                    enqueue(_State(state.lhs, state.rhs, state.dot + 1, state.origin))
            else:
                if state.origin == index:
                    nullable.add(state.lhs)
                for parent in tuple(chart[state.origin]):
                    if parent.dot < len(parent.rhs) and parent.rhs[parent.dot] == state.lhs:
                        enqueue(_State(parent.lhs, parent.rhs, parent.dot + 1, parent.origin))
        return states

    def _chart(self, tokens: list[str]) -> list[set[_State]]:
        key = tuple(tokens)
        cached = self._chart_cache.get(key)
        if cached is not None:
            self._chart_cache.move_to_end(key)
            return cached
        if not tokens:
            chart: list[set[_State]] = [{_State("ROOT", ("START",), 0, 0)}]
            self._closure(chart[0], chart, 0)
        else:
            parent = self._chart(tokens[:-1])
            chart = parent.copy()
            index, token = len(tokens) - 1, tokens[-1]
            following: set[_State] = set()
            for state in chart[index]:
                if state.dot < len(state.rhs) and self._matches(state.rhs[state.dot], token):
                    following.add(_State(state.lhs, state.rhs, state.dot + 1, state.origin))
            chart.append(following)
            self._closure(chart[-1], chart, index + 1)
        self._chart_cache[key] = chart
        if len(self._chart_cache) > self._CHART_CACHE_LIMIT:
            self._chart_cache.popitem(last=False)
        return chart

    def _grammar_status(self, grammar: str) -> tuple[bool, bool]:
        # Added-token decoding inserts formatting spaces that serialization
        # drops. Charge canonical bytes at completion, not those spaces.
        if not grammar.isascii() or sum(map(len, grammar.split())) > self.max_grammar_bytes:
            return False, False
        tokens, partial, partial_kind = self._lex(grammar)
        if partial_kind == "bad": return False, False
        variables_valid, active_variables = self._scoped_variables(tokens)
        if not variables_valid: return False, False
        chart = self._chart(tokens)
        states = chart[-1]
        if not states: return False, False
        complete = any(state.lhs == "ROOT" and state.dot == 1 and state.origin == 0 for state in states)
        if partial is None:
            if complete:
                try:
                    canonical = challenge_text(validate_challenge(parse_challenge(grammar)))
                    complete = len(canonical.encode("ascii")) <= self.max_grammar_bytes
                except (TypeError, ValueError):
                    complete = False
            return True, complete
        for state in states:
            if state.dot >= len(state.rhs): continue
            expected = state.rhs[state.dot]
            if partial_kind == "ident":
                if expected.startswith("=") and expected[1:].startswith(partial): return True, False
                if expected == "#BIND" and _IDENT.fullmatch(partial): return True, False
                if expected == "#VAR" and any(value.startswith(partial) for value in active_variables): return True, False
                if expected == "#SQUARE" and re.fullmatch(r"[a-h](?:[1-8])?", partial): return True, False
            elif partial_kind == "number" and expected in {"#NUMBER", "#NONZERO", "#POSINT"}:
                return True, False
        # The final lexeme may already be a complete token with required
        # punctuation still to come.
        exact_chart = self._chart(tokens + [partial])
        exact_variables_valid, _ = self._scoped_variables(tokens + [partial])
        return bool(exact_chart[-1]) and exact_variables_valid, False

    def status(self, text: str) -> tuple[bool, bool]:
        cached = self._status_cache.get(text)
        if cached is not None: return cached
        result = self._status(text)
        if len(self._status_cache) >= self._STATUS_CACHE_LIMIT:
            self._status_cache.clear()
        self._status_cache[text] = result
        return result

    def _status(self, text: str) -> tuple[bool, bool]:
        leading = text.lstrip()
        if not leading:
            return True, False
        if leading.startswith("TRANSLATED"):
            return self._grammar_status(leading[len("TRANSLATED"):].lstrip())
        statuses = ("TRANSLATED", "AMBIGUOUS", "UNSUPPORTED")
        head = leading.split(None, 1)[0]
        if not any(status.startswith(head) for status in statuses): return False, False
        if head not in {"AMBIGUOUS", "UNSUPPORTED"}:
            # A partial status must continue immediately. Once whitespace
            # terminates it, no suffix can turn it into a valid status.
            return len(leading) == len(head), False
        if len(leading) == len(head): return True, False
        if not leading[len(head)].isspace(): return False, False
        return True, bool(leading[len(head):].strip())

    def validate_complete(self, text: str) -> str:
        valid, complete = self.status(text)
        if not valid or not complete: raise ValueError("Constrained output is not a complete valid translation")
        result = parse_model_output(text)
        return result.grammar if result.status == "translated" else result.reason

    def binder_extension_budget(self, prefix: str) -> int:
        """Bytes available for pure identifier extensions of a partial binder."""
        if not prefix.startswith("TRANSLATED") or not _BINDER_TAIL.search(prefix):
            return 0
        grammar = prefix[len("TRANSLATED"):].lstrip()
        if not grammar.isascii():
            return 0
        tokens, partial, kind = self._lex(grammar)
        if kind != "ident" or not _IDENT.fullmatch(partial) or not self._scoped_variables(tokens)[0]:
            return 0
        if not any(state.dot < len(state.rhs) and state.rhs[state.dot] == "#BIND"
                   for state in self._chart(tokens)[-1]):
            return 0
        return max(0, self.max_grammar_bytes - sum(map(len, grammar.split())))


class PrefixAllowedTokens:
    """SentencePiece-aware ``prefix_allowed_tokens_fn`` adapter."""

    def __init__(self, tokenizer, recognizer: GrammarPrefixRecognizer | None = None, *, block_special=False):
        if tokenizer.eos_token_id is None:
            raise ValueError("Constrained decoding requires a tokenizer EOS token")
        self.tokenizer = tokenizer
        self.recognizer = recognizer or GrammarPrefixRecognizer()
        self.eos_token_id = int(tokenizer.eos_token_id)
        self.ignored_ids = {value for value in (tokenizer.pad_token_id, getattr(tokenizer, "decoder_start_token_id", None))
                            if value is not None}
        self.blocked_ids = self.ignored_ids | {self.eos_token_id}
        if block_special:
            self.blocked_ids.update(tokenizer.all_special_ids)
        if tokenizer.unk_token_id is not None: self.blocked_ids.add(int(tokenizer.unk_token_id))
        self.fragments: dict[int, str] = {}
        for token_id in range(len(tokenizer)):
            if token_id in self.blocked_ids: continue
            piece = tokenizer.convert_ids_to_tokens(token_id)
            if not isinstance(piece, str): continue
            fragment = tokenizer.convert_tokens_to_string([piece])
            if piece.startswith("▁"): fragment = " " + fragment
            if fragment: self.fragments[token_id] = fragment
        if not self.fragments:
            raise ValueError("Tokenizer has no usable text tokens for constrained decoding")
        self._reason_tokens = list(self.fragments)
        self._reason_tokens_with_eos = [*self._reason_tokens, self.eos_token_id]
        self._reason_separator_tokens = [tid for tid, text in self.fragments.items() if text[0].isspace()]
        self._trie = _TokenTrieNode()
        for token_id, fragment in self.fragments.items():
            node = self._trie
            for char in fragment:
                node = node.children.setdefault(char, _TokenTrieNode())
            node.token_ids.append(token_id)
        self.last_prefix = ""
        self._cache: dict[str, list[int]] = {}

    def reset(self) -> None:
        """Bound per-generation prefix caches during long batch evaluations."""
        self.last_prefix = ""
        self.recognizer.reset_caches()

    def _text(self, ids: Iterable[int]) -> str:
        result = ""
        for token_id in ids:
            value = int(token_id)
            if value in self.ignored_ids: continue
            if value == self.eos_token_id: break
            result += self.fragments.get(value, "")
        return result.lstrip()

    def __call__(self, batch_id: int, input_ids) -> list[int]:
        del batch_id
        ids = input_ids.tolist() if hasattr(input_ids, "tolist") else list(input_ids)
        prefix = self._text(ids)
        self.last_prefix = prefix
        # Once a rejection status has a separator, its reason is free text.
        # Do not traverse or cache thousands of vocabulary paths per reason token.
        if _REJECTION_REASON.match(prefix):
            head, *reason = prefix.split(None, 1)
            if reason:
                allowed = self._reason_tokens_with_eos
            elif len(prefix) > len(head):
                allowed = self._reason_tokens
            else:
                allowed = self._reason_separator_tokens
            if not allowed:
                raise ConstrainedDecodingError("No valid next tokenizer tokens for rejection reason", prefix)
            return allowed
        cached = self._cache.get(prefix)
        if cached is not None: return cached
        valid, complete = self.recognizer.status(prefix)
        if not valid: raise ConstrainedDecodingError("Tokenizer produced an invalid constrained prefix", prefix)
        allowed: list[int] = []
        binder_budget = self.recognizer.binder_extension_budget(prefix)
        stack = [(self._trie, "", bool(binder_budget))]
        while stack:
            node, suffix, pure_binder = stack.pop()
            if node.token_ids: allowed.extend(node.token_ids)
            for char, child in node.children.items():
                candidate = suffix + char
                extends_binder = pure_binder and char in _IDENT_CONTINUATION and len(candidate) <= binder_budget
                if extends_binder or self.recognizer.status(prefix + candidate)[0]:
                    stack.append((child, candidate, extends_binder))
        if complete: allowed.append(self.eos_token_id)
        if not allowed:
            raise ConstrainedDecodingError("No valid next tokenizer tokens for grammar prefix", prefix)
        if len(self._cache) >= 256:
            self._cache.pop(next(iter(self._cache)))
        self._cache[prefix] = allowed
        return allowed


class GreedyGrammarLogitsMask:
    """Single-prompt greedy mask with reusable GPU masks for free-text reasons."""

    def __init__(self, constraint, torch, *, prompt_width=0):
        self.constraint = constraint
        self.torch = torch
        self.prompt_width = prompt_width
        self._reason_masks = {}

    def __call__(self, input_ids, scores):
        if input_ids.shape[0] != 1 or scores.shape[0] != 1:
            raise ValueError("Greedy grammar mask requires one prompt and one beam")
        self.completion_length = input_ids.shape[1] - self.prompt_width
        allowed = self.constraint(0, input_ids[0, self.prompt_width:])
        broad = (allowed is self.constraint._reason_tokens
                 or allowed is self.constraint._reason_tokens_with_eos)
        key = (len(allowed), scores.device, scores.dtype, scores.shape[-1])
        mask = self._reason_masks.get(key) if broad else None
        if mask is None:
            mask = self.torch.full_like(scores, float("-inf"))
            indices = self.torch.tensor(allowed, device=scores.device, dtype=self.torch.long)
            mask.index_fill_(1, indices, 0)
            if broad:
                self._reason_masks[key] = mask
        masked = scores + mask
        # Match the stock prefix processor's fallback when every allowed
        # logit is already -inf.
        return self.torch.where(masked.amax(dim=-1, keepdim=True).isneginf(), mask, masked)


class BeamGrammarLogitsMask:
    """Mask each current prefix independently, including reordered beam rows."""

    def __init__(self, constraint, torch):
        self.constraint = constraint
        self.torch = torch

    def __call__(self, input_ids, scores):
        # One host transfer per step. Transformers may pass right-padded rows
        # from its preallocated beam buffer.
        prefixes = input_ids.tolist()
        masked = self.torch.full_like(scores, float("-inf"))
        for index, prefix in enumerate(prefixes):
            if self.constraint.eos_token_id in prefix:
                # A completed row has no valid semantic continuation. Keep
                # its padding inert when a backend still presents that row.
                allowed = [self.constraint.eos_token_id]
            else:
                try:
                    allowed = self.constraint(0, prefix)
                except ConstrainedDecodingError:
                    # A dead branch must not abort other live branches.
                    continue
            indices = self.torch.as_tensor(allowed, dtype=self.torch.long, device=scores.device)
            masked[index, indices] = scores[index, indices]
        return masked
