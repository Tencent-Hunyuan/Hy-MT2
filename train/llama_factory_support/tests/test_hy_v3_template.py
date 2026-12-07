"""Check that the hy_v3 LLaMA-Factory template matches chat_template.jinja.

Run with:  python -m pytest train/llama_factory_support/tests

Set HY_V3_TOKENIZER_DIR to a Hy-MT2-30B-A3B checkpoint (only the tokenizer
files and chat_template.jinja are needed) to also compare against the
official template via apply_chat_template(is_training=True).
"""

import os
import sys

import pytest

pytest.importorskip("llamafactory")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hy_v3_template  # noqa: E402,F401  (registers "hy_v3")
from llamafactory.data.template import get_template_and_fix_tokenizer  # noqa: E402
from llamafactory.hparams import DataArguments  # noqa: E402

BOS = "<｜hy_begin▁of▁sentence｜>"
EOS = "<eos:6124c78e>"
MARKER = "<｜reasoning_mode｜>reasoning_effort:no_think"
USER = "<｜hy_User｜>"
ASSISTANT = "<｜hy_Assistant｜>"
SPECIALS = [BOS, EOS, "<｜reasoning_mode｜>", USER, ASSISTANT, "<think>", "</think>", "<｜hy_▁pad▁｜>"]

TURN = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "bonjour"}]
TWO_TURNS = [
    {"role": "user", "content": "a"},
    {"role": "assistant", "content": "b"},
    {"role": "user", "content": "c"},
    {"role": "assistant", "content": "d"},
]


def _tiny_tokenizer():
    """Character-level tokenizer with the Hy special tokens; no download needed."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast

    chars = sorted(set("".join(SPECIALS)) | set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,:_-"))
    vocab = {"[UNK]": 0, **{c: i + 1 for i, c in enumerate(chars)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tok.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token=BOS, eos_token=EOS, pad_token="<｜hy_▁pad▁｜>")
    fast.add_special_tokens({"additional_special_tokens": SPECIALS})
    return fast


def _render(tokenizer, messages, system):
    template = get_template_and_fix_tokenizer(tokenizer, DataArguments(template="hy_v3"))
    pairs = template.encode_multiturn(tokenizer, messages, system=system)
    return [i for prompt, response in pairs for i in prompt + response]


def _expected(system, messages):
    """Format of chat_template.jinja with is_training=true, no tools."""
    out = BOS + (system or "") + MARKER
    for m in messages:
        if m["role"] == "user":
            out += USER + m["content"]
        else:
            out += ASSISTANT + "<think></think>" + m["content"] + EOS
    return out


@pytest.mark.parametrize(
    "system,messages",
    [(None, TURN), ("You are a translator.", TURN), ("Keep it short.", TWO_TURNS)],
    ids=["no-system", "system", "system-two-turns"],
)
def test_hy_v3_matches_official_format(system, messages):
    tokenizer = _tiny_tokenizer()
    ids = _render(tokenizer, messages, system)
    assert tokenizer.decode(ids) == _expected(system, messages)


def test_hy_v3_does_not_add_tokens():
    tokenizer = _tiny_tokenizer()
    size = len(tokenizer)
    get_template_and_fix_tokenizer(tokenizer, DataArguments(template="hy_v3"))
    assert len(tokenizer) == size


@pytest.mark.skipif(not os.environ.get("HY_V3_TOKENIZER_DIR"), reason="HY_V3_TOKENIZER_DIR not set")
@pytest.mark.parametrize(
    "system,messages",
    [(None, TURN), ("You are a translator.", TURN), ("Keep it short.", TWO_TURNS)],
    ids=["no-system", "system", "system-two-turns"],
)
def test_hy_v3_matches_chat_template_jinja(system, messages):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(os.environ["HY_V3_TOKENIZER_DIR"])
    ids = _render(tokenizer, messages, system)
    full = ([{"role": "system", "content": system}] if system else []) + messages
    ref = tokenizer.apply_chat_template(full, tokenize=True, is_training=True, return_dict=True)["input_ids"]
    assert ids == list(ref)
