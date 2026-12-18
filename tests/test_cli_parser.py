"""Tests for the command-line parser (src/cli/parser.py): option names and defaults."""

import pytest

from cli.parser import build_parser


def _parse(*argv: str):
    return build_parser().parse_args(["-C", "--input-file", "text.txt", *argv])


def test_chunk_size_default():
    assert _parse().window_size == 512


@pytest.mark.parametrize("flag", ["--chunk-size", "--windows-size", "-w"])
def test_chunk_size_aliases(flag):
    assert _parse(flag, "1024").window_size == 1024


def test_default_model_and_tokenizer():
    args = _parse()
    assert args.model_name == "meta-llama/Llama-3.2-1B"
    assert args.tokenizer_name == "meta-llama/Llama-3.2-1B"


def test_tokenizer_follows_model():
    assert _parse("--model-name", "gpt2").tokenizer_name == "gpt2"


def test_explicit_tokenizer_is_kept():
    args = _parse("--model-name", "my-model", "--tokenizer-name", "my-tokenizer")
    assert args.model_name == "my-model"
    assert args.tokenizer_name == "my-tokenizer"


def test_default_paths():
    args = _parse()
    assert args.output_dir == "./outputs"
    assert args.save_results_base_dir == "./results"
    assert args.stats_dir == "./results/stats"


def test_mode_is_required():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--input-file", "text.txt"])


def test_compress_and_decompress_are_exclusive():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["-C", "-D", "--input-file", "text.txt"])
