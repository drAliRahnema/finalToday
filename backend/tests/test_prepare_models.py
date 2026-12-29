"""Exercise the CLI without contacting the Hub or writing to the shared cache."""

from __future__ import annotations

import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from huggingface_hub.utils import filter_repo_objects

import prepare_models as cli

HOME = Path("/mock/hf-home")
SECRET = "not-a-real-credential"
REVISION = "a" * 40


def _file(name: str, size: int | None, *, cached: bool = False) -> SimpleNamespace:
    return SimpleNamespace(filename=name, file_size=size, will_download=not cached,
                           is_cached=cached, commit_hash=REVISION)


def _files() -> list[SimpleNamespace]:
    return [_file("config.json", 100, cached=True), _file("tokenizer.json", 10),
            _file("model.safetensors", 1024)]


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    forbidden = Mock(side_effect=pytest.fail.Exception("Unexpected network access or login"))
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(cli.huggingface_hub, "login", forbidden)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", SECRET)
    monkeypatch.setattr(cli.registry, "MODEL_SPECS", {"test/A": {}, "test/B": {}})
    monkeypatch.setattr(cli, "get_settings", lambda: SimpleNamespace(hf_home=HOME))


@pytest.fixture
def resolve(monkeypatch: pytest.MonkeyPatch) -> Mock:
    resolver = Mock(side_effect=FileNotFoundError)
    monkeypatch.setattr(cli, "resolve_model_dir", resolver)
    return resolver


@pytest.fixture
def snapshot(monkeypatch: pytest.MonkeyPatch) -> Mock:
    download = Mock(return_value=_files())
    monkeypatch.setattr(cli.huggingface_hub, "snapshot_download", download)
    return download


def test_default_uses_live_registry_and_local_resolver_only(
    resolve: Mock, snapshot: Mock, capsys: pytest.CaptureFixture[str],
) -> None:
    cli.registry.MODEL_SPECS["new/C"] = {}
    resolve.side_effect = [HOME, FileNotFoundError(), KeyError("weight_map")]
    assert cli.main([]) == 0
    assert resolve.call_args_list == [call("test/A"), call("test/B"), call("new/C")]
    out = capsys.readouterr().out
    assert "test/A: local" in out and "test/B: missing" in out and "new/C: missing" in out
    snapshot.assert_not_called()


@pytest.mark.parametrize("args", [["--all"], ["--models", "test/A"], ["--list", "--all"],
                                  ["--download", "--all"]])
def test_skip_local_models(args: list[str], resolve: Mock, snapshot: Mock) -> None:
    resolve.side_effect = None
    resolve.return_value = HOME
    assert cli.main(args) == 0
    snapshot.assert_not_called()


@pytest.mark.parametrize("args", [
    ["--download"], ["--dry-run"], ["--download", "--models"],
    ["--models", "test/A", "--all", "--download"], ["--download", "--models", "test/A", SECRET],
    ["--download", "--all", "--dry-run"], ["--down", "--all"], ["--token", SECRET],
])
def test_invalid_arguments_fail_before_io(args: list[str], resolve: Mock, snapshot: Mock,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert SECRET not in output.out + output.err
    resolve.assert_not_called()
    snapshot.assert_not_called()


def test_preview_only_counts_uncached_bytes(resolve: Mock, snapshot: Mock,
                                           capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--dry-run", "--models", "test/B,test/B", "test/B"]) == 0
    resolve.assert_called_once_with("test/B")
    snapshot.assert_called_once_with(repo_id="test/B", cache_dir=HOME / "hub", token=False,
                                     allow_patterns=cli.ALLOW_PATTERNS, dry_run=True)
    assert "1034 bytes" in capsys.readouterr().out


def test_download_preflights_every_missing_model_before_transfer(
    monkeypatch: pytest.MonkeyPatch, resolve: Mock, snapshot: Mock, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("HF_TOKEN", SECRET)
    cli.registry.MODEL_SPECS["new/C"] = {}
    resolve.side_effect = [HOME, FileNotFoundError(), ValueError(), HOME, HOME]
    shards = [_file("config.json", 20), _file("tokenizer.model", 30),
              _file("model.safetensors.index.json", 40),
              _file("model.safetensors-00001-of-00001.safetensors", 1000)]
    snapshot.side_effect = [_files(), shards, str(HOME), str(HOME)]
    assert cli.main(["--download", "--all"]) == 0
    assert resolve.call_args_list == [call("test/A"), call("test/B"), call("new/C"),
                                      call("test/B"), call("new/C")]
    common = dict(cache_dir=HOME / "hub", token=SECRET, allow_patterns=cli.ALLOW_PATTERNS)
    assert snapshot.call_args_list == [
        call(repo_id="test/B", dry_run=True, **common), call(repo_id="new/C", dry_run=True, **common),
        call(repo_id="test/B", revision=REVISION, dry_run=False, **common),
        call(repo_id="new/C", revision=REVISION, dry_run=False, **common),
    ]
    output = capsys.readouterr()
    assert "Planned total: 2124 bytes" in output.out
    assert SECRET not in output.out + output.err


def test_only_root_inference_files_match_hub_patterns() -> None:
    allowed = ["model.safetensors", "model.safetensors.index.json", "model-00001-of-00002.safetensors",
               "model.safetensors-00001-of-00001.safetensors", "config.json", "generation_config.json",
               "tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json",
               "added_tokens.json", "vocab.json", "merges.txt", "chat_template.jinja"]
    denied = ["optimizer.safetensors", "adapter_model.safetensors", "model-training.safetensors",
              "checkpoint-1/model.safetensors", "assistant/model-00001-of-00002.safetensors",
              "pytorch_model.bin", "weights.gguf", "training_args.bin", "trainer_state.json",
              "configuration.py", "tokenizer.py", "tokenizer_config.py", "train.sh", "README.md"]
    assert list(filter_repo_objects(allowed + denied, allow_patterns=cli.ALLOW_PATTERNS)) == allowed


@pytest.mark.parametrize("result", [
    [], _files()[:-1], _files()[1:], [_files()[0], _files()[2]],
    _files() + [_file("model.safetensors.index.json", 5)],
    _files()[:-1] + [_file("model.safetensors", None)],
    TypeError(SECRET), RuntimeError(SECRET),
])
def test_preflight_fails_closed(result: object, resolve: Mock, snapshot: Mock,
                                capsys: pytest.CaptureFixture[str]) -> None:
    snapshot.side_effect = [result]
    assert cli.main(["--download", "--models", "test/A"]) == 1
    resolve.assert_called_once_with("test/A")
    assert snapshot.call_count == 1 and snapshot.call_args.kwargs["dry_run"] is True
    output = capsys.readouterr()
    assert "preflight failed" in output.err and SECRET not in output.out + output.err


def test_download_error_and_failed_local_verification(resolve: Mock, snapshot: Mock,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    snapshot.side_effect = [_files(), _files(), OSError(SECRET), str(HOME)]
    assert cli.main(["--download", "--all"]) == 1
    assert resolve.call_args_list == [call("test/A"), call("test/B"), call("test/B")]
    output = capsys.readouterr()
    assert "test/A: download failed" in output.err
    assert "test/B: downloaded but not resolved locally" in output.err
    assert SECRET not in output.out + output.err