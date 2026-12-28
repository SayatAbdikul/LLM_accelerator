"""Tests for Stage 3 tiny fixture metadata tooling."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "train_tiny_fixture.py"
TRACKED_METADATA = [
    Path(__file__).resolve().parent / "fixtures" / "generated" / name
    for name in ("nanogpt_shakespeare_char_d128_l2.pt.json",
                 "nanogpt_shakespeare_char_d128_l2_trained.pt.json",
                 "nanogpt_shakespeare_char_d384_l6.pt.json",
                 "gpt2_converted_nanogpt.pt.json")
]
OLD_TIME = (1_000_000_000, 1_000_000_000)  # fixed mtime: any write would move it


def _load_tool():
    spec = importlib.util.spec_from_file_location("train_tiny_fixture", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tracked_state():
    return {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in TRACKED_METADATA}


def test_fixture_metadata_roundtrip_and_checksum(tmp_path):
    torch = pytest.importorskip("torch")
    tool = _load_tool()
    checkpoint = tmp_path / "nanogpt_shakespeare_char_d128_l2.pt"
    metadata_path = checkpoint.with_suffix(checkpoint.suffix + ".json")

    metadata = tool.write_fixture(checkpoint, metadata_path)
    loaded = tool.validate_fixture_metadata(checkpoint, metadata_path)

    assert loaded == metadata
    assert loaded["provenance"] == {
        "payload_sha256": tool.payload_sha256(torch.load(checkpoint, map_location="cpu"))}
    # Portable content only: nothing that differs between machines is stored.
    assert loaded["schema_version"] == 2
    assert "checkpoint_sha256" not in loaded
    assert loaded["checkpoint_path"] == tool.portable_checkpoint_path(checkpoint)
    assert not Path(loaded["checkpoint_path"]).is_absolute() and "\\" not in loaded["checkpoint_path"]
    assert str(tmp_path) not in metadata_path.read_text(encoding="utf-8")
    assert metadata_path.read_bytes() == tool.render_metadata(metadata).encode("utf-8")
    assert loaded["seed"] == 1337
    assert loaded["tokenizer"]["kind"] == "character"
    assert "alphabet" in loaded["tokenizer"]
    assert "calibration_bytes" in loaded["ranges"]
    assert "evaluation_bytes" in loaded["ranges"]
    assert loaded["source_snapshot"]
    assert loaded["stage3e_logits_smoke_ready"] is True
    assert loaded["stage3f_full_graph_smoke_ready"] is True
    assert loaded["stage3c_e2e_ready"] is True


def test_checkpoint_path_is_repo_relative_posix_inside_the_checkout():
    tool = _load_tool()
    assert (tool.portable_checkpoint_path(tool.DEFAULT_FIXTURE)
            == "software/tests/fixtures/generated/nanogpt_shakespeare_char_d128_l2.pt")
    assert tool.portable_checkpoint_path(tool.REPO_ROOT / "a" / ".." / "b" / "c.pt") == "b/c.pt"
    outside = Path(tool.REPO_ROOT.anchor) / "not-the-checkout" / "elsewhere.pt"
    assert tool.portable_checkpoint_path(outside) == "elsewhere.pt"


def test_default_seed_keeps_the_pinned_payload_and_other_seeds_change_it():
    tool = _load_tool()
    default = tool.payload_sha256(tool._make_checkpoint_payload())
    assert tool.payload_sha256(tool._make_checkpoint_payload(seed=1337)) == default
    reseeded = tool._make_checkpoint_payload(seed=7, weight_scale=0.02)
    assert reseeded["seed"] == 7
    assert (tool.payload_sha256(reseeded)
            != tool.payload_sha256(tool._make_checkpoint_payload(weight_scale=0.02)))
    with pytest.raises(TypeError):
        tool._make_checkpoint_payload(7)  # keyword-only


def test_payload_identity_survives_serialization_but_detects_tensor_changes(tmp_path):
    torch = pytest.importorskip("torch")
    tool = _load_tool()
    payload = tool._make_checkpoint_payload()
    identity = tool.payload_sha256(payload)
    for name in ("a.pt", "different_filename.pt"):
        checkpoint = tmp_path / name
        torch.save(payload, checkpoint)
        assert tool.payload_sha256(torch.load(checkpoint, map_location="cpu")) == identity
    tensor = next(iter(payload["state_dict"].values()))
    tensor.view(-1)[0] += 1
    assert tool.payload_sha256(payload) != identity


def test_portable_pin_ignores_serialization_and_is_strict_on_content(tmp_path):
    torch = pytest.importorskip("torch")
    tool = _load_tool()
    checkpoint = tmp_path / "fixture.pt"
    metadata = checkpoint.with_suffix(".pt.json")
    tool.write_fixture(checkpoint, metadata)
    payload = torch.load(checkpoint, map_location="cpu")

    # The same content in a different torch.save file (the archive embeds the
    # file stem) is the situation on another machine: it must still validate.
    resaved = tmp_path / "resaved_elsewhere.pt"
    torch.save(payload, resaved)
    assert tool.sha256_file(resaved) != tool.sha256_file(checkpoint)
    tool.validate_fixture_metadata(resaved, metadata)
    # Bytes after the archive do not change the payload, so the content pin
    # accepts them. Manifests that need byte identity hash the file itself.
    resaved.write_bytes(resaved.read_bytes() + b"trailing bytes")
    tool.validate_fixture_metadata(resaved, metadata)

    intact = checkpoint.read_bytes()
    flipped = bytearray(intact)
    flipped[len(flipped) // 2] ^= 0xFF  # inside the tensor storage
    checkpoint.write_bytes(bytes(flipped))
    with pytest.raises(ValueError, match="payload SHA-256 mismatch"):
        tool.validate_fixture_metadata(checkpoint, metadata)
    checkpoint.write_bytes(intact[: len(intact) // 2])
    with pytest.raises(ValueError, match="cannot be loaded"):
        tool.validate_fixture_metadata(checkpoint, metadata)

    payload["seed"] = 1  # the non-tensor config is part of the pin too
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="payload SHA-256 mismatch") as mismatch:
        tool.validate_fixture_metadata(checkpoint, metadata)
    # Actionable: both hashes, the runtime, and what to do next.
    message = str(mismatch.value)
    assert json.loads(metadata.read_text())["provenance"]["payload_sha256"] in message
    assert tool.payload_sha256(payload) in message
    assert f"torch {torch.__version__}" in message and "Regenerate" in message


def test_file_hash_record_remains_byte_strict(tmp_path):
    """A record of one exact file (trained weights, GPT-2 conversion) keeps the
    strict byte checksum; metadata without any pin is rejected."""
    tool = _load_tool()
    checkpoint = tmp_path / "fixture.pt"
    metadata_path = checkpoint.with_suffix(".pt.json")
    record = tool.write_fixture(checkpoint, metadata_path)
    del record["provenance"]
    metadata_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="pins neither"):
        tool.validate_fixture_metadata(checkpoint, metadata_path)

    record["checkpoint_sha256"] = tool.sha256_file(checkpoint)
    metadata_path.write_text(json.dumps(record), encoding="utf-8")
    tool.validate_fixture_metadata(checkpoint, metadata_path)
    assert tool.verify_checkpoint_pin(checkpoint, record) == "checkpoint_sha256"
    checkpoint.write_bytes(checkpoint.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="file SHA-256 mismatch"):
        tool.validate_fixture_metadata(checkpoint, metadata_path)


def test_existing_metadata_is_never_rewritten_implicitly(tmp_path):
    tool = _load_tool()
    checkpoint = tmp_path / "fixture.pt"
    metadata_path = checkpoint.with_suffix(".pt.json")
    tool.write_fixture(checkpoint, metadata_path)
    pinned = metadata_path.read_bytes()

    # Regenerating the same payload leaves the metadata file alone entirely.
    os.utime(metadata_path, OLD_TIME)
    tool.write_fixture(checkpoint, metadata_path)
    assert metadata_path.read_bytes() == pinned
    assert metadata_path.stat().st_mtime == OLD_TIME[1]

    # A pin this generation does not reproduce is an error, not a new pin; and
    # nothing is written, neither metadata nor checkpoint.
    other = json.loads(pinned)
    other["provenance"]["payload_sha256"] = "0" * 64
    metadata_path.write_text(json.dumps(other), encoding="utf-8")
    foreign = metadata_path.read_bytes()
    os.utime(metadata_path, OLD_TIME)
    os.utime(checkpoint, OLD_TIME)
    with pytest.raises(ValueError, match="refusing to overwrite.*did not reproduce") as refused:
        tool.write_fixture(checkpoint, metadata_path)
    assert "0" * 64 in str(refused.value) and "--repin" in str(refused.value)
    assert metadata_path.read_bytes() == foreign
    assert metadata_path.stat().st_mtime == checkpoint.stat().st_mtime == OLD_TIME[1]

    # Same pin, other fields different (generator format drift): also explicit.
    drifted = json.loads(pinned)
    drifted["schema_version"] = 1
    metadata_path.write_text(json.dumps(drifted), encoding="utf-8")
    with pytest.raises(ValueError, match="refusing to overwrite.*other fields differ"):
        tool.write_fixture(checkpoint, metadata_path)

    tool.write_fixture(checkpoint, metadata_path, repin=True)
    assert metadata_path.read_bytes() == pinned
    tool.validate_fixture_metadata(checkpoint, metadata_path)


def test_trained_generation_does_not_replace_an_unpinned_record(tmp_path, monkeypatch):
    """The tracked trained metadata is the author's record of weights that no
    other machine reproduces; a new training run must not overwrite it."""
    tool = _load_tool()
    record = tmp_path / "record.pt.json"
    record.write_bytes(tool.DEFAULT_TRAINED_D128_METADATA.read_bytes())
    os.utime(record, OLD_TIME)
    checkpoint = tmp_path / "trained.pt"

    def no_training(**kwargs):
        raise AssertionError("the refusal must come before the training run")

    monkeypatch.setattr(tool, "_train_d128_payload", no_training)
    with pytest.raises(ValueError, match="refusing to overwrite.*no portable payload pin"):
        tool.write_trained_d128_fixture(checkpoint, record, steps=2, batch_size=2, train_seq_len=16)
    assert record.read_bytes() == tool.DEFAULT_TRAINED_D128_METADATA.read_bytes()
    assert record.stat().st_mtime == OLD_TIME[1]
    assert not checkpoint.exists()


@pytest.mark.parametrize("flags,writer,default_output", [
    ([], "write_fixture", "DEFAULT_FIXTURE"),
    (["--stage4-d384"], "write_stage4_fixture", "DEFAULT_STAGE4_FIXTURE"),
    (["--trained-d128"], "write_trained_d128_fixture", "DEFAULT_TRAINED_D128_FIXTURE"),
])
def test_cli_default_checkpoint_follows_the_selected_fixture(tmp_path, monkeypatch, capsys,
                                                            flags, writer, default_output):
    """`--metadata` alone must not send a d384 or trained payload to the d128
    fixture's path, and `--repin` reaches the writer only when it is given."""
    tool = _load_tool()
    calls = []

    def fake_writer(checkpoint_path, metadata_path, **kwargs):
        calls.append((checkpoint_path, metadata_path, kwargs.get("repin")))
        return {"provenance": {"payload_sha256": "f" * 64}}

    for name in ("write_fixture", "write_stage4_fixture", "write_trained_d128_fixture"):
        monkeypatch.setattr(tool, name, fake_writer if name == writer else None)
    monkeypatch.setattr(tool, "sha256_file", lambda path: "e" * 64)
    elsewhere = tmp_path / "elsewhere.json"
    default = getattr(tool, default_output)

    assert tool.main(flags) == 0
    assert tool.main(flags + ["--metadata", str(elsewhere)]) == 0
    assert tool.main(flags + ["--output", str(tmp_path / "x.pt"), "--repin"]) == 0
    assert calls == [
        (default, default.with_suffix(".pt.json"), False),
        (default, elsewhere, False),
        (tmp_path / "x.pt", tmp_path / "x.pt.json", True),
    ]
    assert "payload_sha256: " + "f" * 64 in capsys.readouterr().out


def test_default_fixture_skip_message_when_absent():
    tool = _load_tool()
    if tool.DEFAULT_FIXTURE.exists():
        tool.validate_fixture_metadata(tool.DEFAULT_FIXTURE, tool.DEFAULT_METADATA)
        return

    with pytest.raises(FileNotFoundError):
        tool.validate_fixture_metadata(tool.DEFAULT_FIXTURE, tool.DEFAULT_METADATA)


def test_trained_d128_fixture_cli_smoke_and_validation(tmp_path):
    torch = pytest.importorskip("torch")
    tool = _load_tool()
    checkpoint = tmp_path / "nanogpt_shakespeare_char_d128_l2_trained.pt"
    metadata = checkpoint.with_suffix(checkpoint.suffix + ".json")
    tracked_before = _tracked_state()
    default_checkpoints = [tool.DEFAULT_FIXTURE, tool.DEFAULT_STAGE4_FIXTURE,
                           tool.DEFAULT_TRAINED_D128_FIXTURE]
    checkpoints_before = [p.stat().st_mtime_ns if p.exists() else None for p in default_checkpoints]

    subprocess.run(
        [
            sys.executable,
            str(TOOL_PATH),
            "--trained-d128",
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--train-seq-len",
            "16",
            "--output",
            str(checkpoint),
            "--metadata",
            str(metadata),
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    # Generating into a non-default path touches nothing in the repository:
    # not the tracked metadata (the author's trained record included), and
    # not any default checkpoint.
    assert _tracked_state() == tracked_before
    assert [p.stat().st_mtime_ns if p.exists() else None
            for p in default_checkpoints] == checkpoints_before

    loaded = tool.validate_trained_fixture_metadata(checkpoint, metadata)
    assert loaded["real_trained_d128_ready"] is True
    assert loaded["provenance"]["payload_sha256"] and "checkpoint_sha256" not in loaded
    assert loaded["training"]["steps"] == 2
    assert loaded["learning_rate"] == loaded["training"]["learning_rate"]
    assert "initial_train_loss" in loaded
    assert "final_train_loss" in loaded
    assert "training_quality" in loaded
    payload = torch.load(checkpoint, map_location="cpu")
    tool.validate_trained_payload(payload)


def test_trained_validation_rejects_missing_ready_flag(tmp_path):
    tool = _load_tool()
    checkpoint = tmp_path / "nanogpt_shakespeare_char_d128_l2_trained.pt"
    metadata_path = checkpoint.with_suffix(checkpoint.suffix + ".json")
    tool.write_fixture(checkpoint, metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.pop("real_trained_d128_ready", None)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="real_trained_d128_ready"):
        tool.validate_trained_fixture_metadata(checkpoint, metadata_path)


def test_trained_validation_rejects_all_zero_transformer_weights(tmp_path):
    torch = pytest.importorskip("torch")
    tool = _load_tool()
    checkpoint = tmp_path / "nanogpt_shakespeare_char_d128_l2_trained.pt"
    metadata_path = checkpoint.with_suffix(checkpoint.suffix + ".json")
    tool.write_fixture(checkpoint, metadata_path)
    payload = torch.load(checkpoint, map_location="cpu")

    with pytest.raises(ValueError, match="not dense enough"):
        tool.validate_trained_payload(payload, require_quality=False)


def test_trained_quality_validation_rejects_unimproved_training():
    tool = _load_tool()
    payload = tool._train_d128_payload(steps=0, batch_size=2, train_seq_len=16)
    payload["training"]["steps"] = 600
    payload["training"]["final_train_loss"] = payload["training"]["initial_train_loss"]
    payload["training"]["train_loss"] = payload["training"]["initial_train_loss"]

    with pytest.raises(ValueError, match="loss did not improve"):
        tool.validate_trained_payload(payload, require_quality=True)
