"""Tests for software/tools/mutation_probe.py (no Verilator needed).

Two halves:

* the mutation TABLE is checked against the current sources and the current
  rtl/verilator Makefile, so an entry cannot silently rot: a pattern that no
  longer applies, or a gate that is not a make target, fails here instead of
  being discovered (or worse, misreported) in a long CI run;
* the ENGINE is driven end to end on a miniature fake repository whose "RTL"
  is a text file and whose "benches" are cp/grep recipes.  It needs only
  make and a POSIX shell, and pins the verdicts and the exit-status contract
  (0 caught, 1 survived, 2 infrastructure).
"""
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "software" / "tools" / "mutation_probe.py"

# The 15 bugs of the 2026-12-28 hand audit; the tool exists to keep them killed.
AUDIT_NAMES = {
    "pe_zeroext", "mul_tie", "mul_ovf", "f16to32_sub", "f32to16_tie", "quant_tie",
    "i32_trunc", "dma_ovf", "sram_coll", "fetch_inval", "softmax_row", "ln_eps",
    "exp_shared", "sync_sfu", "gelu_shared",
}


def _load_tool():
    spec = importlib.util.spec_from_file_location("mutation_probe", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mp = _load_tool()
MUTATION_IDS = [m.name for m in mp.MUTATIONS]


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------
def test_names_are_unique_and_safe_for_a_ci_matrix():
    names = [m.name for m in mp.MUTATIONS]
    assert len(names) == len(set(names))
    for name in names:
        assert name.isascii() and name.replace("_", "").isalnum(), name
    mp.validate_table(mp.MUTATIONS)


def test_table_keeps_the_audit_mutations_and_adds_new_ones():
    by_origin = {}
    for m in mp.MUTATIONS:
        by_origin.setdefault(m.origin, set()).add(m.name)
    assert set(by_origin) == {"audit", "new"}
    assert by_origin["audit"] == AUDIT_NAMES
    assert len(by_origin["new"]) >= 5


@pytest.mark.parametrize("mutation", mp.MUTATIONS, ids=MUTATION_IDS)
def test_entry_is_well_formed(mutation):
    assert mutation.description.strip() and "\n" not in mutation.description
    assert mutation.gates and len(set(mutation.gates)) == len(mutation.gates)
    assert all(g and g == g.strip() and " " not in g for g in mutation.gates)
    assert mutation.edits
    for edit in mutation.edits:
        assert edit.old and edit.new != edit.old
        assert edit.file.startswith("rtl/common/src/"), "mutations model RTL bugs"
        assert edit.file.endswith((".sv", ".svh"))
        assert (REPO_ROOT / edit.file).is_file(), f"{edit.file} does not exist"


@pytest.mark.parametrize("mutation", mp.MUTATIONS, ids=MUTATION_IDS)
def test_old_text_occurs_exactly_once_in_current_sources(mutation):
    # Independent of the tool's own check on purpose.  (A file is edited at
    # most once per entry, so counting in the unmodified file is exact.)
    assert len({e.file for e in mutation.edits}) == len(mutation.edits)
    for edit in mutation.edits:
        text = (REPO_ROOT / edit.file).read_bytes()
        count = text.count(edit.old.encode("utf-8"))
        assert count == 1, f"{mutation.name}: {edit.file}: `old` occurs {count} times, expected exactly 1"
    # ...and the tool agrees (raises PatternError otherwise).
    originals, mutated = mp.mutated_contents(REPO_ROOT, mutation)
    assert set(originals) == set(mutated) == set(mutation.files)
    assert all(originals[f] != mutated[f] for f in originals)


@pytest.mark.parametrize("mutation", mp.MUTATIONS, ids=MUTATION_IDS)
def test_apply_then_revert_restores_exact_bytes(mutation, tmp_path):
    before = {}
    for file in mutation.files:
        data = (REPO_ROOT / file).read_bytes()
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).write_bytes(data)
        before[file] = data

    originals = mp.apply_mutation(tmp_path, mutation)
    assert originals == before
    for edit in mutation.edits:
        now = (tmp_path / edit.file).read_bytes()
        assert now != before[edit.file]
        assert now == before[edit.file].replace(edit.old.encode(), edit.new.encode())

    mp.revert_mutation(tmp_path, originals)
    for file, data in before.items():
        assert (tmp_path / file).read_bytes() == data
    # Nothing but the mutation's own files was created.
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()) \
        == sorted(mutation.files)


def test_apply_fails_loudly_when_the_pattern_is_missing_or_ambiguous(tmp_path):
    (tmp_path / "a.sv").write_text("x = 1;\ny = 2;\ny = 2;\n")
    (tmp_path / "b.sv").write_text("z = 3;\n")
    missing = mp.Mutation("gone", "d", (mp.Edit("a.sv", "x = 9;", "x = 0;"),), ("g",))
    twice = mp.Mutation("twice", "d", (mp.Edit("a.sv", "y = 2;", "y = 0;"),), ("g",))
    nofile = mp.Mutation("nofile", "d", (mp.Edit("c.sv", "x", "y"),), ("g",))
    # The second edit fails: the first file must not have been written either.
    half = mp.Mutation("half", "d", (mp.Edit("a.sv", "x = 1;", "x = 0;"),
                                     mp.Edit("b.sv", "nope", "yes")), ("g",))
    snapshot = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    for mutation, fragment in ((missing, "found 0"), (twice, "found 2"),
                               (nofile, "cannot read"), (half, "found 0")):
        with pytest.raises(mp.PatternError, match=fragment):
            mp.apply_mutation(tmp_path, mutation)
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == snapshot


def test_list_prints_exactly_the_table_names(capsys):
    assert mp.main(["--list"]) == 0
    out = capsys.readouterr()
    assert out.out.splitlines() == MUTATION_IDS
    assert out.err == ""

    assert mp.main(["--list", "--only", MUTATION_IDS[2], "--only", MUTATION_IDS[0]]) == 0
    assert capsys.readouterr().out.splitlines() == [MUTATION_IDS[2], MUTATION_IDS[0]]

    assert mp.main(["--only", "no_such_mutation"]) == 2
    assert "unknown mutation" in capsys.readouterr().err

    assert mp.main(["--list", "--origin", "audit"]) == 0
    assert capsys.readouterr().out.splitlines() == [m.name for m in mp.MUTATIONS if m.origin == "audit"]
    assert mp.main(["--list", "--origin", "new"]) == 0
    assert set(capsys.readouterr().out.split()) == set(MUTATION_IDS) - AUDIT_NAMES


def test_list_as_a_script_needs_no_pythonpath_and_no_packages():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    # -S -E: no site-packages, no environment tweaks -- the standard library only.
    proc = subprocess.run([sys.executable, "-S", "-E", str(TOOL_PATH), "--list"], env=env,
                          cwd="/", stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == MUTATION_IDS
    assert proc.stderr == ""


@pytest.fixture(scope="module")
def real_make_db(tmp_path_factory):
    """The rule database of the real rtl/verilator Makefile, read from a scratch copy."""
    scratch = tmp_path_factory.mktemp("makedb")
    mp.copy_sources(REPO_ROOT, scratch, roots=("rtl/common", "rtl/verilator"))
    return mp.load_make_db(scratch / "rtl" / "verilator")


def test_every_listed_gate_is_a_make_target(real_make_db):
    db = real_make_db
    assert db.is_gate(mp.FULL_TARGET), f"--full needs the {mp.FULL_TARGET} target"
    missing = [f"{m.name}: {gate}" for m in mp.MUTATIONS for gate in m.gates if not db.is_gate(gate)]
    assert not missing, (
        "gates named in the mutation table that are not targets of rtl/verilator/Makefile "
        "(add the gate or fix the table):\n  " + "\n  ".join(missing))


def test_every_listed_gate_rebuilds_when_the_mutated_file_changes(real_make_db):
    # A gate whose binaries do not depend on the mutated file could never
    # catch the mutation; listing it would only waste a build.
    db = real_make_db
    blind = []
    for m in mp.MUTATIONS:
        for gate in m.gates:
            if not db.is_gate(gate):
                continue                    # reported by the test above
            sources = set()
            for leaf in db.leaves(gate):
                sources |= db.source_files(leaf)
            if not set(m.files) & sources:
                blind.append(f"{m.name}: {gate}")
    assert not blind, "gates that do not list a mutated file as a prerequisite:\n  " + "\n  ".join(blind)


def test_source_copy_takes_no_build_outputs(tmp_path):
    manifest = mp.copy_sources(REPO_ROOT, tmp_path)
    assert "rtl/verilator/Makefile" in manifest
    assert "rtl/common/src/taccel_top.sv" in manifest
    assert "software/tools/mutation_probe.py" in manifest
    for rel in manifest:
        parts = rel.split("/")
        assert "build" not in parts[:-1] and "__pycache__" not in parts, rel
        assert (tmp_path / rel).is_file()
    assert sum((tmp_path / rel).stat().st_size for rel in manifest) < 64 << 20
    assert mp.verify_manifest(tmp_path, manifest) == []
    (tmp_path / "rtl/verilator/Makefile").write_text("changed\n")
    assert mp.verify_manifest(tmp_path, manifest) == ["rtl/verilator/Makefile"]


# ---------------------------------------------------------------------------
# The engine, on a miniature repository
# ---------------------------------------------------------------------------
DUT = "rtl/common/src/dut.sv"
DUT_TEXT = "value = 1\nmode = good\n// comment\nspare = 7\n"

# "Building" copies the source into build/<gate>/bin (and fails on the word
# SYNTAX, like a compiler would); "running" greps the built copy.
#   blind/bin deliberately does NOT list the source as a prerequisite, the way
#   the real Makefile once forgot its .svh files: a stale binary survives any
#   number of edits unless the probe deletes it.
FAKE_MAKEFILE = r"""
BUILD_DIR := build
SRC := ../common/src/dut.sv
PYTHON ?= python-not-set
.PHONY: all verify-rtl test_value test_mode test_blind test_python test_red test_sleep test_agg test_ghost
.PHONY: test_nobuild

# Does not build even from good sources, like a toolchain that rejects the design.
$(BUILD_DIR)/nobuild/bin: $(SRC) Makefile
	mkdir -p $(BUILD_DIR)/nobuild
	false

test_nobuild: $(BUILD_DIR)/nobuild/bin
	true

$(BUILD_DIR)/value/bin: $(SRC) Makefile
	mkdir -p $(BUILD_DIR)/value
	! grep -q SYNTAX $(SRC)
	cp $(SRC) $@

$(BUILD_DIR)/mode/bin: $(SRC) Makefile
	mkdir -p $(BUILD_DIR)/mode
	! grep -q SYNTAX $(SRC)
	cp $(SRC) $@

$(BUILD_DIR)/blind/bin: Makefile
	mkdir -p $(BUILD_DIR)/blind
	cp $(SRC) $@

test_value: $(BUILD_DIR)/value/bin
	grep -q '^value = 1$$' $(BUILD_DIR)/value/bin

test_mode: $(BUILD_DIR)/mode/bin
	grep -q '^mode = good$$' $(BUILD_DIR)/mode/bin

test_blind: $(BUILD_DIR)/blind/bin
	grep -q '^value = 1$$' $(BUILD_DIR)/blind/bin

test_python:
	$(PYTHON) -c "import sys; sys.exit(0)"

test_red:
	false

test_ghost: ../common/src/not_in_the_copy.sv
	true

test_sleep: $(BUILD_DIR)/value/bin
	sh -c 'echo $$$$ > gate.pid; exec sleep 60'

test_agg: test_mode test_value
all: test_agg
verify-rtl: all test_blind
	@echo "verify-rtl done"
"""


def _m(name, old, new, *gates):
    return mp.Mutation(name=name, description="test", edits=(mp.Edit(DUT, old, new),), gates=gates)


VALUE = ("value = 1", "value = 2")          # test_value / test_blind notice it
COMMENT = ("// comment", "// remark")       # nothing can notice it
SYNTAX = ("mode = good", "mode = SYNTAX")   # does not "compile"
SPARE = ("spare = 7", "spare = 8")          # real change, no gate looks at it


def _tree_state(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _gone(pid, patience=10.0):
    """True once no process with this pid is running (a killed orphan may linger as a zombie)."""
    deadline = time.monotonic() + patience
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:
            if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return True
        except (OSError, IndexError):
            pass
        time.sleep(0.05)
    return False


@pytest.fixture
def fake(tmp_path):
    repo = tmp_path / "repo"
    (repo / "rtl/common/src").mkdir(parents=True)
    (repo / "rtl/verilator").mkdir(parents=True)
    (repo / "software").mkdir()
    (repo / DUT).write_text(DUT_TEXT)
    (repo / "rtl/verilator/Makefile").write_text(FAKE_MAKEFILE)
    (repo / "software/placeholder.py").write_text("# stand-in for the golden model\n")
    # Things that must never be copied into the work tree.
    (repo / "rtl/verilator/build/old").mkdir(parents=True)
    (repo / "rtl/verilator/build/old/bin").write_text("stale build output\n")
    (repo / "software/__pycache__").mkdir()
    (repo / "software/__pycache__/x.pyc").write_text("cache\n")

    class Fake:
        root = repo
        work = tmp_path / "work"
        json_path = tmp_path / "out.json"
        before = _tree_state(repo)

        def run(self, table, *extra):
            argv = ["--repo", str(repo), "--workdir", str(self.work), "--python", sys.executable,
                    "--jobs", "2", "--json", str(self.json_path), *extra]
            code = mp.main(argv, table=table)
            report = json.loads(self.json_path.read_text())
            assert report["exit_code"] == code
            # Whatever happened, the "checkout" is byte-for-byte what it was.
            assert _tree_state(repo) == self.before
            return code, report

        @staticmethod
        def verdicts(report):
            return {m["name"]: m["verdict"] for m in report["mutations"]}

    return Fake()


def test_caught_mutation_exits_zero_and_names_the_gate(fake, capsys):
    code, report = fake.run([_m("bug", *VALUE, "test_mode", "test_value")])
    assert code == 0
    (result,) = report["mutations"]
    assert result["verdict"] == "caught" and result["caught_by"] == ["test_value"]
    assert [(g["gate"], g["status"]) for g in result["gates"]] == \
        [("test_mode", "passed"), ("test_value", "caught")]
    assert all(g["sees_mutated_files"] for g in result["gates"])
    assert report["work_tree"]["peak_bytes"] >= report["work_tree"]["source_bytes"] > 0
    assert not fake.work.exists(), "the work directory is removed unless --keep"
    out = capsys.readouterr().out
    assert "CAUGHT" in out and "test_value" in out and "peak work tree size" in out


def test_survivor_exits_one(fake, capsys):
    code, report = fake.run([_m("bug", *VALUE, "test_value"), _m("harmless", *COMMENT, "test_value"),
                             _m("unobserved", *SPARE, "test_value", "test_mode")])
    assert code == 1
    assert fake.verdicts(report) == {"bug": "caught", "harmless": "survived", "unobserved": "survived"}
    assert "SURVIVED" in capsys.readouterr().out


def test_first_red_gate_stops_the_mutation_unless_full(fake):
    table = [_m("bug", *VALUE, "test_value", "test_blind")]
    _, report = fake.run(table)
    assert [g["gate"] for g in report["mutations"][0]["gates"]] == ["test_value"]

    # --full: the listed gates first, then every other gate of verify-rtl, none skipped.
    code, report = fake.run(table, "--full")
    assert code == 0
    result = report["mutations"][0]
    assert [g["gate"] for g in result["gates"]] == ["test_value", "test_blind", "test_mode"]
    assert result["caught_by"] == ["test_value", "test_blind"]

    # A mutation whose listed gate is the wrong one survives, and --full finds the right ones.
    wrong = [_m("bug", *VALUE, "test_mode")]
    assert fake.run(wrong)[0] == 1
    code, report = fake.run(wrong, "--full")
    assert code == 0 and report["mutations"][0]["caught_by"] == ["test_value", "test_blind"]


def test_aggregate_gates_are_expanded(fake):
    code, report = fake.run([_m("bug", *VALUE, "all")])
    assert code == 0
    assert [(g["gate"], g["status"]) for g in report["mutations"][0]["gates"]] == \
        [("test_mode", "passed"), ("test_value", "caught")]


def test_build_failure_is_not_a_catch(fake, capsys):
    code, report = fake.run([_m("broken", *SYNTAX, "test_mode")])
    assert code == 2
    (result,) = report["mutations"]
    assert result["verdict"] == "build-broken" and result["caught_by"] == []
    assert result["gates"][0]["status"] == "build-broken"
    assert "BUILD-BROKEN" in capsys.readouterr().out

    # Infrastructure problems outrank survivors in the exit status, in either order.
    for table in ([_m("broken", *SYNTAX, "test_mode"), _m("harmless", *COMMENT, "test_value")],
                  [_m("harmless", *COMMENT, "test_value"), _m("broken", *SYNTAX, "test_mode")]):
        code, report = fake.run(table)
        assert code == 2
        assert fake.verdicts(report) == {"broken": "build-broken", "harmless": "survived"}

    # A gate that does build and does go red still counts.
    code, report = fake.run([_m("both", "value = 1\nmode = good", "value = 2\nmode = SYNTAX",
                                "test_mode", "test_blind")])
    assert code == 0
    assert [(g["gate"], g["status"]) for g in report["mutations"][0]["gates"]] == \
        [("test_mode", "build-broken"), ("test_blind", "caught")]


def test_missing_gate_is_never_a_catch(fake, capsys):
    code, report = fake.run([_m("bug", *VALUE, "test_does_not_exist")])
    assert code == 2
    assert fake.verdicts(report) == {"bug": "gate-missing"}
    assert report["missing_gates"] == {"bug": ["test_does_not_exist"]}
    assert "not a make target" in capsys.readouterr().err

    # Another gate may still catch it; the missing one stays on record.
    code, report = fake.run([_m("bug", *VALUE, "test_does_not_exist", "test_value")])
    assert code == 0
    assert [(g["gate"], g["status"]) for g in report["mutations"][0]["gates"]] == \
        [("test_does_not_exist", "gate-missing"), ("test_value", "caught")]
    assert report["missing_gates"] == {"bug": ["test_does_not_exist"]}

    # Missing gate and nothing else red: not "survived" (it was never fully tested).
    code, report = fake.run([_m("harmless", *COMMENT, "test_does_not_exist", "test_value")])
    assert code == 2 and fake.verdicts(report) == {"harmless": "gate-missing"}


def test_pattern_that_no_longer_applies_stops_before_any_build(fake, capsys):
    table = [_m("bug", *VALUE, "test_value"), _m("drifted", "value = 41", "value = 42", "test_value")]
    code, report = fake.run(table, "--keep")
    assert code == 2
    assert fake.verdicts(report) == {"bug": "not-run", "drifted": "apply-failed"}
    assert "expected exactly 1 occurrence" in capsys.readouterr().err
    assert not (fake.work / "rtl/verilator/build").exists()


def test_binaries_are_never_reused_across_mutations(fake):
    # test_blind's binary does not depend on the source file as far as make
    # knows.  Reusing a build directory would report the harmless edit as
    # caught (stale mutant binary) or the bug as survived (stale good binary).
    table = [_m("harmless1", *COMMENT, "test_blind"), _m("bug", *VALUE, "test_blind"),
             _m("bug2", "value = 1", "value = 3", "test_blind"), _m("harmless2", *COMMENT, "test_blind")]
    expected = {"harmless1": "survived", "bug": "caught", "bug2": "caught", "harmless2": "survived"}
    code, report = fake.run(table)
    assert code == 1
    assert fake.verdicts(report) == expected
    assert all(m["gates"][0]["sees_mutated_files"] is False for m in report["mutations"])

    # The binary of the baseline check (built from good sources right after
    # "bug") must not be what "bug2" runs.
    code, report = fake.run(table, "--check-baseline")
    assert code == 1
    assert fake.verdicts(report) == expected
    assert [(g["gate"], g["status"]) for g in report["baseline"]["gates"]] == [("test_blind", "passed")]


def test_check_baseline_refuses_a_red_baseline(fake, capsys):
    table = [_m("harmless", *COMMENT, "test_red")]
    # Without the baseline check a gate that is red anyway looks like a catch...
    code, report = fake.run(table)
    assert code == 0 and report["baseline"]["checked"] is False
    assert "baseline not checked" in capsys.readouterr().out
    # ...with it the gate is run again on the unmodified copy, and the run stops.
    code, report = fake.run(table + [_m("bug", *VALUE, "test_value")], "--check-baseline")
    assert code == 2
    assert fake.verdicts(report) == {"harmless": "error", "bug": "not-run"}
    assert report["mutations"][0]["gates"][0]["baseline"] == "failed"
    assert [(g["gate"], g["status"]) for g in report["baseline"]["gates"]] == [("test_red", "failed")]
    assert "baseline is red" in capsys.readouterr().err

    # Only gates that claim a catch are re-run, each once.
    code, report = fake.run([_m("bug", *VALUE, "test_mode", "test_value"),
                             _m("bug2", "value = 1", "value = 3", "test_value"),
                             _m("harmless", *COMMENT, "test_mode")], "--check-baseline")
    assert code == 1
    assert fake.verdicts(report) == {"bug": "caught", "bug2": "caught", "harmless": "survived"}
    assert [(g["gate"], g["status"]) for g in report["baseline"]["gates"]] == [("test_value", "passed")]
    assert report["mutations"][0]["gates"][1]["baseline"] == "passed"
    assert "1 of 1 checked gate(s) green" in capsys.readouterr().out


def test_gate_that_is_red_on_the_baseline_is_not_named_as_the_catcher(fake, capsys):
    # 2026-12-28: a whole-table run printed "... caught by test_sfu_vectors ... ERROR" for a gate
    # that fails on the unmodified sources as well, and the JSON listed it in caught_by.
    code, report = fake.run([_m("harmless", *COMMENT, "test_red")], "--check-baseline")
    assert code == 2
    (result,) = report["mutations"]
    assert result["verdict"] == "error" and result["caught_by"] == []
    # The raw facts stay: red with the mutation, red without it.
    assert [(g["gate"], g["status"], g["baseline"]) for g in result["gates"]] == \
        [("test_red", "caught", "failed")]
    (row,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith("harmless")]
    assert row.split()[:5] == ["harmless", "test_red[red", "baseline]", "-", "ERROR"], row
    # Without the baseline check nothing is known about the gate, and the claim stands.
    code, report = fake.run([_m("harmless", *COMMENT, "test_red")])
    assert code == 0 and report["mutations"][0]["caught_by"] == ["test_red"]


def test_check_baseline_tells_a_broken_toolchain_from_a_broken_mutant(fake, capsys):
    # The mutant does not build, the unmodified sources do: the mutation's fault.
    code, report = fake.run([_m("broken", *SYNTAX, "test_mode")], "--check-baseline")
    assert code == 2
    assert fake.verdicts(report) == {"broken": "build-broken"}
    assert report["mutations"][0]["gates"][0]["baseline"] == "passed"
    assert "baseline is red" not in capsys.readouterr().err

    # Nothing builds, mutation or not: the environment's fault, and said so.
    table = [_m("harmless", *COMMENT, "test_nobuild")]
    code, report = fake.run(table)
    assert code == 2 and fake.verdicts(report) == {"harmless": "build-broken"}
    capsys.readouterr()
    code, report = fake.run(table, "--check-baseline")
    assert code == 2
    assert fake.verdicts(report) == {"harmless": "error"}
    assert [(g["gate"], g["status"]) for g in report["baseline"]["gates"]] == [("test_nobuild", "build-broken")]
    assert "baseline is red" in capsys.readouterr().err

    # A real catch by a healthy gate is not voided by another gate that cannot build...
    code, report = fake.run([_m("bug", *VALUE, "test_nobuild", "test_value")], "--check-baseline", "--full")
    assert code == 0
    assert [g["gate"] for g in report["baseline"]["gates"]] == ["test_value", "test_blind"]
    # ...and a missing prerequisite is recognised as the environment's fault too.
    code, report = fake.run([_m("bug", *VALUE, "test_ghost")], "--check-baseline")
    assert code == 2 and fake.verdicts(report) == {"bug": "error"}
    assert "baseline is red" in capsys.readouterr().err


def test_gate_that_cannot_start_is_not_a_catch(fake, capsys):
    # make would fail with "No rule to make target": a hole in the copy, not a test noticing a bug.
    code, report = fake.run([_m("bug", *VALUE, "test_ghost")])
    assert code == 2
    assert fake.verdicts(report) == {"bug": "error"}
    assert "not_in_the_copy.sv" in report["mutations"][0]["gates"][0]["detail"]
    assert "ERROR" in capsys.readouterr().out


def test_python_and_gate_overrides_reach_make(fake):
    code, report = fake.run([_m("harmless", *COMMENT, "test_python")])
    assert code == 1, "PYTHON= must be the interpreter passed with --python"
    code, report = fake.run([_m("bug", *VALUE, "test_mode")], "--gate", "test_blind")
    assert code == 0 and report["mutations"][0]["gates_planned"] == ["test_blind"]


def test_timeout_is_not_a_catch(fake):
    start = time.monotonic()
    code, report = fake.run([_m("harmless", *COMMENT, "test_sleep")], "--run-timeout", "1", "--keep")
    assert code == 2
    assert fake.verdicts(report) == {"harmless": "timeout"}
    assert time.monotonic() - start < 30
    # The gate's whole process group was killed, not just make.
    assert _gone(int((fake.work / "rtl/verilator/gate.pid").read_text()))


def test_keep_leaves_a_reverted_tree_without_build_outputs(fake):
    code, _ = fake.run([_m("bug", *VALUE, "test_value")], "--keep")
    assert code == 0
    assert (fake.work / DUT).read_text() == DUT_TEXT
    kept = _tree_state(fake.work)
    assert not any("/build/" in f or "__pycache__" in f for f in kept)
    assert {f for f in kept if not f.startswith("logs/")} - {mp.MARKER_NAME} == \
        {DUT, "rtl/verilator/Makefile", "software/placeholder.py"}
    # A kept work directory is recognised by its marker and reused...
    assert fake.run([_m("bug", *VALUE, "test_value")])[0] == 0
    assert not fake.work.exists()


def test_workdir_must_be_outside_the_repo_and_must_be_ours(fake, tmp_path, capsys):
    table = [_m("bug", *VALUE, "test_value")]
    for bad in (fake.root, fake.root / "scratch", fake.root.parent):
        assert mp.main(["--repo", str(fake.root), "--workdir", str(bad)], table=table) == 2
        assert "outside the repository" in capsys.readouterr().err
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "precious.txt").write_text("not ours\n")
    assert mp.main(["--repo", str(fake.root), "--workdir", str(foreign)], table=table) == 2
    assert "was not created by" in capsys.readouterr().err
    assert (foreign / "precious.txt").read_text() == "not ours\n"
    assert _tree_state(fake.root) == fake.before


def test_interrupt_reverts_the_work_tree_and_kills_the_gate(fake, tmp_path):
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('mutation_probe', {str(TOOL_PATH)!r})\n"
        "mp = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mp\n"
        "spec.loader.exec_module(mp)\n"
        f"table = [mp.Mutation('bug', 'd', (mp.Edit({DUT!r}, 'value = 1', 'value = 2'),), ('test_sleep',))]\n"
        "sys.exit(mp.main(sys.argv[1:], table=table))\n")
    proc = subprocess.Popen(
        [sys.executable, str(driver), "--repo", str(fake.root), "--workdir", str(fake.work),
         "--python", sys.executable, "--keep", "--json", str(fake.json_path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    pid_file = fake.work / "rtl/verilator/gate.pid"
    try:
        deadline = time.monotonic() + 60
        while not (pid_file.is_file() and pid_file.read_text().strip()):
            assert proc.poll() is None, proc.communicate()
            assert time.monotonic() < deadline, "the gate never started"
            time.sleep(0.02)
        # The mutation is applied while its gate runs...
        assert (fake.work / DUT).read_text() == DUT_TEXT.replace("value = 1", "value = 2")
        proc.send_signal(signal.SIGINT)
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    assert proc.returncode == 130, (out, err)
    assert "interrupted" in err
    # ...and reverted before the tool exits, with nothing left running or built.
    assert (fake.work / DUT).read_text() == DUT_TEXT
    assert not (fake.work / "rtl/verilator/build").exists() or \
        not any((fake.work / "rtl/verilator/build").iterdir())
    assert _gone(int(pid_file.read_text()))
    report = json.loads(fake.json_path.read_text())
    assert report["exit_code"] == 130 and report["interrupted"] == signal.SIGINT
    assert report["mutations"][0]["verdict"] == "not-run"
    assert _tree_state(fake.root) == fake.before
