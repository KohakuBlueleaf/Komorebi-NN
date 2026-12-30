"""The words for a command that did not end: no card is needed."""

from types import SimpleNamespace

from komorebi.errors import KomorebiError

from komorebi_nn import prebuild, session, stuck

SWITCH = {"code": "deadline", "where": "programswitch", "slot": 3, "sequence": 9}


def core(number, live=None, **gave):
    """A core as state.inspect gives it; `live`: {kernel: where} it waits in now."""
    roles = {role: gave.get(role) for role in stuck.ROLES}
    waits = {
        role: {"where": (live or {}).get(role), "sequence": 9, "slot": 3, "finished": 0}
        for role in stuck.ROLES
    }
    return {"core": number, "read": True, "reported": [0] * 8, **roles, "live": waits}


def test_cores_that_wait_alike_are_told_once():
    """Ranges of cores, each wait once, and those that name none."""
    cores = [core(i, {"reader": "data"}) for i in (0, 1, 2, 5)] + [core(7)]
    said = stuck.told(cores)
    assert said.startswith("cores 0-2, 5: reader waits in data")
    assert "core 7: no wait of Komorebi's" in said


def test_a_class_names_its_line_and_its_buffer():
    """The build maps a wait to the handler's line, and a switch's buffer to its own."""

    def lines(cores):
        return [
            f"core {c['core']} mover A: product, line 24: waiting in for xb in xs:"
            for c in cores
            if (c["reader"] or {}).get("where") == "data"
        ]

    report = ["  kFieldA1 (field, buffers 8): bfloat16, 32 pages; field a1"]
    built = SimpleNamespace(lines=lines, report=report)
    said = stuck.told([core(0, {"reader": "data"}), core(1, {"reader": "data"})], built)
    assert "in the class: cores 0-1: mover A: product, line 24: waiting in" in said
    said = stuck.told([core(4, reader=SWITCH | {"buffer": 8})], built)
    assert "core 4: filled more often than freed: kFieldA1 (field, buffers 8)" in said


def ended(monkeypatch, **result):
    """session.Cards.ended() of a card whose dispatcher has ended with `result`."""
    told = []
    run = SimpleNamespace(
        stopped=False,
        cores=2,
        h={"KMD_STATE_DONE": 3, "KMD_ERROR_DEADLINE": 1},
        port=SimpleNamespace(wait_ready=lambda seconds: 4, tag=None),
        state=lambda: [core(0, reader=SWITCH), core(1)],
        result=lambda: {"slot": 3, "sequence": 9} | result if result else None,
    )
    run.island = lambda i: run
    run.abort = lambda: (told.append("abort"), setattr(run, "stopped", True))
    monkeypatch.setattr(stuck, "late", lambda run: None)

    class Log:
        def __call__(self, line):
            told.append(line)

        def save(self):
            told.append("save")

    cards = SimpleNamespace(
        run=run,
        session=SimpleNamespace(cards=[0]),
        log=Log(),
        _class_of=lambda field: None,
    )
    return session.Cards.ended(cards, 0, 0), session.Cards.ended(cards, 0, 0), told


def test_a_run_that_ended_is_stopped_and_told(monkeypatch):
    """Its cores are read once the cards stand, the log has it, and it is told once."""
    why, again, told = ended(monkeypatch, error=1)
    assert "its cores did not leave it: core 0: reader gave up (deadline)" in why
    assert again == "" and told[0] == "abort" and why in told[1] and told[2] == "save"


def test_another_error_is_named(monkeypatch):
    """Not a deadline: the dispatcher's own words."""
    why, _, _ = ended(monkeypatch, error=2, error_name="IDLE", where_name="serve")
    assert why == "IDLE in serve"


def test_a_late_command_not_looked_at_is_the_runs_end(monkeypatch):
    """The dispatcher reads the cores of what it gives up alone: what it read before is
    another command's, and not told as this one's."""
    asked = []
    cards = SimpleNamespace(
        run=SimpleNamespace(island=lambda i: "run"),
        told={},
        _class_of=lambda field: None,
    )
    monkeypatch.setattr(stuck, "late", lambda run: (9, [core(0, {"reader": "data"})]))
    monkeypatch.setattr(stuck, "ending", asked.append)
    assert "core 0: reader waits in data" in session.Cards.waited(cards, 0, 0)
    assert session.Cards.waited(cards, 0, 0) == "" and asked == ["run"]


def test_a_stop_that_failed_is_told(monkeypatch):
    """The cores did not end: nothing was read, and the stop's own error is said."""

    def nothing():
        raise KomorebiError("valid only after run.stop() reads the cores")

    run = SimpleNamespace(result=nothing)
    assert "could not be read" in stuck.after_stop(run, None)


def test_a_run_that_left_nothing_to_read_is_told(monkeypatch):
    """No result block: said so, with no error of its own."""
    why, _, told = ended(monkeypatch)
    assert "could not be read" in why and why in told[1]


def test_a_log_a_process(monkeypatch, tmp_path):
    """Each process its own file: the last ones stay, and a process's that runs."""
    monkeypatch.setattr(session.metal, "cache_directory", lambda: tmp_path)
    for pid in range(session.Log.KEPT + 3):
        (tmp_path / f"komorebi-nn-card0.pid{10**8 + pid}.log").write_text("old")
    other = tmp_path / "komorebi-nn-card0-1.pid1.log"  # of two cards
    other.write_text("old")
    log = session.Log([0])
    log("a line")
    log.save()
    log.clear()
    assert len(log.files()) == log.KEPT and log.path in log.files() and other.exists()


def test_a_prebuild_tells_what_its_own_openings_found(tmp_path):
    """ "built already" is said when no opening compiled a kernel or a part."""

    def note(name, rest, compiled, whole):
        text = f"  total  1,000 B of 9,000 B\n  total  1,000 B of {whole} B\n"
        if compiled is not None:  # None: refused by its size, before its line
            text += f"built: 93 found, {compiled} compiled (kernels and parts)\n"
        (tmp_path / name).write_text(text)
        return f"{rest} {tmp_path / name}"

    found = note("found", 0, 0, "3,000")
    assert prebuild.done([found]) == (True, 2000)
    assert prebuild.done([note("refused", 0, None, "4,000"), found]) == (True, 2000)
    assert prebuild.done([note("refused", 88, None, "4,000"), found]) == (False, 2000)
    assert prebuild.done([note("made", 0, 5, "3,000"), found]) == (False, 2000)
    assert prebuild.done([]) == (False, None)
