from energy_benchmark.vllm_runner.wiring import _RecordWatcher


def test_commits_when_file_changes(tmp_path):
    calls = []
    w = _RecordWatcher(tmp_path, lambda: calls.append(1))
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "a.log").write_text("x")
    w._tick()
    assert len(calls) == 1
    (tmp_path / "raw" / "a.log").write_text("xy")
    w._tick()
    assert len(calls) == 2


def test_no_commit_when_unchanged(tmp_path):
    calls = []
    (tmp_path / "records.jsonl").write_text("x")
    w = _RecordWatcher(tmp_path, lambda: calls.append(1))
    w._tick()
    w._tick()
    assert len(calls) == 1


def test_retries_after_failing_callback(tmp_path):
    calls = []

    def cb():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("commit failed")

    (tmp_path / "records.jsonl").write_text("x")
    w = _RecordWatcher(tmp_path, cb)
    w._tick()
    w._tick()  # retried although nothing changed
    w._tick()  # now succeeded, no further call
    assert len(calls) == 2
