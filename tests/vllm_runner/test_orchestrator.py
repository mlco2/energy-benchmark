import json
import signal
import subprocess
from types import SimpleNamespace

import pytest

from energy_benchmark.vllm_runner.codecarbon_check import CodeCarbonWindow
from energy_benchmark.vllm_runner.config import Config, ModelSpec, Sweep
from energy_benchmark.vllm_runner.load import Calibration, RequestResult
from energy_benchmark.vllm_runner.orchestrator import Timings, run_sweep
from energy_benchmark.vllm_runner.server import VllmServer
from energy_benchmark.vllm_runner.steady import MetricsSample

TINY = Timings(0.01, 0.01, 0.0, 0.01, 0.01)


def cfg(b, repeat=0, in_len=128, out_len=64):
    return Config(block="batch", max_num_seqs=b, input_len=in_len, output_len=out_len,
                  dataset="random", repeat_idx=repeat)


def make_sweep(**kw):
    m = ModelSpec(model_id="m/x", revision="abc", architecture="dense", total_params_b=8,
                  active_params_b=8, weight_precision="bf16", max_model_len=8192)
    base = dict(name="s", model=m, gpu="H100", gpu_count=2, expected_gpu="H100",
                vllm_args=["--foo"], blocks=["batch"])
    base.update(kw)
    return Sweep(**base)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        self.t += 1.0
        return self.t


class FakeReader:
    def __init__(self, name="H100", n=2):
        self._n, self._name = n, name

    def count(self):
        return self._n

    def name(self, i):
        return self._name


class FakeSampler:
    def __init__(self, fail_energy=False, fail_once_at=None):
        self.started = self.stopped = False
        self._failed = False
        self.fail_once_at = fail_once_at
        self.once = 0
        self.fail_energy = fail_energy
        self.window_calls = []

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def failed(self):
        return self._failed

    def sample_once(self):
        self.once += 1
        if self.fail_once_at == self.once:
            self._failed = True
            raise RuntimeError("nvml gone")

    def rows(self):
        return [{"t": 1001.0, "energy_mj": [1, 2], "power_w": [100.0, 100.0]}]

    def energy_j(self, t0, t1):
        if self.fail_energy:
            raise RuntimeError("coverage too low")
        return 1000.0, "nvml"

    def avg_power_w(self, t0, t1):
        return 400.0


class FakeServer:
    instances = []

    def __init__(self, model_id, revision, args, max_num_seqs, alive_seq=None):
        self.max_num_seqs = max_num_seqs
        self.base_url = "http://h:1"
        self.entered = self.exited = False
        self._alive = True
        FakeServer.instances.append(self)

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *a):
        self.exited = True

    def version(self):
        return "0.33"

    def alive(self):
        return self._alive


EVENTS = []


class FakePoller:
    def __init__(self, url):
        self.url = url
        self.started = self.stopped = False

    def start(self):
        self.started = True
        EVENTS.append("poll")

    def stop(self):
        self.stopped = True

    def samples(self):
        return [MetricsSample(t=1000.0 + i, running=64, waiting=1, kv_usage=0.5,
                              prompt_tokens_total=i * 10.0, generation_tokens_total=i * 100.0,
                              prefix_cache_queries=i * 100.0, prefix_cache_hits=i * 1.0)
                for i in range(0, 100)]


class FakeCC:
    instances = []

    def __init__(self, fail=False):
        self.fail = fail
        self.stopped = False
        FakeCC.instances.append(self)

    def start(self, label):
        if self.fail:
            raise RuntimeError("cc broke")
        EVENTS.append("cc")

    def stop(self):
        self.stopped = True
        return {"gpu_energy_J": 1.0, "cpu_energy_J": 2.0, "ram_energy_J": 3.0,
                "modeled": ["cpu", "ram"]}


class Load:
    def __init__(self, fail_on=None, kill_on=None, kill_quiet=None, no_success_on=None):
        self.calls = []
        self.calib_calls = []
        self.fail_on = fail_on
        self.kill_on = kill_on
        self.kill_quiet = kill_quiet
        self.no_success_on = no_success_on

    def calibrate(self, c, model_id, base_url, out_dir, prompts_path=None):
        self.calib_calls.append(c.key)
        EVENTS.append("cal")
        return Calibration(123, 192, 12.0, 4.5, "per_request", "wave_floor", 90.0)

    def __call__(self, c, model_id, base_url, out_dir, num_prompts, prompts_path=None):
        assert num_prompts == 123
        self.calls.append(c.key)
        EVENTS.append("load")
        if c.key == self.fail_on:
            raise RuntimeError("bench failed")
        if c.key == self.kill_on:
            FakeServer.instances[-1]._alive = False
            raise RuntimeError("server died")
        if c.key == self.kill_quiet:
            FakeServer.instances[-1]._alive = False
        if c.key == self.no_success_on:
            return [RequestResult(128, 0, 0.0, [], 0.0, False)]
        return [RequestResult(128, 64, 0.1, [0.01, 0.02], 1.0, True)]


def grid(*cfgs):
    return lambda sweep: [(c, None) for c in cfgs]


def run(tmp_path, cfgs, *, load=None, sampler=None, reader=None, cc=None, sweep=None,
        skips=None, poller=None, samplers=None, clock=None, redo=None):
    import energy_benchmark.vllm_runner.orchestrator as o

    FakeServer.instances = []
    FakeCC.instances = []
    EVENTS.clear()
    load = load or Load()
    sampler = sampler or FakeSampler()
    pairs = [(c, (skips or {}).get(c.key)) for c in cfgs]
    o.expand_grid = lambda s: pairs
    o.probe = lambda env=None, get=None: {"modal_region": "eu"}
    it = iter(samplers or [sampler] * 10)
    path = run_sweep(
        sweep or make_sweep(), tmp_path, reader=reader or FakeReader(),
        server_factory=lambda *a: FakeServer(*a), load_fn=load,
        poller_factory=poller or FakePoller, calibrate_fn=load.calibrate, cc_factory=cc or FakeCC,
        sleep=lambda s: None, clock=clock or Clock(), timings=TINY,
        sampler_factory=(lambda r: next(it)), env={"VLLM_IMAGE_DIGEST": "sha256:z"},
        reset_cache_fn=lambda url: None, redo=redo,
    )
    return path, load, sampler


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


@pytest.fixture(autouse=True)
def restore(monkeypatch):
    import energy_benchmark.vllm_runner.orchestrator as o

    monkeypatch.setattr(o, "expand_grid", o.expand_grid)
    monkeypatch.setattr(o, "probe", o.probe)


def test_happy_path_writes_one_ok_record_per_config(tmp_path):
    cs = [cfg(8), cfg(8, in_len=256), cfg(8, in_len=512)]
    path, load, sampler = run(tmp_path, cs)
    ls = lines(path)
    assert path == tmp_path / "s" / "records.jsonl"
    assert [l["status"] for l in ls] == ["ok", "ok", "ok", "end_idle"]
    ok = ls[0]
    assert ok["idle_power_watts_loaded"] == 200.0  # 400 W / 2 GPUs
    assert ok["image_digest"] == "sha256:z" and ok["vllm_version"] == "0.33"
    assert ok["codecarbon"]["gpu_energy_J"] == 1.0
    assert ls[-1]["idle_power_watts_end"] == 200.0 and "run_id" in ls[-1]
    assert ok["run_id"].startswith("s-")
    assert sampler.started and sampler.stopped
    # warm-up call on the first config + 3 measured calls
    assert load.calls[0] == cs[0].key and len(load.calls) == 4
    raw = tmp_path / "s" / "raw"
    assert (raw / f"{cs[0].key}-energy.jsonl").exists()
    assert (raw / f"{cs[0].key}-metrics.jsonl").exists()


def test_record_carries_sizing(tmp_path):
    path, _, _ = run(tmp_path, [cfg(8)])
    ok = lines(path)[0]
    assert ok["sizing"] == {
        "num_prompts": 123, "calib_n": 192, "calib_s": 12.0, "t_req_s": 4.5,
        "t_req_source": "per_request", "sizing_reason": "wave_floor", "target_s": 90.0,
    }


def test_redo_key_reruns_despite_ok_record(tmp_path):
    cs = [cfg(8), cfg(8, in_len=256)]
    run(tmp_path, cs)
    _, load, _ = run(tmp_path, cs)
    assert load.calls == [] and FakeServer.instances == []  # resume: everything done
    path, load, _ = run(tmp_path, cs, redo={cs[1].key})
    assert len(FakeServer.instances) == 1  # one server for the one pending group
    # warm-up (discarded) and the measured run both use only the redo config
    assert load.calls == [cs[1].key, cs[1].key]
    ls = [l["config_key"] for l in lines(path) if l["status"] == "ok"]
    assert ls.count(cs[1].key) == 2 and ls.count(cs[0].key) == 1  # appended, not rewritten


def test_failed_redo_is_retried_on_plain_resume(tmp_path):
    cs = [cfg(8)]
    run(tmp_path, cs)
    run(tmp_path, cs, redo={cs[0].key}, load=Load(fail_on=cs[0].key))
    path, load, _ = run(tmp_path, cs)  # plain resume
    assert cs[0].key in load.calls
    assert [l["status"] for l in lines(path) if l.get("config_key") == cs[0].key] == [
        "ok", "failed", "ok"]


def test_redo_unknown_key_raises_before_start(tmp_path):
    with pytest.raises(ValueError, match="nope"):
        run(tmp_path, [cfg(8)], redo={"nope"})
    assert FakeServer.instances == []


def test_server_restarted_per_max_num_seqs_change(tmp_path):
    cs = [cfg(8), cfg(64), cfg(8, in_len=256)]
    run(tmp_path, cs)
    # groups in first-appearance order: B=8 (2 configs), B=64
    assert [s.max_num_seqs for s in FakeServer.instances] == [8, 64]
    assert all(s.entered and s.exited for s in FakeServer.instances)


def test_every_group_gets_a_discarded_warmup(tmp_path):
    cs = [cfg(8), cfg(64)]
    _, load, _ = run(tmp_path, cs)
    # group 8: warm-up + measured; group 64: warm-up + measured
    assert load.calls == [cs[0].key, cs[0].key, cs[1].key, cs[1].key]
    assert load.calib_calls == [cs[0].key, cs[0].key, cs[1].key, cs[1].key]


def test_crash_restart_warms_up_before_next_measured_config(tmp_path):
    cs = [cfg(8), cfg(8, in_len=256), cfg(8, in_len=512)]
    path, load, _ = run(tmp_path, cs, load=Load(kill_on=cs[1].key))
    # warm-up(c0), c0, c1 (dies), restart -> warm-up(c2), c2
    assert load.calls == [cs[0].key, cs[0].key, cs[1].key, cs[2].key, cs[2].key]
    assert [l["status"] for l in lines(path)[:3]] == ["ok", "failed", "ok"]


def test_warmup_padding_loops_load_until_minimum(tmp_path):
    import energy_benchmark.vllm_runner.orchestrator as o

    clock = {"t": 0.0}
    n_loads = []

    def load_fn(c, m, url, d, n, p=None):
        clock["t"] += 10.0
        n_loads.append(d.name)
        return []

    slept = []
    o._warm_up(cfg(8), "m", SimpleNamespace(base_url="u"), tmp_path,
               lambda *a: SimpleNamespace(num_prompts=5), load_fn, lambda: clock["t"], 35.0)
    assert len(n_loads) == 4  # 10,20,30,40 >= 35
    assert set(n_loads) == {"warmup"} and slept == []


def test_config_failure_recorded_and_sweep_continues(tmp_path):
    cs = [cfg(8), cfg(8, in_len=256), cfg(8, in_len=512)]
    path, _, _ = run(tmp_path, cs, load=Load(fail_on=cs[1].key))
    ls = lines(path)
    assert [l["status"] for l in ls[:3]] == ["ok", "failed", "ok"]
    assert "bench failed" in ls[1]["error"]


def test_sampler_failure_marks_config_failed(tmp_path):
    path, _, _ = run(tmp_path, [cfg(8)], sampler=FakeSampler(fail_energy=True))
    assert lines(path)[0]["status"] == "failed"


def test_server_crash_restarts_server(tmp_path):
    cs = [cfg(8), cfg(8, in_len=256), cfg(8, in_len=512)]
    path, _, _ = run(tmp_path, cs, load=Load(kill_on=cs[1].key))
    ls = lines(path)
    assert [l["status"] for l in ls[:3]] == ["ok", "failed", "ok"]
    assert len(FakeServer.instances) == 2
    assert FakeServer.instances[0].exited and FakeServer.instances[1].exited


def test_resume_skips_completed(tmp_path):
    cs = [cfg(8), cfg(8, in_len=256), cfg(8, in_len=512)]
    p = tmp_path / "s" / "records.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"status": "ok", "config_key": cs[0].key}) + "\n")
    _, load, _ = run(tmp_path, cs)
    # warm-up uses the first pending config
    assert load.calls == [cs[1].key, cs[1].key, cs[2].key]


def test_resume_all_done_starts_no_server(tmp_path):
    cs = [cfg(8)]
    p = tmp_path / "s" / "records.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"status": "ok", "config_key": cs[0].key}) + "\n")
    _, load, _ = run(tmp_path, cs)
    assert load.calls == [] and FakeServer.instances == []


def test_skipped_configs_written_without_load(tmp_path):
    cs = [cfg(8), cfg(8, in_len=8000, out_len=8000)]
    path, load, _ = run(tmp_path, cs, skips={cs[1].key: "too long"})
    ls = lines(path)
    assert ls[0]["status"] == "skipped" and ls[0]["skip_reason"] == "too long"
    assert cs[1].key not in load.calls
    # resume does not duplicate skip records
    run(tmp_path, cs)
    assert sum(1 for l in lines(path) if l["status"] == "skipped") == 1


def test_wrong_gpu_aborts_before_server_start(tmp_path):
    with pytest.raises(RuntimeError, match="expected"):
        run(tmp_path, [cfg(8)], reader=FakeReader(name="A100"))
    assert FakeServer.instances == []


def test_codecarbon_failure_does_not_abort(tmp_path):
    path, _, _ = run(tmp_path, [cfg(8)], cc=lambda: FakeCC(fail=True))
    r = lines(path)[0]
    assert r["status"] == "ok" and r["codecarbon"] is None


def test_server_dying_mid_run_fails_config_even_if_load_returns(tmp_path):
    cs = [cfg(8), cfg(8, in_len=256), cfg(8, in_len=512)]
    path, _, _ = run(tmp_path, cs, load=Load(kill_quiet=cs[1].key))
    ls = lines(path)
    assert [l["status"] for l in ls[:3]] == ["ok", "failed", "ok"]
    assert "died during run" in ls[1]["error"]
    assert len(FakeServer.instances) == 2


def test_zero_successful_requests_fails_config(tmp_path):
    cs = [cfg(8), cfg(8, in_len=256)]
    path, _, _ = run(tmp_path, cs, load=Load(no_success_on=cs[1].key))
    ls = lines(path)
    assert [l["status"] for l in ls[:2]] == ["ok", "failed"]
    assert "no requests succeeded" in ls[1]["error"]


def test_calibration_is_outside_measured_window(tmp_path):
    run(tmp_path, [cfg(8)], load=Load())
    # warm-up: cal, load. measured config: cal, then poller/cc, then load.
    assert EVENTS == ["cal", "load", "cal", "cc", "poll", "load"]


def test_poller_and_cc_stopped_when_load_raises(tmp_path):
    pollers = []

    def pf(url):
        pollers.append(FakePoller(url))
        return pollers[-1]

    cs = [cfg(8), cfg(8, in_len=256)]
    run(tmp_path, cs, load=Load(fail_on=cs[1].key), poller=pf)
    assert all(p.stopped for p in pollers)
    assert all(c.stopped for c in FakeCC.instances)


def test_poller_and_cc_stopped_when_sample_once_raises(tmp_path):
    pollers = []

    def pf(url):
        pollers.append(FakePoller(url))
        return pollers[-1]

    # sample_once call 1 = idle; call 2 = pre-window sample in config 1 (raises)
    s = FakeSampler(fail_once_at=2)
    path, _, _ = run(tmp_path, [cfg(8)], sampler=s, poller=pf,
                     samplers=[s, FakeSampler()])
    assert lines(path)[0]["status"] == "failed"
    assert all(p.stopped for p in pollers) and all(c.stopped for c in FakeCC.instances)


def test_sampler_failure_replaced_and_next_config_ok(tmp_path):
    cs = [cfg(8), cfg(8, in_len=256)]
    bad = FakeSampler(fail_once_at=2)  # config 1 pre-window sample fails
    good = FakeSampler()
    path, _, _ = run(tmp_path, cs, samplers=[bad, good])
    ls = lines(path)
    assert [l["status"] for l in ls[:2]] == ["failed", "ok"]
    assert ls[1]["sampler_restarted"] is True
    assert good.started and bad.stopped


def test_sampler_restart_failure_aborts_sweep(tmp_path):
    bad = FakeSampler(fail_once_at=2)

    class Boom(FakeSampler):
        def start(self):
            raise RuntimeError("no nvml")

    with pytest.raises(RuntimeError, match="could not be restarted"):
        run(tmp_path, [cfg(8), cfg(8, in_len=256)], samplers=[bad, Boom()])


# ---- VllmServer / CodeCarbonWindow ----

class FakeProc:
    def __init__(self, exit_after=None, hang=False):
        self.returncode = None
        self.signals = []
        self.killed = False
        self.hang = hang
        self.exit_after = exit_after
        self.polls = 0
        self.pid = 4242

    def poll(self):
        self.polls += 1
        if self.exit_after is not None and self.polls > self.exit_after:
            self.returncode = 1
        return self.returncode

    def send_signal(self, sig):
        self.signals.append(sig)

    def wait(self, timeout=None):
        self.waits = getattr(self, "waits", 0) + 1
        if self.hang and self.waits == 1:
            raise subprocess.TimeoutExpired("vllm", timeout)
        self.returncode = 0

    def kill(self):
        self.killed = True


class PG:
    """Records killpg(getpgid(pid), sig) calls."""
    def __init__(self):
        self.calls = []

    def killpg(self, pgid, sig):
        self.calls.append((pgid, sig))

    def kw(self):
        return dict(killpg=self.killpg)


def resp(code=200, payload=None):
    return SimpleNamespace(status_code=code, raise_for_status=lambda: None,
                           json=lambda: payload)


def test_server_command_and_lifecycle():
    proc = FakeProc()
    pg = PG()
    seen = {}

    def popen(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return proc

    s = VllmServer("m/x", "abc", ["--foo", "1"], 64, port=9000, popen=popen,
                   get=lambda url, timeout=None: resp(200, {"version": "0.33"}),
                   sleep=lambda s: None, **pg.kw())
    with s:
        assert s.alive() and s.base_url == "http://localhost:9000"
        assert s.version() == "0.33"
    assert seen["cmd"] == ["vllm", "serve", "m/x", "--revision", "abc", "--max-num-seqs", "64",
                           "--port", "9000", "--foo", "1"]
    assert seen["kw"]["stdout"] is subprocess.DEVNULL
    assert seen["kw"]["start_new_session"] is True
    # signals go to the process group, not just the parent
    assert pg.calls == [(4242, signal.SIGINT), (4242, signal.SIGKILL)] and proc.signals == []


def test_server_kills_group_after_sigint_timeout():
    proc = FakeProc(hang=True)
    pg = PG()
    s = VllmServer("m", "r", [], 8, popen=lambda c, **k: proc, get=lambda u, timeout=None: resp(),
                   sleep=lambda s: None, **pg.kw())
    with s:
        pass
    assert pg.calls == [(4242, signal.SIGINT), (4242, signal.SIGKILL)]


def test_stop_kills_group_even_if_parent_already_exited():
    proc = FakeProc(exit_after=1000)
    pg = PG()
    s = VllmServer("m", "r", [], 8, popen=lambda c, **k: proc,
                   get=lambda u, timeout=None: resp(), sleep=lambda s: None, **pg.kw())
    s.start()
    proc.returncode = 1  # parent crashed; EngineCore children may remain
    assert not s.alive()
    s.stop()
    assert pg.calls == [(4242, signal.SIGKILL)]


def test_stop_ignores_missing_group():
    proc = FakeProc()

    def gone(pgid, sig):
        raise ProcessLookupError

    s = VllmServer("m", "r", [], 8, popen=lambda c, **k: proc,
                   get=lambda u, timeout=None: resp(), sleep=lambda s: None, killpg=gone)
    s.start()
    s.stop()


def test_server_closes_log_if_popen_raises(tmp_path):
    def popen(cmd, **kw):
        raise OSError("no vllm")

    s = VllmServer("m", "r", [], 8, popen=popen, log_path=tmp_path / "v.log")
    with pytest.raises(OSError):
        s.start()
    assert s._log is None


def test_server_health_timeout_raises_and_stops():
    proc = FakeProc()
    pg = PG()
    t = iter(range(0, 10000, 1000))
    s = VllmServer("m", "r", [], 8, popen=lambda c, **k: proc,
                   get=lambda u, timeout=None: resp(503), sleep=lambda s: None,
                   clock=lambda: next(t), **pg.kw())
    with pytest.raises(RuntimeError, match="not healthy"):
        s.start()
    assert pg.calls == [(4242, signal.SIGINT), (4242, signal.SIGKILL)]


def test_server_process_exit_raises():
    proc = FakeProc(exit_after=0)
    s = VllmServer("m", "r", [], 8, popen=lambda c, **k: proc,
                   get=lambda u, timeout=None: resp(503), sleep=lambda s: None)
    with pytest.raises(RuntimeError, match="exited"):
        s.start()


def test_server_version_none_on_failure_and_log_file(tmp_path):
    def boom(url, timeout=None):
        raise ConnectionError

    seen = {}

    def popen(cmd, **kw):
        seen.update(kw)
        return FakeProc()

    s = VllmServer("m", "r", [], 8, popen=popen, get=boom, sleep=lambda s: None,
                   log_path=tmp_path / "logs" / "v.log", **PG().kw())
    assert s.version() is None
    s.start_log_only = True
    s._proc = FakeProc()
    s._get = lambda u, timeout=None: resp()
    s.start()
    s.stop()
    assert (tmp_path / "logs" / "v.log").exists()
    assert hasattr(seen["stdout"], "write")


def test_codecarbon_window_converts_kwh_to_joules():
    calls = []

    class T:
        def start_task(self, label):
            calls.append(label)

        def stop_task(self):
            return SimpleNamespace(gpu_energy=1.0, cpu_energy=0.5, ram_energy=0.25)

    w = CodeCarbonWindow(tracker_factory=T)
    w.start("cfg")
    out = w.stop()
    assert calls == ["cfg"]
    assert out == {"gpu_energy_J": 3.6e6, "cpu_energy_J": 1.8e6, "ram_energy_J": 0.9e6,
                   "modeled": ["cpu", "ram"]}


def test_server_enables_dev_mode_for_prefix_cache_reset(monkeypatch):
    monkeypatch.delenv("VLLM_SERVER_DEV_MODE", raising=False)
    seen = {}

    def popen(cmd, **kw):
        seen.update(kw)
        return FakeProc()

    s = VllmServer("m", "r", [], 8, popen=popen, get=lambda u, timeout=None: resp(200, {}),
                   sleep=lambda s: None, **PG().kw())
    with s:
        pass
    assert seen["env"]["VLLM_SERVER_DEV_MODE"] == "1"


def test_server_passes_extra_env_without_dropping_dev_mode(monkeypatch):
    monkeypatch.delenv("VLLM_SERVER_DEV_MODE", raising=False)
    seen = {}

    def popen(cmd, **kw):
        seen.update(kw)
        return FakeProc()

    s = VllmServer("m", "r", [], 8, popen=popen, get=lambda u, timeout=None: resp(200, {}),
                   sleep=lambda s: None, env={"VLLM_ENGINE_READY_TIMEOUT_S": "3600"}, **PG().kw())
    with s:
        pass
    assert seen["env"]["VLLM_ENGINE_READY_TIMEOUT_S"] == "3600"
    assert seen["env"]["VLLM_SERVER_DEV_MODE"] == "1"
