import pathlib

from click.testing import CliRunner

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_bench_cli():
    # Same mechanism as cli.py: compile + eval into a namespace.
    fn = ROOT / "commands" / "bench.py"
    ns: dict = {}
    eval(compile(fn.read_text(), str(fn), "exec"), ns, ns)
    return ns["cli"]


def test_dry_run_lists_configs(monkeypatch):
    # bench.py imports Settings, which requires this var (normally from .env)
    monkeypatch.setenv("LLAMA_CPP_LOAD_OPTIONS", "{}")
    bench_cli = _load_bench_cli()
    res = CliRunner().invoke(
        bench_cli, ["vllm", str(ROOT / "benchmarks/vllm/pilot-lfm2.5-24b-a2b.yaml"), "--dry-run"]
    )
    assert res.exit_code == 0, res.output
    assert "batch-b64-i1024-o512-r2" in res.output
    lines = [l for l in res.output.splitlines() if l.strip()]
    assert all(len(l.split(None, 1)) == 2 for l in lines)
