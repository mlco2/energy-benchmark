import pytest

from energy_benchmark.vllm_runner.location import assert_gpu, load_facility, probe


class FakeReader:
    def __init__(self, names):
        self.names = names

    def count(self):
        return len(self.names)

    def name(self, i):
        return self.names[i]


def raising_get(*a, **k):
    raise OSError("no network")


class Resp:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


def test_probe_reads_modal_env_and_survives_network_error():
    p = probe({"MODAL_REGION": "eu-north", "MODAL_CLOUD_PROVIDER": "CLOUD_PROVIDER_UNSPECIFIED"}, get=raising_get)
    assert p["modal_region"] == "eu-north" and p["egress_ip"] is None
    assert p["egress_asn"] is None and p["modal_task_id"] is None


def test_probe_reads_egress():
    calls = []

    def get(url, timeout):
        calls.append((url, timeout))
        return Resp({"ip": "1.2.3.4", "org": "AS59437 Northern Data AG", "hostname": "h.example"})

    p = probe({}, get=get)
    assert calls == [("https://ipinfo.io/json", 5)]
    assert (p["egress_ip"], p["egress_asn"], p["egress_rdns"]) == ("1.2.3.4", "AS59437 Northern Data AG", "h.example")


def test_probe_bad_json_never_raises():
    class Bad(Resp):
        def json(self):
            raise ValueError("x")

    p = probe({}, get=lambda url, timeout: Bad(None))
    assert p["egress_ip"] is None


def test_assert_gpu_rejects_h200():
    with pytest.raises(RuntimeError, match="H200"):
        assert_gpu(FakeReader(names=["NVIDIA H200"]), "NVIDIA H100 80GB HBM3")


def test_assert_gpu_rejects_no_gpu():
    with pytest.raises(RuntimeError, match="H100"):
        assert_gpu(FakeReader(names=[]), "NVIDIA H100 80GB HBM3")


def test_assert_gpu_accepts_match():
    assert_gpu(FakeReader(names=["NVIDIA H100 80GB HBM3"]), "NVIDIA H100 80GB HBM3")


def test_facility_file_has_required_fields():
    f = load_facility("facilities/modal-eu-north.yaml")
    assert f["pue"]["central"] == 1.15 and f["pue"]["upper"] == 1.2
    assert f["carbon_intensity_gco2_kwh"]["default"] == 28.1 and f["grid_zone"] == "NO2"


def test_load_facility_requires_version(tmp_path):
    p = tmp_path / "f.yaml"
    p.write_text("pue: 1\n")
    with pytest.raises(ValueError):
        load_facility(p)
