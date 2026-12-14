"""Stamping without the network: a local RFC 3161 server built with openssl, fake OpenTimestamps calendars."""

import shutil
import subprocess
from datetime import datetime, timedelta

import httpx
import pytest
from opentimestamps.core.notary import BitcoinBlockHeaderAttestation, PendingAttestation
from opentimestamps.core.timestamp import Timestamp

from eu_power_desk import stamp
from eu_power_desk.common import UTC


def test_sha256_known_value(tmp_path):
    p = tmp_path / "x.txt"
    p.write_bytes(b"abc")
    assert stamp.sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


REPLY = """Status info:
Status: Granted.
Status description: unspecified
Failure info: unspecified

TST info:
Version: 1
Policy OID: 2.16.840.1.114412.7.1
Hash Algorithm: sha256
Serial number: 0x1234
Time stamp: Dec  4 09:05:07{frac} 2026 GMT
Accuracy: unspecified
"""


@pytest.mark.parametrize("frac", ["", ".123"])
def test_gen_time_parsed(frac):
    assert stamp.parse_gen_time(REPLY.format(frac=frac)) == datetime(2026, 12, 4, 9, 5, 7, tzinfo=UTC)


def test_rejected_reply_is_refused():
    with pytest.raises(RuntimeError, match="not granted"):
        stamp.parse_gen_time(REPLY.format(frac="").replace("Granted.", "Rejection."))


def test_draft_preregistration_is_never_stamped(tmp_path, monkeypatch):
    monkeypatch.setattr(stamp, "PREREG_DIR", tmp_path / "prereg")
    (tmp_path / "prereg").mkdir()
    draft = tmp_path / "prereg" / "v1.yaml"
    draft.write_text("status: DRAFT\nversion: 1\n", encoding="utf-8")
    monkeypatch.setattr(stamp, "rfc3161", lambda *a, **k: pytest.fail("contacted a server for a draft"))
    with pytest.raises(RuntimeError, match="draft"):
        stamp.stamp(draft)
    draft.write_text("status: FROZEN\nversion: 1\n", encoding="utf-8")
    stamp.refuse_draft_prereg(draft)  # frozen: allowed
    other = tmp_path / "notes.txt"
    other.write_text("status: DRAFT", encoding="utf-8")
    stamp.refuse_draft_prereg(other)  # outside prereg/: allowed


# ---------------------------------------------------------------- RFC 3161 against a local server

def have_openssl():
    try:
        stamp.openssl()
        return True
    except RuntimeError:
        return False


def ssl_run(*args, cwd):
    subprocess.run([stamp.openssl(), *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def local_tsa(tmp_path):
    """A throwaway CA and timestamp server; returns (CA file, function query bytes -> reply bytes)."""
    if not have_openssl():
        pytest.skip("openssl not available")
    d = tmp_path / "tsa"
    d.mkdir()
    (d / "ext.cnf").write_text("basicConstraints=CA:FALSE\nkeyUsage=critical,digitalSignature\n"
                               "extendedKeyUsage=critical,timeStamping\n")
    (d / "serial").write_text("01\n")
    (d / "tsa.cnf").write_text(
        "[ tsa ]\ndefault_tsa = tsa1\n[ tsa1 ]\n"
        f"serial = {(d / 'serial').as_posix()}\nsigner_cert = {(d / 'tsa.crt').as_posix()}\n"
        f"signer_key = {(d / 'tsa.key').as_posix()}\nsigner_digest = sha256\ndefault_policy = 1.2.3.4.1\n"
        "digests = sha256\naccuracy = secs:1\ness_cert_id_alg = sha256\n")
    ssl_run("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "ca.key", "-out", "ca.crt", "-days", "2",
            "-subj", "/CN=Test CA", "-addext", "basicConstraints=critical,CA:TRUE",
            "-addext", "keyUsage=critical,keyCertSign", cwd=d)
    ssl_run("req", "-newkey", "rsa:2048", "-nodes", "-keyout", "tsa.key", "-out", "tsa.csr", "-subj", "/CN=Test TSA",
            cwd=d)
    ssl_run("x509", "-req", "-in", "tsa.csr", "-CA", "ca.crt", "-CAkey", "ca.key", "-CAcreateserial",
            "-out", "tsa.crt", "-days", "2", "-extfile", "ext.cnf", cwd=d)

    def reply(query: bytes) -> bytes:
        (d / "q.tsq").write_bytes(query)
        ssl_run("ts", "-reply", "-config", "tsa.cnf", "-queryfile", "q.tsq", "-out", "r.tsr", cwd=d)
        return (d / "r.tsr").read_bytes()

    return str(d / "ca.crt"), reply


def test_token_round_trip_and_tamper(tmp_path, local_tsa):
    ca, reply = local_tsa
    f = tmp_path / "forecast.csv"
    f.write_text("zone,q50\nDE-LU,80.0\n")
    seen = []

    def handler(request):
        seen.append(request.headers["content-type"])
        return httpx.Response(200, content=reply(request.content), headers={"content-type": "application/timestamp-reply"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        tsr = stamp.request_token(f, "local", "https://tsa.invalid/", client)
    assert seen == ["application/timestamp-query"] and tsr.name == "forecast.csv.local.tsr"
    t = stamp.verify_token(f, tsr, ca)
    assert abs(t - datetime.now(UTC)) < timedelta(minutes=2)

    f.write_text("zone,q50\nDE-LU,80.1\n")  # changed after stamping
    with pytest.raises(RuntimeError, match="verify"):
        stamp.verify_token(f, tsr, ca)


def test_token_from_another_ca_is_refused(tmp_path, local_tsa):
    _, reply = local_tsa
    f = tmp_path / "x.csv"
    f.write_text("a\n")
    with httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(200, content=reply(r.content), headers={"content-type": "application/timestamp-reply"}))) as c:
        tsr = stamp.request_token(f, "local", "https://tsa.invalid/", c)
    with pytest.raises(RuntimeError, match="verify"):
        stamp.verify_token(f, tsr, stamp.certifi.where())  # the public roots do not know our test CA


def test_error_page_is_not_taken_for_a_token(tmp_path, monkeypatch):
    if not have_openssl():
        pytest.skip("openssl not available")
    monkeypatch.setattr(stamp.time, "sleep", lambda s: None)
    f = tmp_path / "x.csv"
    f.write_text("a\n")
    with httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(500, text="<html>error</html>", headers={"content-type": "text/html"}))) as c:
        with pytest.raises(RuntimeError, match="HTTP 500"):
            stamp.request_token(f, "down", "https://tsa.invalid/", c)
    assert not list(tmp_path.glob("*.tsr")) and not list(tmp_path.glob("*.tsq"))


def test_one_server_down_does_not_stop_the_others(tmp_path, monkeypatch):
    f = tmp_path / "x.csv"
    f.write_text("a\n")
    t0 = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)

    def request(path, tsa, url, client):
        if tsa == "down":
            raise RuntimeError("down: no token after 3 tries (HTTP 500 text/html)")
        return path.with_name(f"{path.name}.{tsa}.tsr")

    monkeypatch.setattr(stamp, "request_token", request)
    monkeypatch.setattr(stamp, "verify_token", lambda path, tsr, ca: t0)
    monkeypatch.setattr(stamp, "cafile", lambda tsa, client=None: "ca.pem")
    monkeypatch.setattr(stamp, "ots_stamp", lambda path, log=None: 3)
    s = stamp.stamp(f, {"down": "u1", "up": "u2"})
    assert s["tsa_ok"] == ["up"] and list(s["tsa_failed"]) == ["down"] and s["first_gen_time"] == t0
    assert s["ots_calendars"] == 3 and s["sha256"] == stamp.sha256_file(f)


# ---------------------------------------------------------------- OpenTimestamps with fake calendars

class FakeCalendar:
    upgraded = []

    def __init__(self, url, user_agent=None):
        self.url = url

    def submit(self, digest, timeout=None):
        if "down" in self.url:
            raise OSError("calendar down")
        t = Timestamp(digest)
        t.attestations.add(PendingAttestation(self.url.replace("pool", "calendar")))
        return t

    def get_timestamp(self, commitment, timeout=None):
        FakeCalendar.upgraded.append(self.url)
        t = Timestamp(commitment)
        t.attestations.add(BitcoinBlockHeaderAttestation(912_345))
        return t


def test_ots_stamp_then_upgrade(tmp_path, monkeypatch):
    monkeypatch.setattr(stamp, "RemoteCalendar", FakeCalendar)
    FakeCalendar.upgraded = []
    f = tmp_path / "prereg.yaml"
    f.write_text("status: FROZEN\n")
    cals = ("https://a.pool.opentimestamps.org", "https://b.pool.opentimestamps.org", "https://down.example.org")
    assert stamp.ots_stamp(f, calendars=cals) == 2
    assert stamp.bitcoin_height(stamp.read_ots(f)) is None and stamp.ots_status(f).startswith("pending")
    assert stamp.confirmed_height(f) is None

    assert stamp.ots_upgrade(f) == 912_345
    assert stamp.confirmed_height(f) == 912_345 and stamp.ots_status(f) == "in Bitcoin block 912345"
    assert sorted(FakeCalendar.upgraded) == ["https://a.calendar.opentimestamps.org",
                                             "https://b.calendar.opentimestamps.org"]

    f.write_text("status: FROZEN\nchanged\n")
    assert stamp.confirmed_height(f) is None and "changed after stamping" in stamp.ots_status(f)


def test_ots_needs_two_calendars(tmp_path, monkeypatch):
    monkeypatch.setattr(stamp, "RemoteCalendar", FakeCalendar)
    f = tmp_path / "x.csv"
    f.write_text("a\n")
    with pytest.raises(RuntimeError, match="only 1 of 2"):
        stamp.ots_stamp(f, calendars=("https://a.pool.opentimestamps.org", "https://down.example.org"))
    assert not (tmp_path / "x.csv.ots").exists()


def test_upgrade_ignores_unknown_calendars(tmp_path, monkeypatch):
    class Rogue(FakeCalendar):
        def submit(self, digest, timeout=None):
            t = Timestamp(digest)
            t.attestations.add(PendingAttestation("https://calendar.evil.example"))
            return t

    monkeypatch.setattr(stamp, "RemoteCalendar", Rogue)
    FakeCalendar.upgraded = []
    f = tmp_path / "x.csv"
    f.write_text("a\n")
    stamp.ots_stamp(f, calendars=("https://one.example", "https://two.example"))
    assert stamp.ots_upgrade(f) is None and FakeCalendar.upgraded == []


@pytest.mark.parametrize("uri, ok", [
    ("https://alice.btc.calendar.opentimestamps.org", True),
    ("https://finney.calendar.eternitywall.com", True),
    ("https://btc.calendar.catallaxy.com", True),
    ("http://alice.btc.calendar.opentimestamps.org", False),  # not https
    ("https://calendar.opentimestamps.org.evil.example", False),
    ("https://evilcalendar.opentimestamps.org", False),
])
def test_upgrade_follows_only_known_calendars(uri, ok):
    assert stamp._trusted(uri) is ok


@pytest.mark.skipif(shutil.which("git") is None and shutil.which("openssl") is None, reason="no openssl")
def test_openssl_is_found():
    assert stamp.openssl()
