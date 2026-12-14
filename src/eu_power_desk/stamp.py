"""Proof that a file existed before a deadline: RFC 3161 tokens from several timestamp servers, plus OpenTimestamps.

- RFC 3161: a timestamp server signs the file's SHA-256 with its clock time (`genTime`), seconds after the
  request. That is the on-time proof for daily forecasts (decision 11:30 Berlin D-1). Several servers are
  asked because any one can be down (freeTSA returned HTTP 500 on 2026-12-14); one verified token in time
  is enough. Tokens are checked with `openssl ts -verify`: freeTSA against its root certificate (pinned by
  fingerprint below), the commercial servers against the Mozilla bundle that ships with certifi.
- OpenTimestamps: the hash goes to public calendars, which anchor it in Bitcoin within a few hours
  (`upgrade` fetches the proof). Used for the pre-registration, whose stamp must be in a Bitcoin block
  before the test window opens (scoring.assert_test_locked). The Bitcoin block itself is not checked
  against a node here; `ots verify` on any machine with a node does that.

Files written next to the stamped file: <name>.<tsa>.tsr (one per server that answered) and <name>.ots.

Run: uv run python -m eu_power_desk.stamp FILE...            stamp files (RFC 3161 + OTS)
     uv run python -m eu_power_desk.stamp --upgrade FILE...  fetch Bitcoin proofs for FILE.ots
     uv run python -m eu_power_desk.stamp --verify FILE...   check the tokens and OTS proofs of FILE
A draft pre-registration (`status: DRAFT` in prereg/*.yaml) is refused: stamping it would open the test window.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import shutil
import ssl
import subprocess
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import certifi
import httpx
from opentimestamps.calendar import RemoteCalendar
from opentimestamps.core.notary import BitcoinBlockHeaderAttestation, PendingAttestation
from opentimestamps.core.op import OpAppend, OpSHA256
from opentimestamps.core.serialize import StreamDeserializationContext, StreamSerializationContext
from opentimestamps.core.timestamp import DetachedTimestampFile, Timestamp

from .common import DATA, ROOT, USER_AGENT, UTC, redact, setup_logging, write_bytes_atomic

TSAS = {
    "freetsa": "https://freetsa.org/tsr",
    "digicert": "http://timestamp.digicert.com",
    "sectigo": "http://timestamp.sectigo.com",
}
# freeTSA root certificate (valid to 2041), checked by SHA-256 fingerprint before it is trusted.
FREETSA_CA_URL = "https://freetsa.org/files/cacert.pem"
FREETSA_CA_SHA256 = "a6379e7cecc05faa3cbf076013d745e327bbbaa38c0b9af22469d4701d18aabc"
FREETSA_CA = DATA / "stamp" / "freetsa_cacert.pem"
OTS_CALENDARS = (
    "https://a.pool.opentimestamps.org",
    "https://b.pool.opentimestamps.org",
    "https://a.pool.eternitywall.com",
    "https://ots.btc.catallaxy.com",
)
# Calendars whose pending attestations we follow on upgrade (the whitelist of the official ots client).
OTS_TRUSTED = (".calendar.opentimestamps.org", ".calendar.eternitywall.com", ".calendar.catallaxy.com")
PREREG_DIR = ROOT / "prereg"
DRAFT = "status: DRAFT"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def refuse_draft_prereg(path: Path) -> None:
    """Stamping a draft pre-registration would unlock the test window: refuse it."""
    path = Path(path).resolve()
    if PREREG_DIR.resolve() in path.parents and DRAFT in path.read_text(encoding="utf-8", errors="replace"):
        raise RuntimeError(f"{path.name} is still a draft ('{DRAFT}'): freeze it before stamping")


# ---------------------------------------------------------------- RFC 3161

def openssl() -> str:
    """openssl on PATH, else the copy that ships with Git for Windows."""
    found = shutil.which("openssl")
    if found:
        return found
    git = shutil.which("git")
    if git:
        base = Path(git).resolve().parents[1]
        for sub in ("ucrt64", "mingw64", "usr"):
            exe = base / sub / "bin" / "openssl.exe"
            if exe.exists():
                return str(exe)
    raise RuntimeError("openssl not found (install it, or Git for Windows which ships it)")


def _run(*args: str) -> str:
    r = subprocess.run([openssl(), *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"openssl {args[0]} {args[1]} failed: {(r.stderr or r.stdout).strip()[:300]}")
    return r.stdout


_GEN_TIME = re.compile(r"^Time stamp: (\w{3}) +(\d{1,2}) (\d{2}:\d{2}:\d{2})(?:\.\d+)? (\d{4}) GMT", re.M)


def parse_gen_time(reply_text: str) -> datetime:
    """genTime from the text of `openssl ts -reply -text`; refuses replies that were not granted."""
    if not re.search(r"^Status: Granted", reply_text, re.M):
        raise RuntimeError("timestamp reply was not granted")
    m = _GEN_TIME.search(reply_text)
    if not m:
        raise RuntimeError("no 'Time stamp:' line in the timestamp reply")
    mon, day, hms, year = m.groups()
    return datetime.strptime(f"{year} {mon} {int(day):02d} {hms}", "%Y %b %d %H:%M:%S").replace(tzinfo=UTC)


def cafile(tsa: str, client: httpx.Client | None = None) -> str:
    if tsa != "freetsa":
        return certifi.where()
    if not FREETSA_CA.exists():
        r = (client or httpx).get(FREETSA_CA_URL, timeout=30)
        r.raise_for_status()
        write_bytes_atomic(FREETSA_CA, r.content)
    der = ssl.PEM_cert_to_DER_cert(FREETSA_CA.read_text(encoding="ascii"))
    if hashlib.sha256(der).hexdigest() != FREETSA_CA_SHA256:
        FREETSA_CA.unlink()
        raise RuntimeError("freeTSA root certificate does not match the pinned fingerprint")
    return str(FREETSA_CA)


def verify_token(path: Path, tsr: Path, ca: str) -> datetime:
    """Check the token signs this file's hash and chains to `ca`; return its genTime (UTC)."""
    _run("ts", "-verify", "-data", str(path), "-in", str(tsr), "-CAfile", ca)
    return parse_gen_time(_run("ts", "-reply", "-in", str(tsr), "-text"))


def request_token(path: Path, tsa: str, url: str, client: httpx.Client, tries: int = 3) -> Path:
    """Ask one server for a token on `path`; write <path>.<tsa>.tsr and return its path."""
    tsq = path.with_name(f"{path.name}.{tsa}.tsq")
    _run("ts", "-query", "-data", str(path), "-sha256", "-cert", "-out", str(tsq))
    query = tsq.read_bytes()
    tsq.unlink()
    last = ""
    for attempt in range(1, tries + 1):
        try:
            r = client.post(url, content=query, headers={"Content-Type": "application/timestamp-query"})
            if r.status_code == 200 and "timestamp-reply" in r.headers.get("content-type", ""):
                out = path.with_name(f"{path.name}.{tsa}.tsr")
                write_bytes_atomic(out, r.content)
                return out
            last = f"HTTP {r.status_code} {r.headers.get('content-type', '')}"
        except httpx.HTTPError as e:
            last = redact(f"{type(e).__name__}: {e}")
        if attempt < tries:
            time.sleep(2 * attempt)
    raise RuntimeError(f"{tsa}: no token after {tries} tries ({last})")


def rfc3161(path: Path, tsas: dict[str, str] = TSAS, log=None) -> dict[str, dict]:
    """Tokens from every server in `tsas`. Returns {tsa: {"gen_time": datetime} or {"error": str}}."""
    out: dict[str, dict] = {}
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True) as client:
        for tsa, url in tsas.items():
            try:
                tsr = request_token(path, tsa, url, client)
                out[tsa] = {"gen_time": verify_token(path, tsr, cafile(tsa, client))}
            except Exception as e:  # one server down must not stop the others
                out[tsa] = {"error": redact(str(e))[:300]}
                path.with_name(f"{path.name}.{tsa}.tsr").unlink(missing_ok=True)
            if log:
                log.info("stamp %s %s: %s", path.name, tsa, out[tsa])
    return out


def verify_tokens(path: Path) -> dict[str, datetime]:
    """genTime of every token next to `path` that verifies (tokens that fail raise)."""
    found = {}
    for tsr in sorted(path.parent.glob(f"{path.name}.*.tsr")):
        tsa = tsr.name[len(path.name) + 1:-len(".tsr")]
        found[tsa] = verify_token(path, tsr, cafile(tsa))
    return found


# ---------------------------------------------------------------- OpenTimestamps

def _write_ots(f, out: Path) -> None:
    buf = io.BytesIO()
    f.serialize(StreamSerializationContext(buf))
    write_bytes_atomic(out, buf.getvalue())


def read_ots(path: Path):
    """The proof in <path>.ots, checked to commit to path's current SHA-256."""
    with open(path.with_name(path.name + ".ots"), "rb") as fh:
        f = DetachedTimestampFile.deserialize(StreamDeserializationContext(fh))
    if f.file_digest.hex() != sha256_file(path):
        raise RuntimeError(f"{path.name}.ots does not match {path.name} (the file changed after stamping)")
    return f


def ots_stamp(path: Path, calendars=OTS_CALENDARS, min_calendars: int = 2, timeout: float = 20, log=None) -> int:
    """Submit path's hash to the calendars; write <path>.ots. Returns how many calendars accepted it."""
    digest = bytes.fromhex(sha256_file(path))
    f = DetachedTimestampFile(OpSHA256(), Timestamp(digest))
    nonce = f.timestamp.ops.add(OpAppend(os.urandom(16)))  # hides the file hash from the calendars
    merkle = nonce.ops.add(OpSHA256())
    accepted = 0
    for url in calendars:
        try:
            merkle.merge(RemoteCalendar(url, user_agent=USER_AGENT).submit(merkle.msg, timeout=timeout))
            accepted += 1
        except Exception as e:
            if log:
                log.warning("ots %s: %s", url, redact(str(e))[:200])
    if accepted < min_calendars:
        raise RuntimeError(f"only {accepted} of {len(calendars)} OTS calendars accepted {path.name}")
    _write_ots(f, path.with_name(path.name + ".ots"))
    return accepted


def _nodes(ts):
    yield ts
    for child in ts.ops.values():
        yield from _nodes(child)


def _trusted(uri: str) -> bool:
    u = urlparse(uri)
    return u.scheme == "https" and any((u.hostname or "").endswith(t) for t in OTS_TRUSTED)


def bitcoin_height(f) -> int | None:
    """Lowest Bitcoin block height attested in a proof, or None while it is still pending."""
    heights = [a.height for _, a in f.timestamp.all_attestations()
               if isinstance(a, BitcoinBlockHeaderAttestation)]
    return min(heights) if heights else None


def ots_upgrade(path: Path, timeout: float = 20, log=None) -> int | None:
    """Fetch completed proofs from the calendars into <path>.ots. Returns the Bitcoin height, or None."""
    f = read_ots(path)
    if bitcoin_height(f) is not None:
        return bitcoin_height(f)
    changed = False
    for node in list(_nodes(f.timestamp)):
        for att in list(node.attestations):
            if not isinstance(att, PendingAttestation) or not _trusted(att.uri):
                continue
            try:
                node.merge(RemoteCalendar(att.uri, user_agent=USER_AGENT).get_timestamp(node.msg, timeout=timeout))
                changed = True
            except Exception as e:  # not confirmed yet (404) or calendar down: try again later
                if log:
                    log.info("ots upgrade %s via %s: %s", path.name, att.uri, redact(str(e))[:120])
    if changed:
        _write_ots(f, path.with_name(path.name + ".ots"))
    return bitcoin_height(f)


def ots_status(path: Path) -> str:
    try:
        f = read_ots(path)
    except FileNotFoundError:
        return "missing"
    except Exception as e:
        return f"invalid ({redact(str(e))[:120]})"
    height = bitcoin_height(f)
    return f"in Bitcoin block {height}" if height else "pending (run --upgrade in a few hours)"


def confirmed_height(path: Path) -> int | None:
    """Bitcoin height of path's .ots proof if it exists, matches the file and is confirmed; else None."""
    try:
        return bitcoin_height(read_ots(path))
    except Exception:  # missing, unreadable or not matching: stays locked
        return None


# ---------------------------------------------------------------- one call for both

def stamp(path: Path, tsas: dict[str, str] = TSAS, ots: bool = True, log=None) -> dict:
    """RFC 3161 tokens from every server plus an OTS proof. Returns a summary for the decision log."""
    path = Path(path)
    refuse_draft_prereg(path)
    tokens = rfc3161(path, tsas, log)
    times = sorted(t["gen_time"] for t in tokens.values() if "gen_time" in t)
    calendars = 0
    if ots:
        try:
            calendars = ots_stamp(path, log=log)
        except Exception as e:
            if log:
                log.warning("ots %s: %s", path.name, redact(str(e))[:200])
    return {
        "sha256": sha256_file(path),
        "first_gen_time": times[0] if times else None,
        "tsa_ok": sorted(k for k, v in tokens.items() if "gen_time" in v),
        "tsa_failed": {k: v["error"] for k, v in tokens.items() if "error" in v},
        "ots_calendars": calendars,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="RFC 3161 + OpenTimestamps stamps for files")
    p.add_argument("files", nargs="+", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--upgrade", action="store_true", help="fetch Bitcoin proofs for existing .ots files")
    g.add_argument("--verify", action="store_true", help="check existing tokens and proofs")
    a = p.parse_args()
    log = setup_logging("stamp")
    for path in a.files:
        if a.upgrade:
            log.info("REPORT %s: bitcoin height %s", path.name, ots_upgrade(path, log=log) or "pending")
        elif a.verify:
            tokens = verify_tokens(path)
            log.info("REPORT %s sha256 %s", path.name, sha256_file(path))
            for tsa, t in tokens.items():
                log.info("REPORT   %s token OK, genTime %s", tsa, t.isoformat())
            log.info("REPORT   ots: %s", ots_status(path))
        else:
            s = stamp(path, log=log)
            log.info("REPORT %s: sha256 %s, tokens %s (first genTime %s), failed %s, ots calendars %d",
                     path.name, s["sha256"], s["tsa_ok"], s["first_gen_time"], list(s["tsa_failed"]),
                     s["ots_calendars"])


if __name__ == "__main__":
    main()
