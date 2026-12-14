"""Shared test helpers."""

from pathlib import Path

import pytest
from opentimestamps.core.notary import BitcoinBlockHeaderAttestation, PendingAttestation
from opentimestamps.core.op import OpSHA256
from opentimestamps.core.timestamp import DetachedTimestampFile, Timestamp

from eu_power_desk import scoring, stamp


def write_ots(path: Path, height: int | None = 900_000) -> None:
    """A synthetic .ots proof for `path`: in Bitcoin block `height`, or pending if height is None."""
    f = DetachedTimestampFile(OpSHA256(), Timestamp(bytes.fromhex(stamp.sha256_file(path))))
    att = PendingAttestation("https://alice.btc.calendar.opentimestamps.org") if height is None \
        else BitcoinBlockHeaderAttestation(height)
    f.timestamp.attestations.add(att)
    stamp._write_ots(f, path.with_name(path.name + ".ots"))


@pytest.fixture
def unlocked_test_window(tmp_path, monkeypatch):
    """A frozen pre-registration with a Bitcoin-confirmed proof: the test window opens."""
    prereg = tmp_path / "v1.yaml"
    prereg.write_text("status: FROZEN\n", encoding="utf-8")
    write_ots(prereg)
    monkeypatch.setattr(scoring, "PREREG", prereg)
    return prereg
