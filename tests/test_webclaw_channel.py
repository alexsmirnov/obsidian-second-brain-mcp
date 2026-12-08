import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mcps.webclaw.channel import BridgeChannel, BridgeProtocolError, parse_bridge_key
from mcps.webclaw.protocol import type_text_timeout

KEY = bytes.fromhex("42" * 32)
OTHER_KEY = bytes.fromhex("24" * 32)
VECTORS = Path(__file__).parent / "fixtures/webclaw_channel_vectors.json"


@pytest.fixture(scope="module")
def vectors() -> dict[str, Any]:
    return json.loads(VECTORS.read_text())


def replay(values: list[str]) -> Callable[[int], bytes]:
    """Random source that returns recorded values and checks the requested size."""
    queue = iter(values)

    def draw(length: int) -> bytes:
        value = bytes.fromhex(next(queue))
        assert len(value) == length
        return value

    return draw


def frames(hex_frames: list[str]) -> list[bytes]:
    return [bytes.fromhex(frame) for frame in hex_frames]


def pair(server: BridgeChannel, extension: BridgeChannel) -> None:
    nonce = extension.opening_frame()
    assert nonce is not None
    proof = server.receive(nonce).reply
    assert proof is not None
    confirmation = extension.receive(proof).reply
    assert confirmation is not None
    reply = server.receive(confirmation).reply
    assert reply is not None
    extension.receive(reply)


def test_server_channel_reproduces_typescript_frames(vectors: dict[str, Any]) -> None:
    # Arrange
    server = BridgeChannel("server", KEY, replay(vectors["server"]["random_hex"]))
    from_extension = frames(vectors["extension"]["sent_hex"])
    from_server = frames(vectors["server"]["sent_hex"])

    # Act
    proof = server.receive(from_extension[0])
    confirmed = server.receive(from_extension[1])
    sealed = server.seal(vectors["messages"]["server_to_extension"])
    received = server.receive(from_extension[2])

    # Assert
    assert proof.reply == from_server[0]
    assert not proof.ready
    assert confirmed.reply == from_server[1]
    assert confirmed.ready
    assert server.ready
    assert sealed == from_server[2]
    assert received.message == vectors["messages"]["extension_to_server"]


def test_extension_channel_reproduces_typescript_frames(
    vectors: dict[str, Any],
) -> None:
    # Arrange
    extension = BridgeChannel(
        "extension", KEY, replay(vectors["extension"]["random_hex"])
    )
    from_extension = frames(vectors["extension"]["sent_hex"])
    from_server = frames(vectors["server"]["sent_hex"])

    # Act
    opening = extension.opening_frame()
    proof = extension.receive(from_server[0])
    confirmed = extension.receive(from_server[1])
    received = extension.receive(from_server[2])
    sealed = extension.seal(vectors["messages"]["extension_to_server"])

    # Assert
    assert opening == from_extension[0]
    assert proof.reply == from_extension[1]
    assert not proof.ready
    assert confirmed.ready
    assert confirmed.reply is None
    assert extension.ready
    assert received.message == vectors["messages"]["server_to_extension"]
    assert sealed == from_extension[2]


def test_wrong_key_fails_handshake() -> None:
    # Arrange
    server = BridgeChannel("server", KEY)
    extension = BridgeChannel("extension", OTHER_KEY)
    nonce = extension.opening_frame()
    assert nonce is not None
    proof = server.receive(nonce).reply
    assert proof is not None

    # Act / Assert
    with pytest.raises(BridgeProtocolError):
        extension.receive(proof)
    assert not server.ready
    assert not extension.ready


@pytest.mark.parametrize("size", [20, 31, 33, 65])
def test_server_rejects_bad_handshake_frames(size: int) -> None:
    with pytest.raises(BridgeProtocolError):
        BridgeChannel("server", KEY).receive(os.urandom(size))


@pytest.mark.parametrize("fault", ["tampered", "replayed"])
def test_tampered_or_replayed_message_fails(fault: str) -> None:
    # Arrange
    server = BridgeChannel("server", KEY)
    extension = BridgeChannel("extension", KEY)
    pair(server, extension)
    frame = extension.seal({"id": "1", "type": "response"})

    # Act
    if fault == "tampered":
        damaged = bytearray(frame)
        damaged[-1] ^= 1
        frame = bytes(damaged)
    else:
        server.receive(frame)

    # Assert
    with pytest.raises(BridgeProtocolError):
        server.receive(frame)


@pytest.mark.parametrize("fault", ["wrong_direction", "truncated"])
def test_rejects_frame_sealed_for_wrong_direction_or_sequence(
    vectors: dict[str, Any], fault: str
) -> None:
    # Arrange
    server = BridgeChannel("server", KEY, replay(vectors["server"]["random_hex"]))
    from_extension = frames(vectors["extension"]["sent_hex"])
    from_server = frames(vectors["server"]["sent_hex"])
    server.receive(from_extension[0])
    server.receive(from_extension[1])
    frame = from_server[2] if fault == "wrong_direction" else from_extension[2][:-1]

    # Act / Assert
    with pytest.raises(BridgeProtocolError):
        server.receive(frame)


def test_seal_before_ready_raises() -> None:
    with pytest.raises(BridgeProtocolError):
        BridgeChannel("server", KEY).seal({})


def test_parse_bridge_key() -> None:
    assert parse_bridge_key("42" * 32) == bytes([0x42]) * 32
    with pytest.raises(ValueError) as error:
        parse_bridge_key("not-a-key-zzz")
    assert "not-a-key-zzz" not in str(error.value)


@pytest.mark.parametrize(
    "text, press_keys, expected",
    [
        ("abc", False, None),
        ("a,b", False, None),
        ("a\nb", False, 10.0 + 5.0 + 0.25),
        ("a,b\tc", True, 10.0 + 5.0 + 2 * 0.25 + 6.0),
        ("a\r\nb", True, 10.0 + 5.25 + 6.0),
    ],
)
def test_type_text_timeout(
    text: str, press_keys: bool, expected: float | None
) -> None:
    assert type_text_timeout(text, press_keys) == expected
