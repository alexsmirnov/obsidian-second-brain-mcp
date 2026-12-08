"""Paired AES-GCM channel spoken by the WebClaw Chrome extension.

The channel does no I/O: callers feed it received frames and send the frames it
returns. Both roles exist so tests can play the extension.

Pairing, with ``session = extension_nonce + server_challenge``:

1. The extension sends its 32-byte nonce.
2. The server answers with its challenge, sealed under the proof label.
3. The extension sends an empty sealed frame (sequence 0).
4. The server sends an empty sealed frame (sequence 0) and is ready.
5. The extension opens that frame and is ready.

Every later frame is sealed with the sender's role and a per-direction
sequence number, so replayed, reordered or reflected frames fail to open.
"""

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

Role = Literal["server", "extension"]

CHALLENGE_BYTES = 32
IV_BYTES = 12
TAG_BYTES = 16
MAX_FRAME_BYTES = 64 * 1024 * 1024
MAX_PAIRING_FRAME_BYTES = 64
_PROOF_LABEL = b"webclaw:v1:proof"
_KEY_PATTERN = re.compile(r"[0-9a-fA-F]{64}")


class BridgeProtocolError(Exception):
    """The peer broke the pairing or framing rules; the channel is unusable."""


@dataclass(frozen=True)
class ChannelEvent:
    """What one received frame produced."""

    reply: bytes | None = None
    ready: bool = False
    message: Any = None


def parse_bridge_key(secret: str) -> bytes:
    """Turn the 64-character hex pairing key into 32 raw bytes."""
    if not _KEY_PATTERN.fullmatch(secret):
        raise ValueError("WEBCLAW_BRIDGE_KEY must be a 64-character hex pairing key")
    return bytes.fromhex(secret)


class BridgeChannel:
    def __init__(
        self,
        role: Role,
        key: bytes,
        random_bytes: Callable[[int], bytes] = os.urandom,
    ) -> None:
        self._role: Role = role
        self._peer: Role = "extension" if role == "server" else "server"
        self._aead = AESGCM(key)
        self._random_bytes = random_bytes
        self._challenge = random_bytes(CHALLENGE_BYTES)
        self._session: bytes | None = None
        self._sent = 0
        self._received = 0
        self._ready = False
        self._failed = False

    @property
    def ready(self) -> bool:
        return self._ready

    def opening_frame(self) -> bytes | None:
        """First frame the extension sends; the server sends none."""
        return self._challenge if self._role == "extension" else None

    def receive(self, frame: bytes) -> ChannelEvent:
        if self._failed:
            raise BridgeProtocolError("Bridge channel is closed")
        try:
            return self._receive(frame)
        except (InvalidTag, ValueError) as error:
            self._failed = True
            raise BridgeProtocolError("Bridge frame verification failed") from error
        except BridgeProtocolError:
            self._failed = True
            raise

    def seal(self, message: Any) -> bytes:
        if not self._ready:
            raise BridgeProtocolError("Bridge channel is not ready")
        payload = json.dumps(message, separators=(",", ":"), ensure_ascii=False)
        data = payload.encode()
        if len(data) + IV_BYTES + TAG_BYTES > MAX_FRAME_BYTES:
            raise BridgeProtocolError("Bridge frame too large")
        frame = self._seal(data, self._context(self._role, self._sent))
        self._sent += 1
        return frame

    def _receive(self, frame: bytes) -> ChannelEvent:
        if not IV_BYTES + TAG_BYTES <= len(frame) <= MAX_FRAME_BYTES:
            raise BridgeProtocolError("Invalid bridge frame length")
        if self._ready:
            plaintext = self._open_next(frame)
            return ChannelEvent(message=json.loads(plaintext.decode()))
        if len(frame) > MAX_PAIRING_FRAME_BYTES:
            raise BridgeProtocolError("Invalid pairing frame length")
        if self._session is None:
            return self._answer_opening(frame)
        return self._confirm(frame)

    def _answer_opening(self, frame: bytes) -> ChannelEvent:
        if self._role == "server":
            if len(frame) != CHALLENGE_BYTES:
                raise BridgeProtocolError("Invalid bridge challenge")
            self._session = frame + self._challenge
            proof = self._seal(self._challenge, _PROOF_LABEL + frame)
            return ChannelEvent(reply=proof)

        server_nonce = self._open(frame, _PROOF_LABEL + self._challenge)
        if len(server_nonce) != CHALLENGE_BYTES:
            raise BridgeProtocolError("Invalid server proof")
        self._session = self._challenge + server_nonce
        confirmation = self._seal(b"", self._context("extension", self._sent))
        self._sent += 1
        return ChannelEvent(reply=confirmation)

    def _confirm(self, frame: bytes) -> ChannelEvent:
        if self._open_next(frame):
            raise BridgeProtocolError("Invalid pairing confirmation")
        reply = None
        if self._role == "server":
            reply = self._seal(b"", self._context("server", self._sent))
            self._sent += 1
        self._ready = True
        return ChannelEvent(reply=reply, ready=True)

    def _context(self, role: Role, sequence: int) -> bytes:
        if self._session is None:
            raise BridgeProtocolError("Invalid bridge session")
        return f"webclaw:v1:{role}:{sequence}:".encode() + self._session

    def _open_next(self, frame: bytes) -> bytes:
        plaintext = self._open(frame, self._context(self._peer, self._received))
        self._received += 1
        return plaintext

    def _seal(self, payload: bytes, additional_data: bytes) -> bytes:
        iv = self._random_bytes(IV_BYTES)
        return iv + self._aead.encrypt(iv, payload, additional_data)

    def _open(self, frame: bytes, additional_data: bytes) -> bytes:
        return self._aead.decrypt(frame[:IV_BYTES], frame[IV_BYTES:], additional_data)
