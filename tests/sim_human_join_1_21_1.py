"""Minimal Minecraft 1.21.1 (protocol 767) offline-mode player client for testing Hyperbolic Time Chamber auto-speed."""

from __future__ import annotations

import argparse
import socket
import struct
import time
import uuid
import zlib


def pack_varint(val: int) -> bytes:
    out = bytearray()
    val &= 0xFFFFFFFF
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def read_varint_sock(sock: socket.socket) -> int:
    num_read = 0
    result = 0
    while True:
        raw = sock.recv(1)
        if not raw:
            raise EOFError('Socket closed')
        byte = raw[0]
        result |= (byte & 0x7F) << (7 * num_read)
        num_read += 1
        if num_read > 5:
            raise ValueError('VarInt too big')
        if (byte & 0x80) == 0:
            break
    return result


def read_varint_buf(buf: bytes, offset: int = 0) -> tuple[int, int]:
    num_read = 0
    result = 0
    while True:
        byte = buf[offset]
        offset += 1
        result |= (byte & 0x7F) << (7 * num_read)
        num_read += 1
        if (byte & 0x80) == 0:
            break
    return result, offset


def recv_exact(sock: socket.socket, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        chunk = sock.recv(n - len(out))
        if not chunk:
            raise EOFError('Socket closed')
        out.extend(chunk)
    return bytes(out)


def pack_string(s: str) -> bytes:
    b = s.encode('utf-8')
    return pack_varint(len(b)) + b


class McConn:
    def __init__(self, host: str, port: int) -> None:
        self.sock = socket.create_connection((host, port), timeout=10.0)
        self.sock.settimeout(10.0)
        self.threshold = -1

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass

    def send_packet(self, pid: int, data: bytes = b'') -> None:
        inner = pack_varint(pid) + data
        if self.threshold >= 0:
            if len(inner) >= self.threshold:
                comp = zlib.compress(inner)
                body = pack_varint(len(inner)) + comp
            else:
                body = pack_varint(0) + inner
            self.sock.sendall(pack_varint(len(body)) + body)
        else:
            self.sock.sendall(pack_varint(len(inner)) + inner)

    def recv_packet(self) -> tuple[int, bytes]:
        pkt_len = read_varint_sock(self.sock)
        raw = recv_exact(self.sock, pkt_len)
        if self.threshold >= 0:
            data_len, off = read_varint_buf(raw, 0)
            payload = zlib.decompress(raw[off:]) if data_len > 0 else raw[off:]
        else:
            payload = raw
        pid, off = read_varint_buf(payload, 0)
        return pid, payload[off:]


def run_sim_player(host: str, port: int, username: str, hold_sec: float) -> None:
    conn = McConn(host, port)
    try:
        # 1) Handshake (protocol 767 = MC 1.21.1, next state 2 = Login)
        hs = pack_varint(767) + pack_string(host) + struct.pack('>H', port) + pack_varint(2)
        conn.send_packet(0x00, hs)
        # 2) Login Start (1.21.1: username + offline UUID)
        offline_uuid = uuid.uuid3(uuid.NAMESPACE_DNS, f'OfflinePlayer:{username}')
        conn.send_packet(0x00, pack_string(username) + offline_uuid.bytes)

        # Login phase
        while True:
            pid, data = conn.recv_packet()
            if pid == 0x03:  # Set Compression
                conn.threshold, _ = read_varint_buf(data, 0)
            elif pid == 0x02:  # Login Success
                conn.send_packet(0x03)  # Login Acknowledged -> Configuration
                break
            elif pid == 0x00:  # Disconnect
                raise RuntimeError(f'Disconnected during login: {data!r}')

        # Configuration phase (1.21.1 protocol 767)
        while True:
            pid, data = conn.recv_packet()
            if pid == 0x04:  # Clientbound Keep Alive (config)
                conn.send_packet(0x04, data)
            elif pid == 0x05:  # Clientbound Ping (config) -> Serverbound Pong (0x05)
                conn.send_packet(0x05, data)
            elif pid == 0x0E:  # Clientbound Known Packs -> reply empty known packs (0x07)
                conn.send_packet(0x07, pack_varint(0))
            elif pid == 0x03:  # Finish Configuration -> reply Ack Finish Config (0x03)
                conn.send_packet(0x03)
                break
            elif pid == 0x02:  # Disconnect (config)
                raise RuntimeError(f'Disconnected during config: {data!r}')

        print(f'[sim_human] {username} entered PLAY state! Holding for {hold_sec:.1f}s...', flush=True)
        conn.sock.settimeout(0.5)
        t_end = time.monotonic() + hold_sec
        while time.monotonic() < t_end:
            try:
                pid, data = conn.recv_packet()
                if pid == 0x26:  # Play Clientbound Keep Alive (1.21.1 = 0x26) -> Serverbound 0x18
                    conn.send_packet(0x18, data)
            except socket.timeout:
                continue
        print(f'[sim_human] {username} disconnecting cleanly.', flush=True)
    finally:
        conn.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=25565)
    ap.add_argument('--username', default='HumanTester')
    ap.add_argument('--hold-sec', type=float, default=10.0)
    args = ap.parse_args()
    run_sim_player(args.host, args.port, args.username, args.hold_sec)


if __name__ == '__main__':
    main()
