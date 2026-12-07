"""Drain one Regimex API listener at a time through the HAProxy Runtime API."""

from __future__ import annotations

import csv
import io
import ipaddress
import os
import socket
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

SERVERS = {"api": "api-a", "api-standby": "api-b"}


class Balancer:
    def __init__(self, path: Path, timeout: int) -> None:
        self.path = path
        self.timeout = timeout

    @contextmanager
    def lock(self) -> Iterator[None]:
        import fcntl

        # A directory inode survives socket replacement when HAProxy reloads.
        directory = os.open(self.path.resolve().parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("Another API rollout holds the HAProxy directory lock.") from None
            yield
        finally:
            os.close(directory)

    def command(self, command: str) -> str:
        deadline = time.monotonic() + min(self.timeout, 5)
        limit = 1024 * 1024
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(min(self.timeout, 5))
            client.connect(str(self.path))
            client.sendall((command + "\n").encode("ascii"))
            client.shutdown(socket.SHUT_WR)
            data = bytearray()
            while len(data) <= limit:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("HAProxy did not finish its runtime reply in time.")
                client.settimeout(remaining)
                chunk = client.recv(min(65536, limit + 1 - len(data)))
                if not chunk:
                    return data.decode().strip()
                data.extend(chunk)
        raise ValueError("The HAProxy statistics response exceeded 1 MiB.")

    def servers(self) -> dict[str, dict[str, str]]:
        deadline = time.monotonic() + min(self.timeout, 5)
        while True:
            reply = self.command("show stat")
            rows = csv.reader(io.StringIO(reply.removeprefix("# ")))
            result: dict[str, dict[str, str]] = {}
            required = ("status", "scur", "qcur", "weight", "check_status", "check_code", "addr")
            columns = next(rows, [])
            if any(columns.count(field) != 1 for field in ("pxname", "svname", *required)):
                raise ValueError("HAProxy statistics must identify each required column once.")
            for values in rows:
                fields = dict(zip(columns, values, strict=False))
                name = fields.get("svname")
                if (
                    fields.get("pxname") != "regimex_api"
                    or name is None
                    or name not in SERVERS.values()
                ):
                    continue
                if name in result or any(field not in fields for field in required):
                    raise ValueError(f"Incomplete or duplicate HAProxy statistics for {name}.")
                result[name] = fields
            if set(result) != set(SERVERS.values()):
                raise ValueError("HAProxy must expose both regimex_api servers, api-a and api-b.")
            # During a probe HAProxy prefixes its last status with '*' and clears the HTTP code.
            if not any(row["check_status"].startswith("*") for row in result.values()):
                return result
            if time.monotonic() >= deadline:
                raise ValueError("HAProxy did not report completed readiness probes.")
            time.sleep(0.05)

    @staticmethod
    def healthy(row: dict[str, str]) -> bool:
        return row.get("check_status") == "L7OK" and row.get("check_code") == "200"

    def check_peer(self, rows: dict[str, dict[str, str]], server: str) -> None:
        peer = rows["api-b" if server == "api-a" else "api-a"]
        if (
            peer.get("status") != "UP"
            or not self.healthy(peer)
            or int(peer.get("weight") or 0) <= 0
        ):
            raise ValueError(
                f"HAProxy peer {peer.get('svname')} is {peer.get('status')} "
                f"with weight {peer.get('weight')} and readiness "
                f"{peer.get('check_status')}/{peer.get('check_code')}. Expected UP with HTTP 200."
            )

    def verify_listeners(self, published: dict[str, str], *, draining: str | None = None) -> None:
        def endpoint(address: str) -> tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, int]:
            host, _, port = address.rpartition(":")
            if host.startswith("[") and host.endswith("]"):
                host = host[1:-1]
            if not port.isascii() or not port.isdecimal() or not 1 <= int(port) <= 65535:
                raise ValueError("HAProxy listeners require a valid TCP port.")
            return ipaddress.ip_address(host), int(port)

        rows = self.servers()
        for role, name in SERVERS.items():
            address, port = endpoint(rows[name].get("addr") or "")
            bindings = [
                endpoint(line.strip()) for line in published[role].splitlines() if line.strip()
            ]
            if address.is_unspecified or not any(
                port == published_port
                and (
                    address == bind
                    or (
                        bind.is_unspecified
                        and bind.version == address.version
                        and address.is_loopback
                    )
                )
                for bind, published_port in bindings
            ):
                raise ValueError(
                    f"HAProxy {name} must point to the published address and port of {role}."
                )
            if draining is None or role == draining:
                self.check_peer(rows, name)

    def set_server(self, name: str, field: str, value: str) -> None:
        response = self.command(f"set server regimex_api/{name} {field} {value}")
        if response:
            raise ValueError(f"HAProxy rejected {field}={value} for {name}: {response}")

    def wait(
        self, name: str, predicate: Callable[[dict[str, str]], bool], description: str
    ) -> None:
        deadline = time.monotonic() + self.timeout
        while True:
            rows = self.servers()
            self.check_peer(rows, name)
            if predicate(rows[name]):
                return
            if time.monotonic() >= deadline:
                raise ValueError(f"Timed out waiting for {name} {description}.")
            time.sleep(0.25)

    def replace(self, role: str, replace: Callable[[], None]) -> None:
        name = SERVERS[role]
        rows = self.servers()
        self.check_peer(rows, name)
        target = rows[name]
        if target.get("status") != "UP" or int(target.get("weight") or 0) <= 0:
            raise ValueError(f"HAProxy {name} must be UP with positive weight before rolling out.")
        self.set_server(name, "state", "drain")
        try:
            self.wait(
                name, lambda r: r["status"] == "DRAIN" and r["scur"] == r["qcur"] == "0", "to drain"
            )
        except BaseException as error:
            try:
                self.set_server(name, "state", "ready")
            except (OSError, ValueError) as recovery:
                error.add_note(f"Could not restore {name} to service: {recovery}")
            raise
        # Keep a failed replacement drained. Health probes continue while it is repaired.
        replace()
        # A cached success may still describe the retired process. Keep this listener
        # drained until HAProxy's own TLS checks bring the replacement up again.
        self.set_server(name, "health", "down")
        self.wait(name, lambda r: r["status"] == "DRAIN" and self.healthy(r), "to become ready")
        self.set_server(name, "state", "ready")
        try:
            self.wait(
                name,
                lambda r: r["status"] == "UP" and self.healthy(r) and int(r["weight"]) > 0,
                "to receive traffic",
            )
        except BaseException as error:
            try:
                self.check_peer(self.servers(), name)
                self.set_server(name, "state", "drain")
            except (OSError, ValueError) as recovery:
                error.add_note(f"Could not safely drain {name} after its routing check: {recovery}")
            raise
