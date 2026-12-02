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
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(5)
            client.connect(str(self.path))
            client.sendall((command + "\n").encode("ascii"))
            client.shutdown(socket.SHUT_WR)
            with client.makefile("rb") as stream:
                data = stream.read(1024 * 1024 + 1)
        if len(data) > 1024 * 1024:
            raise ValueError("The HAProxy statistics response exceeded 1 MiB.")
        return data.decode().strip()

    def servers(self) -> dict[str, dict[str, str]]:
        deadline = time.monotonic() + min(self.timeout, 5)
        while True:
            reply = self.command("show stat")
            rows = csv.DictReader(io.StringIO(reply.removeprefix("# ")))
            result = {
                row["svname"]: row
                for row in rows
                if row.get("pxname") == "regimex_api" and row.get("svname") in SERVERS.values()
            }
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

    def verify_listeners(self, published: dict[str, str]) -> None:
        def endpoint(address: str) -> tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, int]:
            host, _, port = address.rpartition(":")
            return ipaddress.ip_address(host.strip("[]")), int(port)

        rows = self.servers()
        for role, name in SERVERS.items():
            address, port = endpoint(rows[name].get("addr") or "")
            bind, published_port = endpoint(published[role])
            local_wildcard = (
                bind.is_unspecified and bind.version == address.version and address.is_loopback
            )
            if (
                port != published_port
                or (address != bind and not local_wildcard)
                or address.is_unspecified
            ):
                raise ValueError(
                    f"HAProxy {name} must point to the published address and port of {role}."
                )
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
        if rows[name].get("status") != "UP":
            raise ValueError(f"HAProxy {name} is not UP. Check its state before rolling out.")
        self.set_server(name, "state", "drain")
        try:
            self.wait(name, lambda r: r["status"] == "DRAIN" and r["scur"] == "0", "to drain")
        except BaseException:
            self.set_server(name, "state", "ready")
            raise
        # Keep a failed replacement drained. Health probes continue while it is repaired.
        replace()
        # A cached success may still describe the retired process. Keep this listener
        # drained until HAProxy's own TLS checks bring the replacement up again.
        self.set_server(name, "health", "down")
        self.wait(name, lambda r: r["status"] == "DRAIN" and self.healthy(r), "to become ready")
        self.set_server(name, "state", "ready")
        self.wait(name, lambda r: r["status"] == "UP" and self.healthy(r), "to receive traffic")
