"""Exercise two Regimex API nodes with a test owner and an already published model."""

import argparse
import hashlib
import json
import socket
import ssl
import time
from http.client import HTTPResponse, HTTPSConnection
from http.cookies import SimpleCookie
from pathlib import Path
from uuid import uuid4

from regimex.api_operations import OperationView
from regimex.api_workspace import AnalysisView, SnapshotView
from regimex.application.report import validate_analysis_result
from regimex.auth_contracts import SessionView, canonical_origin
from regimex.contracts import MAX_INPUT_BYTES
from regimex.exports import parse_export_v2
from regimex.http_origin import parse_http_origin
from regimex.json_input import decode_json
from regimex.report_contracts import MAX_REPORT_BYTES
from regimex.service_client import read_token
from regimex.storage import read_file


class Client:
    """Keep the public origin and TLS name when dialing an individual replica."""

    def __init__(self, origin: str, ca: Path | None) -> None:
        self.origin = canonical_origin(origin)
        parsed = parse_http_origin(self.origin)
        if parsed.scheme != "https" or parsed.hostname is None:
            raise ValueError("Specify the public HTTPS origin, including its port if needed")
        self.host = parsed.hostname
        self.port = parsed.port or 443
        self.peers: dict[tuple[str, int], tuple[str, int]] = {}
        self.context = ssl.create_default_context(cafile=ca)
        self.cookie = ""
        self.csrf = ""

    def request(
        self,
        node: tuple[str, int],
        path: str,
        *,
        method: str = "GET",
        body: bytes | None = None,
        expected: int = 200,
        idempotency_key: str | None = None,
        csrf: bool = True,
    ) -> bytes:
        headers = {"Origin": self.origin}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self.cookie:
            headers["Cookie"] = self.cookie
        if csrf and self.csrf and method != "GET":
            headers["X-CSRF-Token"] = self.csrf
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        connection = HTTPSConnection(self.host, self.port, timeout=30, context=self.context)
        with socket.create_connection(node, timeout=30) as raw:
            try:
                host, port, *_ = raw.getpeername()
                if any(
                    other != node and peer == (host, port) for other, peer in self.peers.items()
                ):
                    raise ValueError("The two replica addresses connected to the same endpoint")
                self.peers[node] = (host, port)
                connection.sock = self.context.wrap_socket(raw, server_hostname=self.host)
                connection.request(method, path, body=body, headers=headers)
                response = connection.getresponse()
                if response.status != expected:
                    raise RuntimeError(
                        f"{method} {path} returned {response.status}, expected {expected}"
                    )
                payload = response_body(response, path)
                if path == "/api/v1/session" and method == "POST":
                    values = response.headers.get_all("Set-Cookie", [])
                    cookies = SimpleCookie()
                    if len(values) == 1:
                        cookies.load(values[0])
                    cookie = cookies.get("__Host-regimex_session")
                    if (
                        cookie is None
                        or len(cookies) != 1
                        or not cookie.value
                        or not cookie["secure"]
                        or not cookie["httponly"]
                        or cookie["domain"]
                        or cookie["path"] != "/"
                        or cookie["samesite"].lower() != "strict"
                    ):
                        raise RuntimeError(
                            "Sign-in did not issue the secure browser session cookie"
                        )
                    self.cookie = cookie.OutputString(attrs=[])
                return payload
            finally:
                connection.close()


def response_body(response: HTTPResponse, path: str) -> bytes:
    if response.status == 204:
        if response.headers.get("Content-Length") not in {None, "0"} or response.read(1):
            raise RuntimeError("Sign-out must return an empty response")
        return b""
    report = response.status == 200 and path.endswith("/report")
    media = "text/html" if report else "application/json"
    if response.headers.get_content_type() != media:
        raise RuntimeError(f"Expected {media} from the replica")
    if report:
        analysis_id = path.rsplit("/", 2)[1]
        if (
            response.headers.get_content_disposition() != "attachment"
            or response.headers.get_filename() != f"regimex-analysis-{analysis_id}.html"
        ):
            raise RuntimeError("The report attachment belongs to another analysis")
    limit = (MAX_REPORT_BYTES if report else MAX_INPUT_BYTES) if response.status < 400 else 65536
    length = response.length
    if length is not None and length > limit:
        raise RuntimeError("Replica response exceeds its byte limit")
    data = response.read(limit + 1)
    if len(data) > limit or (length is not None and len(data) != length):
        raise RuntimeError("Incomplete or oversized replica response")
    if not report:
        decode_json(data)
    return data


def address(value: str) -> tuple[str, int]:
    try:
        addr = parse_http_origin("https://" + value)
        if addr.hostname is not None and addr.port is not None and not addr.path:
            return addr.hostname, addr.port
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use a replica address with its HTTPS port")


def check_receipt(accepted: AnalysisView, view: AnalysisView) -> None:
    if (
        view.analysis_id != accepted.analysis_id
        or view.snapshot_id != accepted.snapshot_id
        or view.snapshot_sha256 != accepted.snapshot_sha256
        or view.job.model != accepted.job.model
        or view.job.operation_id != accepted.job.operation_id
        or view.job.kind != "analysis"
        or view.job.resource_id != str(view.analysis_id)
        or view.job.created_at != accepted.job.created_at
        or (view.source_id, view.run_id, view.source_snapshot_id)
        != (accepted.source_id, accepted.run_id, accepted.source_snapshot_id)
        or view.step_count != accepted.step_count
        or view.instrument_ids != accepted.instrument_ids
    ):
        raise RuntimeError("The nodes returned inconsistent analysis receipts")
    published = view.job.state == "succeeded"
    if view.result_available != published or view.report_available != published:
        raise RuntimeError("The analysis state does not match the published outputs")


def verify(
    client: Client,
    first: tuple[str, int],
    second: tuple[str, int],
    token: str,
    export: bytes,
    model: str,
    timeout: int,
) -> str:
    if first == second:
        raise ValueError("Supply two distinct replica addresses")
    if timeout <= 0:
        raise ValueError("The polling timeout must be positive")
    source = parse_export_v2(export)
    session_url = "/api/v1/session"
    login = client.request(
        first, session_url, method="POST", body=json.dumps({"token": token}).encode()
    )
    session = SessionView.model_validate_json(login)
    client.csrf = session.csrf_token
    try:
        # A rejected mutation must leave this session usable on both replicas.
        denial = decode_json(
            client.request(second, session_url, method="DELETE", expected=403, csrf=False)
        )
        if denial.get("error", {}).get("code") != "forbidden":
            raise RuntimeError("Expected a CSRF rejection from the second replica")
        restored = SessionView.model_validate_json(client.request(second, session_url))
        if restored != session:
            raise RuntimeError("The second replica did not restore the same session")
        snapshot = SnapshotView.model_validate_json(
            client.request(first, "/api/v1/snapshots", method="POST", body=export, expected=201)
        )
        source_identity = (source.source.source_id, source.source.run_id, source.source.snapshot_id)
        if (
            snapshot.content_sha256 != source.content_sha256
            or (snapshot.source_id, snapshot.run_id, snapshot.source_snapshot_id) != source_identity
        ):
            raise RuntimeError("Snapshot receipt differs from the submitted export")
        body = json.dumps(
            {"snapshot_id": str(snapshot.snapshot_id), "model_version_id": model}
        ).encode()
        key = f"cluster-smoke-{uuid4()}"

        def submit(node: tuple[str, int], key: str) -> AnalysisView:
            raw = client.request(
                node,
                "/api/v1/analyses",
                method="POST",
                body=body,
                idempotency_key=key,
                expected=202,
            )
            view = AnalysisView.model_validate_json(raw)
            if (
                view.job.model is None
                or (model != "active" and view.job.model.model_version_id != model)
                or view.snapshot_id != snapshot.snapshot_id
                or view.snapshot_sha256 != source.content_sha256
                or (view.source_id, view.run_id, view.source_snapshot_id) != source_identity
                or view.instrument_ids != tuple(item.instrument_id for item in source.instruments)
                or view.step_count != source.time_grid.step_count
                or view.job.kind != "analysis"
                or view.job.resource_id != str(view.analysis_id)
            ):
                raise RuntimeError("Analysis intake returned another snapshot, grid or model")
            return view

        accepted = submit(second, key)
        analysis_id = str(accepted.analysis_id)
        check_receipt(accepted, submit(first, key))
        url = f"/api/v1/analyses/{analysis_id}"

        def completed(receipt: AnalysisView, *, cancelling: bool) -> AnalysisView:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                view = AnalysisView.model_validate_json(
                    client.request(first, f"/api/v1/analyses/{receipt.analysis_id}")
                )
                check_receipt(receipt, view)
                if view.job.state == "succeeded" or (cancelling and view.job.state == "cancelled"):
                    return view
                pending = {"cancel_requested"} if cancelling else {"queued", "running"}
                if view.job.state not in pending:
                    raise RuntimeError(f"Analysis {receipt.analysis_id} ended in {view.job.state}")
                time.sleep(0.5)
            raise TimeoutError(f"Analysis {receipt.analysis_id} did not complete in {timeout}s")

        completed(accepted, cancelling=False)
        result = client.request(second, url + "/result")
        _, parsed = validate_analysis_result(
            source, result, result_sha256=hashlib.sha256(result).hexdigest()
        )
        if (
            parsed.analysis_id != accepted.analysis_id
            or parsed.snapshot_id != snapshot.snapshot_id
            or parsed.model != accepted.job.model
        ):
            raise RuntimeError("The result does not describe the submitted analysis")
        if result != client.request(first, url + "/result"):
            raise RuntimeError("The nodes returned different result bytes")
        report = client.request(first, url + "/report")
        if not report.startswith(b"<!doctype html>") or not report.rstrip().endswith(b"</html>"):
            raise RuntimeError("The report must be a complete HTML document")
        report_digest = hashlib.sha256(report).hexdigest()
        del report
        if report_digest != hashlib.sha256(client.request(second, url + "/report")).hexdigest():
            raise RuntimeError("The nodes returned different report bytes")
        extra = submit(first, f"cluster-cancel-{uuid4()}")
        if (
            extra.analysis_id == accepted.analysis_id
            or extra.job.operation_id == accepted.job.operation_id
        ):
            raise RuntimeError(
                "The independent cancellation request replayed the previous analysis"
            )
        response = OperationView.model_validate_json(
            client.request(second, f"/api/v1/jobs/{extra.job.operation_id}/cancel", method="POST")
        )
        if (
            response.operation_id != extra.job.operation_id
            or response.resource_id != str(extra.analysis_id)
            or response.kind != "analysis"
            or response.model != extra.job.model
            or response.state not in {"cancel_requested", "cancelled", "succeeded"}
        ):
            raise RuntimeError("Cancellation receipt belongs to a different operation or state")
        cancelled = completed(extra, cancelling=True)
        if (response.state == "succeeded") != (cancelled.job.state == "succeeded"):
            raise RuntimeError("Cancellation outcome differs across replicas")
    except BaseException as error:
        try:
            client.request(second, session_url, method="DELETE", expected=204)
        except Exception as cleanup:
            error.add_note(f"Cluster sign-out also failed ({type(cleanup).__name__})")
        raise
    client.request(second, session_url, method="DELETE", expected=204)
    client.request(first, session_url, expected=401)
    print(
        json.dumps(
            {
                "analysis_id": analysis_id,
                "model": parsed.model.model_version_id,
                "cancellation": cancelled.job.state,
                "report_sha256": report_digest,
            }
        )
    )
    return analysis_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True)
    parser.add_argument(
        "--nodes", type=address, nargs=2, required=True, metavar=("FIRST", "SECOND")
    )
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--model", default="active")
    parser.add_argument("--ca-file", type=Path)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    verify(
        Client(args.origin, args.ca_file),
        args.nodes[0],
        args.nodes[1],
        read_token(args.token_file),
        read_file(args.export, MAX_INPUT_BYTES),
        args.model,
        args.timeout,
    )


if __name__ == "__main__":
    main()
