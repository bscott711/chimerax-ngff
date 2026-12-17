"""A local stand-in for an S3 server: one directory served as one bucket, path-style, SigV4 checked.

Plain HTTP on 127.0.0.1 (port 0), HTTP/1.1 keep-alive. Supports GET, HEAD, Range (bytes=a-b,
bytes=a-, bytes=-n), ListObjectsV2 (prefix, delimiter, max-keys, continuation-token) and S3
style XML errors. Every request must carry a SigV4 Authorization for the known test key pair
whose signature equals the server's own recomputation (cxngff.s3.sign_v4, itself pinned by the
AWS vector test).

Fault switches (attributes, set from a test):
  fail_503        the next N requests get 503 SlowDown before requests succeed again
  hang            accept the request and never answer (until stop())
  close_after     close the connection after each response, without saying so (a stale
                  pooled connection for the client's next request)
  max_page        most keys in one listing page (forces continuation tokens)
  delay           seconds every object GET/HEAD waits before it is answered
  corrupt         the next N whole-object GETs have one byte flipped (the ETag stays the
                  MD5 of the real bytes)
  multipart_etag  ETags look like a multipart upload's ("<md5>-3": not an MD5 of the body)
  list_delay      seconds every listing page waits before it is answered; a number, or a dict
                  {prefix: seconds} (the longest key that the listing's prefix starts with wins)
Every ETag (GET, HEAD, listing) is the quoted MD5 of the file.
Counters: connections_opened, max_open, requests (list of (method, path)), gets (key -> number
of whole-object GETs), ranges (key -> number of ranged GETs), get_order (keys of whole-object
GETs in arrival order), get_times (time.monotonic() of each, parallel to get_order),
list_times (time.monotonic() when each listing page was answered, with its prefix).
"""

import hashlib
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, unquote
from xml.sax.saxutils import escape

from cxngff.s3 import sign_v4

NS = "http://s3.amazonaws.com/doc/2006-03-01/"


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128

    def handle_error(self, request, client_address):  # clients that hang up are normal here
        pass


class S3StandIn:
    def __init__(
        self,
        root,
        bucket="bkt",
        access_key="TESTACCESSKEY",
        secret_key="TESTSECRET/0123456789abcdefghijklmnopqrstuv",
    ):
        self.root = str(root)
        self.bucket = bucket
        self.access_key = access_key
        self.secret_key = secret_key
        self.fail_503 = 0
        self.hang = False
        self.close_after = False
        self.max_page = 1000  # cap on keys per listing page, to force pagination
        self.delay = 0.0
        self.corrupt = 0
        self.multipart_etag = False
        self.list_delay = 0.0
        self.list_times = []
        self.get_times = []
        self.gets = {}
        self.ranges = {}
        self.get_order = []
        self._md5s = {}
        self.connections_opened = 0
        self.open_now = 0
        self.max_open = 0
        self.requests = []
        self._lock = threading.Lock()
        self._release = threading.Event()
        self._server = None
        self._thread = None

    @property
    def endpoint(self):
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def start(self):
        self._server = _Server(("127.0.0.1", 0), _make_handler(self))
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self._thread.start()
        return self

    def stop(self):
        self._release.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def reset_counters(self):
        with self._lock:
            self.connections_opened = 0
            self.max_open = self.open_now
            self.requests = []
            self.gets = {}
            self.ranges = {}
            self.get_order = []
            self.get_times = []
            self.list_times = []

    # -- called by the handler --------------------------------------------

    def _connected(self):
        with self._lock:
            self.connections_opened += 1
            self.open_now += 1
            self.max_open = max(self.max_open, self.open_now)

    def _disconnected(self):
        with self._lock:
            self.open_now -= 1

    def _etag(self, path):
        st = os.stat(path)
        stamp = (st.st_size, st.st_mtime_ns)
        with self._lock:
            hit = self._md5s.get(path)
        if hit is None or hit[0] != stamp:
            with open(path, "rb") as f:
                hit = (stamp, hashlib.md5(f.read()).hexdigest())
            with self._lock:
                self._md5s[path] = hit
        return hit[1] + ("-3" if self.multipart_etag else "")

    def _count(self, key, ranged):
        with self._lock:
            table = self.ranges if ranged else self.gets
            table[key] = table.get(key, 0) + 1
            if not ranged:
                self.get_order.append(key)
                self.get_times.append(time.monotonic())

    def _take_corruption(self):
        with self._lock:
            if self.corrupt > 0:
                self.corrupt -= 1
                return True
        return False

    def _take_failure(self):
        with self._lock:
            if self.fail_503 > 0:
                self.fail_503 -= 1
                return True
        return False


def _make_handler(standin):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def setup(self):
            super().setup()
            # Headers and body are two sends: without this, Nagle plus the client's delayed ACK
            # make every keep-alive request wait 40 ms.
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            standin._connected()

        def finish(self):
            try:
                super().finish()
            finally:
                standin._disconnected()

        # -- replies ---------------------------------------------------------

        def _reply(self, status, body=b"", headers=None, send_body=True):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if send_body and body:
                self.wfile.write(body)
            if standin.close_after:
                self.close_connection = True

        def _error(self, status, code, message=""):
            body = (
                f"<?xml version='1.0' encoding='UTF-8'?><Error><Code>{code}</Code>"
                f"<Message>{escape(message)}</Message></Error>"
            ).encode()
            self._reply(
                status, body, {"Content-Type": "application/xml"}, send_body=self.command != "HEAD"
            )

        # -- auth ------------------------------------------------------------

        def _authorized(self, raw_path, raw_query):
            auth = self.headers.get("Authorization")
            if not auth:
                self._error(403, "AccessDenied", "no credentials")
                return False
            try:
                fields = dict(
                    p.strip().split("=", 1) for p in auth[len("AWS4-HMAC-SHA256") :].split(",")
                )
                access_key, day, region, service, _ = fields["Credential"].split("/")
            except (ValueError, KeyError):
                self._error(400, "AuthorizationHeaderMalformed")
                return False
            if access_key != standin.access_key:
                self._error(403, "InvalidAccessKeyId")
                return False
            headers = {}
            if self.headers.get("Range"):
                headers["Range"] = self.headers["Range"]
            expected = sign_v4(
                self.command,
                self.headers.get("Host", ""),
                raw_path,
                parse_qsl(raw_query, keep_blank_values=True),
                headers,
                self.headers.get("x-amz-content-sha256", ""),
                standin.access_key,
                standin.secret_key,
                region,
                self.headers.get("x-amz-date", ""),
                service=service,
            )
            if expected["Authorization"] != auth:
                self._error(403, "SignatureDoesNotMatch")
                return False
            return True

        # -- methods ---------------------------------------------------------

        def do_HEAD(self):
            self._handle()

        def do_GET(self):
            self._handle()

        def _handle(self):
            raw_path, _, raw_query = self.path.partition("?")
            with standin._lock:
                standin.requests.append((self.command, self.path))
            if standin.hang:
                standin._release.wait(30)
                self.close_connection = True
                return
            if standin._take_failure():
                self._error(503, "SlowDown", "slow down")
                return
            if not self._authorized(raw_path, raw_query):
                return
            parts = unquote(raw_path).lstrip("/").split("/", 1)
            bucket, key = parts[0], (parts[1] if len(parts) > 1 else "")
            if bucket != standin.bucket:
                self._error(404, "NoSuchBucket", "The specified bucket does not exist")
                return
            if not key:
                self._list(dict(parse_qsl(raw_query, keep_blank_values=True)))
                return
            self._object(key)

        def _file(self, key):
            if ".." in key.split("/"):
                return None
            path = os.path.join(standin.root, *key.split("/"))
            return path if os.path.isfile(path) else None

        def _object(self, key):
            path = self._file(key)
            if path is None:
                self._error(404, "NoSuchKey", "The specified key does not exist")
                return
            size = os.path.getsize(path)
            headers = {
                "Accept-Ranges": "bytes",
                "ETag": f'"{standin._etag(path)}"',
                "Content-Type": "application/octet-stream",
            }
            spec = self.headers.get("Range")
            if self.command == "GET":
                standin._count(key, bool(spec))
            if standin.delay:
                time.sleep(standin.delay)
            start, end, status = 0, size - 1, 200
            if spec:
                try:
                    a, b = spec.split("=", 1)[1].split("-", 1)
                    if a == "":
                        start, end = max(0, size - int(b)), size - 1
                    else:
                        start = int(a)
                        end = min(int(b), size - 1) if b else size - 1
                except ValueError:
                    self._error(400, "InvalidArgument", "bad Range")
                    return
                if start >= size or start > end:
                    self._error(416, "InvalidRange", "The requested range is not satisfiable")
                    return
                status = 206
                headers["Content-Range"] = f"bytes {start}-{end}/{size}"
            with open(path, "rb") as f:
                f.seek(start)
                data = f.read(end - start + 1)
            if self.command == "GET" and not spec and data and standin._take_corruption():
                data = bytes([data[0] ^ 0xFF]) + data[1:]
            if self.command == "HEAD":
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                if standin.close_after:
                    self.close_connection = True
                return
            self._reply(status, data, headers)

        def _all_keys(self):
            keys = []
            for dirpath, _dirs, files in os.walk(standin.root):
                rel = os.path.relpath(dirpath, standin.root)
                base = [] if rel == "." else rel.split(os.sep)
                keys.extend("/".join(base + [f]) for f in files)
            return sorted(keys)

        def _list(self, q):
            prefix = q.get("prefix", "")
            delimiter = q.get("delimiter", "")
            wait = standin.list_delay
            if isinstance(wait, dict):
                best = max((p for p in wait if prefix.startswith(p)), key=len, default=None)
                wait = wait[best] if best is not None else 0.0
            if wait:
                time.sleep(wait)
            max_keys = min(int(q.get("max-keys", 1000)), standin.max_page)
            after = q.get("continuation-token", "")
            entries = []  # ("key" | "prefix", text), in key order
            seen = set()
            for key in self._all_keys():
                if not key.startswith(prefix) or key <= after:
                    continue
                if delimiter and delimiter in key[len(prefix) :]:
                    common = prefix + key[len(prefix) :].split(delimiter, 1)[0] + delimiter
                    if common in seen:
                        continue
                    seen.add(common)
                    entries.append(("prefix", common, key))
                else:
                    entries.append(("key", key, key))
            page = entries[:max_keys]
            truncated = len(entries) > max_keys
            out = [
                f"<?xml version='1.0' encoding='UTF-8'?><ListBucketResult xmlns=\"{NS}\">",
                f"<Name>{standin.bucket}</Name><Prefix>{escape(prefix)}</Prefix>",
                f"<KeyCount>{len(page)}</KeyCount><MaxKeys>{max_keys}</MaxKeys>",
                f"<IsTruncated>{'true' if truncated else 'false'}</IsTruncated>",
            ]
            for kind, text, _last in page:
                if kind == "key":
                    fpath = os.path.join(standin.root, *text.split("/"))
                    size = os.path.getsize(fpath)
                    out.append(
                        f'<Contents><ETag>"{standin._etag(fpath)}"</ETag>'
                        f"<Key>{escape(text)}</Key>"
                        f"<Size>{size}</Size></Contents>"
                    )
                else:
                    out.append(f"<CommonPrefixes><Prefix>{escape(text)}</Prefix></CommonPrefixes>")
            if truncated:
                token = page[-1][2]
                if page[-1][0] == "prefix":  # resume after every key inside that prefix
                    token = page[-1][1] + "\U0010ffff"
                out.append(f"<NextContinuationToken>{escape(token)}</NextContinuationToken>")
            out.append("</ListBucketResult>")
            self._reply(200, "".join(out).encode(), {"Content-Type": "application/xml"})
            with standin._lock:
                standin.list_times.append((time.monotonic(), prefix))

    return Handler
