"""A read-only S3 client on the standard library: SigV4, credentials, pooled keep-alive HTTPS.

This module must not import chimerax: the portable tests run it outside ChimeraX.

Requests are path-style (https://host:port/bucket/key; virtual-host names need DNS the server
may not have). The client only reads: GET (whole, range, suffix), HEAD and ListObjectsV2.

Environment (all optional):
  AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN   credentials, else the shared
      credentials file ($AWS_SHARED_CREDENTIALS_FILE or ~/.aws/credentials, profile $AWS_PROFILE
      or "default"), which must be mode 600, else the lab-wide read-only file (see below)
  CHIMERAX_NGFF_S3_SHARED_CREDENTIALS   the lab-wide read-only credentials file, section
      [default] only, used when neither of the above gives credentials; mode 640 or stricter
      (no group-write, no access for other); default DEFAULT_SHARED_CREDENTIALS, empty = off
  AWS_ENDPOINT_URL_S3, AWS_ENDPOINT_URL, endpoint_url in ~/.aws/config ($AWS_CONFIG_FILE)
  AWS_REGION, AWS_DEFAULT_REGION
  CHIMERAX_NGFF_S3_CONNECTIONS   pooled connections, default 16 (8 to 16 measured best)
  CHIMERAX_NGFF_S3_TIMEOUT       socket timeout in seconds, default 20 (one call takes at most
                                 about three times this)
  CHIMERAX_NGFF_S3_CA_BUNDLE     CA file for TLS verification

Errors are StorageError (from storage.py). Their text names s3://bucket/key, the endpoint host,
the HTTP status and the S3 error code, and never a header, a signature or a secret.
"""

import configparser
import hashlib
import hmac
import http.client
import os
import ssl
import threading
import time
import xml.etree.ElementTree as ET
from urllib.parse import quote, urlsplit

from .storage import StorageError

DEFAULT_ENDPOINT = "https://endor.sdstate.edu:9000"
DEFAULT_REGION = "us-east-1"
DEFAULT_CONNECTIONS = 16
DEFAULT_TIMEOUT = 20.0
DEFAULT_SHARED_CREDENTIALS = "/home/SDSMT.LOCAL/bscott/opt/endor/endor-readonly.credentials"
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()

# Server-side trouble that may pass: retried (twice) with these pauses in seconds.
RETRY_STATUSES = frozenset((429, 500, 502, 503, 504))
BACKOFF = (0.2, 0.8)
# A reused pooled connection that the server closed while idle fails in one of these ways.
STALE_ERRORS = (
    http.client.RemoteDisconnected,
    ConnectionResetError,
    BrokenPipeError,
    ConnectionAbortedError,
)
CREDENTIAL_CODES = frozenset(
    (
        "SignatureDoesNotMatch",
        "InvalidAccessKeyId",
        "AccessDenied",
        "ExpiredToken",
        "InvalidToken",
        "InvalidSecurity",
    )
)


# ---------------------------------------------------------------------------
# URLs


def parse_s3_url(url):
    """(bucket, key) of s3://bucket/key, s3:bucket/key or s3:/bucket/key.

    key is "" for a bare bucket and has no trailing "/". Anything else is a StorageError.
    """
    if not isinstance(url, str) or url[:3].lower() != "s3:":
        raise StorageError(f"not an s3 location: {url!r}")
    rest = url[3:]
    if rest.startswith("//"):
        rest = rest[2:]
    elif rest.startswith("/"):
        rest = rest[1:]
    bucket, _, key = rest.partition("/")
    key = key.rstrip("/")
    if not bucket or bucket in (".", "..") or any(c in bucket for c in "?#\\ \t\n"):
        raise StorageError(f"bad s3 location {url!r}: expected s3://bucket/key")
    return bucket, key


# ---------------------------------------------------------------------------
# Signature version 4


def _hmac(key, message):
    return hmac.new(key, message.encode(), hashlib.sha256).digest()


def _enc(text):
    return quote(str(text), safe="-_.~")


def sign_v4(
    method,
    host,
    path,
    query,
    headers,
    payload_hash,
    access_key,
    secret_key,
    region,
    amz_date,
    service="s3",
    session_token=None,
):
    """Headers to add to a request: Authorization, x-amz-date, x-amz-content-sha256 (and
    x-amz-security-token with a session token).

    host is the Host header value (with ":port" when it is not the scheme's default), path the
    already single-encoded canonical URI, query a dict or a list of (name, value) pairs. The
    signed headers are host, x-amz-content-sha256, x-amz-date, plus range (taken from headers,
    any case) and x-amz-security-token when present.
    """
    pairs = query.items() if isinstance(query, dict) else (query or ())
    canonical_query = "&".join(f"{k}={v}" for k, v in sorted((_enc(k), _enc(v)) for k, v in pairs))
    signed = {"host": host, "x-amz-content-sha256": payload_hash, "x-amz-date": amz_date}
    for name, value in (headers or {}).items():
        if name.lower() == "range":
            signed["range"] = str(value).strip()
    if session_token:
        signed["x-amz-security-token"] = session_token
    names = sorted(signed)
    canonical_headers = "".join(f"{n}:{signed[n]}\n" for n in names)
    signed_headers = ";".join(names)
    canonical_request = "\n".join(
        (method, path, canonical_query, canonical_headers, signed_headers, payload_hash)
    )
    day = amz_date[:8]
    scope = f"{day}/{region}/{service}/aws4_request"
    to_sign = "\n".join(
        (
            "AWS4-HMAC-SHA256",
            amz_date,
            scope,
            hashlib.sha256(canonical_request.encode()).hexdigest(),
        )
    )
    key = _hmac(
        _hmac(_hmac(_hmac(("AWS4" + secret_key).encode(), day), region), service), "aws4_request"
    )
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    out = {
        "x-amz-date": amz_date,
        "x-amz-content-sha256": payload_hash,
        "Authorization": (
            f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        ),
    }
    if session_token:
        out["x-amz-security-token"] = session_token
    return out


# ---------------------------------------------------------------------------
# Credentials and settings


class Credentials:
    """Access key, secret key and optional session token. repr and str never show the secret."""

    __slots__ = ("access_key", "secret_key", "session_token")

    def __init__(self, access_key, secret_key, session_token=None):
        self.access_key = access_key
        self.secret_key = secret_key
        self.session_token = session_token or None

    def __repr__(self):
        return f"Credentials(access_key={self.access_key!r}, secret=***)"

    __str__ = __repr__


def _home(home):
    return home if home is not None else os.path.expanduser("~")


def _strip(value):
    """A credential without the whitespace, CR and LF a stray line ending leaves around it."""
    return value.strip() if value else value


def _credentials_path(environ, home):
    return environ.get("AWS_SHARED_CREDENTIALS_FILE") or os.path.join(
        _home(home), ".aws", "credentials"
    )


def _read_profile(path, section):
    """Credentials of [section] in the INI file at path (parser.read: a file it cannot open is
    skipped), or None when there is no complete one. Raises StorageError on a parse error."""
    parser = configparser.RawConfigParser(interpolation=None)
    try:
        parser.read(path)
    except (configparser.Error, OSError, UnicodeDecodeError) as e:
        raise StorageError(f"cannot read credentials file {path}: {type(e).__name__}") from None
    return _profile_credentials(parser, section)


def _profile_credentials(parser, section):
    if parser.has_section(section):
        key = _strip(parser.get(section, "aws_access_key_id", fallback=None))
        secret = _strip(parser.get(section, "aws_secret_access_key", fallback=None))
        if key and secret:
            return Credentials(
                key, secret, _strip(parser.get(section, "aws_session_token", fallback=None))
            )
    return None


def _shared_credentials_path(environ):
    """The lab-wide read-only credentials file: the default, the variable's path, or "" (off)."""
    path = environ.get("CHIMERAX_NGFF_S3_SHARED_CREDENTIALS")
    return DEFAULT_SHARED_CREDENTIALS if path is None else path


def _read_shared(path):
    """(Credentials or None, state) of the lab file: [default] only, opened explicitly so that a
    file the user may not read is told apart from a missing one."""
    if not os.path.isfile(path):
        return None, "not found"
    if os.name != "nt" and os.stat(path).st_mode & 0o027:
        raise StorageError(
            f"shared credentials file {path} is writable by its group or readable by other "
            f"users; run: chmod 640 {path}"
        )
    parser = configparser.RawConfigParser(interpolation=None)
    try:
        with open(path, encoding="utf-8") as f:
            parser.read_file(f)
    except PermissionError:
        return None, "not readable"
    except (configparser.Error, OSError, UnicodeDecodeError) as e:
        raise StorageError(f"cannot read credentials file {path}: {type(e).__name__}") from None
    creds = _profile_credentials(parser, "default")
    return creds, ("ok" if creds else "no complete [default] profile")


def load_credentials(environ=os.environ, home=None):
    """Credentials from the environment, else the user's shared credentials file, else the
    lab-wide read-only file (CHIMERAX_NGFF_S3_SHARED_CREDENTIALS).

    Raises StorageError (never quoting a secret) when there are none, or when a file has the
    wrong mode.
    """
    key = _strip(environ.get("AWS_ACCESS_KEY_ID"))
    secret = _strip(environ.get("AWS_SECRET_ACCESS_KEY"))
    if key and secret:
        return Credentials(key, secret, _strip(environ.get("AWS_SESSION_TOKEN")))
    path = _credentials_path(environ, home)
    profile = environ.get("AWS_PROFILE") or "default"
    found = os.path.isfile(path)
    if found:
        if os.name != "nt" and os.stat(path).st_mode & 0o077:
            raise StorageError(
                f"credentials file {path} is readable by other users; run: chmod 600 {path}"
            )
        creds = _read_profile(path, profile)
        if creds:
            return creds
    shared = _shared_credentials_path(environ)
    state = None
    if shared:
        creds, state = _read_shared(shared)
        if creds:
            return creds
    where = f"profile [{profile}] in {path}" if found else f"{path} (not found)"
    lab = f", and for the lab file {shared} ({state})" if shared else ""
    raise StorageError(
        "no S3 credentials: looked for AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in the "
        f"environment and for {where}{lab}"
    )


def _config_endpoint(environ, home):
    path = environ.get("AWS_CONFIG_FILE") or os.path.join(_home(home), ".aws", "config")
    profile = environ.get("AWS_PROFILE") or "default"
    parser = configparser.RawConfigParser(interpolation=None)
    try:
        parser.read(path)
    except (configparser.Error, OSError, UnicodeDecodeError):
        return None
    for section in ("default",) if profile == "default" else (f"profile {profile}",):
        value = (
            parser.get(section, "endpoint_url", fallback=None)
            if (parser.has_section(section))
            else None
        )
        if value and value.strip():
            return value.strip()
    return None


def endpoint_from_env(environ=os.environ, home=None):
    """The S3 endpoint URL: AWS_ENDPOINT_URL_S3, AWS_ENDPOINT_URL, ~/.aws/config, the default."""
    return (
        environ.get("AWS_ENDPOINT_URL_S3")
        or environ.get("AWS_ENDPOINT_URL")
        or _config_endpoint(environ, home)
        or DEFAULT_ENDPOINT
    )


def region_from_env(environ=os.environ):
    return environ.get("AWS_REGION") or environ.get("AWS_DEFAULT_REGION") or DEFAULT_REGION


def _env_number(name, default, kind):
    try:
        value = kind(os.environ[name])
    except (KeyError, ValueError):
        return default
    return value if value > 0 else default


def _ssl_context():
    cafile = os.environ.get("CHIMERAX_NGFF_S3_CA_BUNDLE")
    if cafile:
        return ssl.create_default_context(cafile=cafile)
    ctx = ssl.create_default_context()
    if not ctx.cert_store_stats().get("x509_ca"):
        try:
            import certifi
        except ImportError:
            pass
        else:
            ctx.load_verify_locations(certifi.where())
    return ctx


# ---------------------------------------------------------------------------
# Client


class _Conn:
    """One persistent connection; used is True once it has completed a request."""

    __slots__ = ("http", "used")

    def __init__(self, http_conn):
        self.http = http_conn
        self.used = False

    def close(self):
        try:
            self.http.close()
        except OSError:
            pass


def _error_code(body):
    """The <Code> of an S3 error body, or ""."""
    if not body:
        return ""
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return ""
    for el in root.iter():
        if el.tag.rpartition("}")[2] == "Code":
            return (el.text or "").strip()
    return ""


class S3Client:
    """Reads from an S3 endpoint over a thread-safe pool of persistent connections.

    At most max_connections requests are in flight; further callers wait for a free one.
    Methods return bytes (head: the size), or None for a missing key.
    """

    def __init__(
        self, endpoint, credentials, region=DEFAULT_REGION, max_connections=None, timeout=None
    ):
        if "://" not in endpoint:
            endpoint = "https://" + endpoint
        parts = urlsplit(endpoint)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise StorageError(f"bad S3 endpoint {endpoint!r}: expected https://host[:port]")
        self.endpoint = f"{parts.scheme}://{parts.netloc}"
        self.credentials = credentials
        self.region = region
        self._https = parts.scheme == "https"
        self._hostname = parts.hostname
        self._port = parts.port or (443 if self._https else 80)
        default_port = 443 if self._https else 80
        shown = f"[{self._hostname}]" if ":" in self._hostname else self._hostname
        self._host_header = shown if self._port == default_port else f"{shown}:{self._port}"
        if max_connections is None:
            max_connections = _env_number("CHIMERAX_NGFF_S3_CONNECTIONS", DEFAULT_CONNECTIONS, int)
        self.max_connections = max(1, int(max_connections))
        self.timeout = (
            float(timeout)
            if timeout
            else _env_number("CHIMERAX_NGFF_S3_TIMEOUT", DEFAULT_TIMEOUT, float)
        )
        self._ctx = _ssl_context() if self._https else None
        self._slots = threading.BoundedSemaphore(self.max_connections)
        self._idle = []
        self._lock = threading.Lock()
        self.waiting = 0  # callers blocked for a free connection right now (read by cache.py)

    def __repr__(self):
        return (
            f"S3Client(endpoint={self.endpoint!r}, region={self.region!r}, "
            f"credentials={self.credentials!r}, max_connections={self.max_connections})"
        )

    def close(self):
        """Close the idle pooled connections (busy ones close when their call ends)."""
        with self._lock:
            idle, self._idle = self._idle, []
        for conn in idle:
            conn.close()

    # -- pool -------------------------------------------------------------

    def _new_conn(self, timeout):
        if self._https:
            h = http.client.HTTPSConnection(
                self._hostname, self._port, timeout=timeout, context=self._ctx
            )
        else:
            h = http.client.HTTPConnection(self._hostname, self._port, timeout=timeout)
        return _Conn(h)

    def _checkout(self, timeout):
        with self._lock:
            conn = self._idle.pop() if self._idle else None
        return conn or self._new_conn(timeout)

    def _release(self, conn, keep):
        if keep:
            with self._lock:
                self._idle.append(conn)
        else:
            conn.close()

    # -- requests ---------------------------------------------------------

    def _fail(self, what, bucket, key, detail, hint=""):
        raise StorageError(
            f"s3://{bucket}/{key}: {what} ({detail}; endpoint {self._host_header}){hint}"
        ) from None

    def _exchange(self, conn, method, path, query, headers, remaining):
        """One request on conn: (status, Content-Length, body, will_close, ETag); errors raise."""
        sock_timeout = max(0.05, min(self.timeout, remaining))
        h = conn.http
        if h.sock is not None:
            h.sock.settimeout(sock_timeout)
        else:
            h.timeout = sock_timeout
        creds = self.credentials
        amz_date = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        signed = sign_v4(
            method,
            self._host_header,
            path,
            query,
            headers,
            EMPTY_SHA256,
            creds.access_key,
            creds.secret_key,
            self.region,
            amz_date,
            session_token=creds.session_token,
        )
        send = dict(headers)
        send.update(signed)
        target = path
        if query:
            target += "?" + "&".join(
                f"{_enc(k)}={_enc(v)}"
                for k, v in sorted(query.items() if isinstance(query, dict) else query)
            )
        h.request(method, target, headers=send)
        resp = h.getresponse()
        body = resp.read()
        conn.used = True
        return (
            resp.status,
            resp.getheader("Content-Length"),
            body,
            resp.will_close,
            resp.getheader("ETag"),
        )

    def _request(self, method, bucket, key, query=None, headers=None, missing_ok=True, info=None):
        """Response body (bytes; HEAD: the Content-Length text), or None for a missing key.

        A dict passed as info gets "etag" and "length" (the Content-Length header, an int or
        None) of the final reply.
        """
        path = quote("/" + bucket + ("/" + key if key else ""), safe="/-_.~")
        headers = headers or {}
        deadline = time.monotonic() + 3 * self.timeout
        retries = 0
        last = "no reply"
        while True:
            remaining = deadline - time.monotonic()
            with self._lock:
                self.waiting += 1
            try:
                got = remaining > 0 and self._slots.acquire(timeout=remaining)
            finally:
                with self._lock:
                    self.waiting -= 1
            if not got:
                self._fail("timed out", bucket, key, last)
            conn = None
            keep = stale = False
            error = None
            try:
                remaining = deadline - time.monotonic()
                conn = self._checkout(max(0.05, min(self.timeout, remaining)))
                try:
                    status, length, body, will_close, etag = self._exchange(
                        conn, method, path, query, headers, remaining
                    )
                    keep = not will_close
                except STALE_ERRORS as e:
                    # A reused connection the server closed while idle: redo at once, uncounted.
                    stale = conn.used
                    error = e
                except ssl.SSLCertVerificationError as e:
                    self._fail(
                        "TLS certificate not trusted",
                        bucket,
                        key,
                        e.verify_message,
                        "; set CHIMERAX_NGFF_S3_CA_BUNDLE to a CA file",
                    )
                except ValueError:
                    # http.client rejects a header value with CR/LF and quotes it in its message:
                    # name no value, do not retry.
                    self._fail(
                        "request refused",
                        bucket,
                        key,
                        "a credential holds a character that is not allowed in an HTTP header",
                    )
                except (OSError, http.client.HTTPException) as e:
                    error = e
            finally:
                if conn is not None:
                    self._release(conn, keep)
                self._slots.release()
            if stale:
                continue
            if error is None and status not in RETRY_STATUSES:
                if info is not None:
                    info["etag"] = etag
                    info["length"] = int(length) if (length or "").isdigit() else None
                return self._result(method, status, length, body, bucket, key, missing_ok)
            if error is None:
                what, last = "server error", f"HTTP {status} {_error_code(body)}".rstrip()
            elif isinstance(error, TimeoutError):
                what, last = "timed out", f"no reply within {self.timeout:g} s"
            else:
                what, last = "could not read", f"{type(error).__name__}: {error}"
            if retries >= len(BACKOFF):
                self._fail(what, bucket, key, last)
            pause = min(BACKOFF[retries], max(0.0, deadline - time.monotonic()))
            retries += 1
            time.sleep(pause)

    def _result(self, method, status, length, body, bucket, key, missing_ok):
        if status in (200, 206):
            return length if method == "HEAD" else body
        code = _error_code(body)
        if status == 404:
            if code == "NoSuchBucket":
                self._fail("no such bucket", bucket, key, "HTTP 404 NoSuchBucket")
            if code in ("", "NoSuchKey") and missing_ok:
                return None
        detail = f"HTTP {status} {code}".rstrip()
        if status in (401, 403) or code in CREDENTIAL_CODES:
            self._fail("access refused, check credentials", bucket, key, detail)
        if status == 416:
            self._fail("range not satisfiable", bucket, key, detail)
        self._fail("request failed", bucket, key, detail)

    # -- public reads -----------------------------------------------------

    def get(self, bucket, key):
        return self._request("GET", bucket, key)

    def get_object(self, bucket, key):
        """(body, etag) of the whole object, or None when it does not exist.

        etag is the ETag header without its quotes ("" when absent). The body length is checked
        against the Content-Length of the reply; a mismatch is a StorageError.
        """
        info = {}
        body = self._request("GET", bucket, key, info=info)
        if body is None:
            return None
        if info["length"] is not None and info["length"] != len(body):
            self._fail(
                "could not read",
                bucket,
                key,
                f"got {len(body)} bytes, Content-Length {info['length']}",
            )
        return body, (info["etag"] or "").strip().strip('"')

    def get_range(self, bucket, key, start, length):
        if length <= 0:
            return b""
        data = self._request(
            "GET", bucket, key, headers={"Range": f"bytes={start}-{start + length - 1}"}
        )
        if data is not None and len(data) > length:  # a server that ignored Range sent it all
            data = data[start : start + length]
        return data

    def get_suffix(self, bucket, key, length):
        if length <= 0:
            return b""
        data = self._request("GET", bucket, key, headers={"Range": f"bytes=-{length}"})
        if data is not None and len(data) > length:
            data = data[-length:]
        return data

    def head(self, bucket, key):
        """Size in bytes of the object, or None when it does not exist."""
        size = self._request("HEAD", bucket, key)
        if size is None:
            return None
        try:
            return int(size)
        except (TypeError, ValueError):
            self._fail("request failed", bucket, key, "HEAD gave no Content-Length")

    def list(self, bucket, prefix, delimiter=None):
        """(keys, common_prefixes) under prefix, all pages of ListObjectsV2."""
        objects, prefixes = self._list(bucket, prefix, delimiter)
        return [key for key, _size, _etag in objects], prefixes

    def list_objects(self, bucket, prefix):
        """[(key, size, etag)] of every object under prefix (etag without quotes), all pages."""
        return self._list(bucket, prefix, None)[0]

    def list_pages(self, bucket, prefix, delimiter=None):
        """Yield ([(key, size, etag)], [common prefixes]) one ListObjectsV2 page at a time, so a
        caller can start on the first keys while the later pages are still being fetched."""
        token = None
        while True:
            query = {"list-type": "2", "prefix": prefix}
            if delimiter:
                query["delimiter"] = delimiter
            if token:
                query["continuation-token"] = token
            body = self._request("GET", bucket, "", query=query, missing_ok=False)
            try:
                root = ET.fromstring(body)
            except ET.ParseError:
                self._fail("bad listing", bucket, prefix, "the reply is not XML")
            objects, prefixes = [], []
            token = None
            truncated = False
            for el in root:
                tag = el.tag.rpartition("}")[2]
                if tag == "Contents":
                    fields = {sub.tag.rpartition("}")[2]: (sub.text or "") for sub in el}
                    try:
                        size = int(fields["Size"]) if "Size" in fields else None
                    except ValueError:
                        size = None
                    objects.append(
                        (fields.get("Key", ""), size, fields.get("ETag", "").strip().strip('"'))
                    )
                elif tag == "CommonPrefixes":
                    for sub in el:
                        if sub.tag.rpartition("}")[2] == "Prefix":
                            prefixes.append(sub.text or "")
                elif tag == "IsTruncated":
                    truncated = (el.text or "").strip().lower() == "true"
                elif tag == "NextContinuationToken":
                    token = el.text
            yield objects, prefixes
            if not (truncated and token):
                return

    def _list(self, bucket, prefix, delimiter):
        objects, prefixes = [], []
        for page, common in self.list_pages(bucket, prefix, delimiter):
            objects.extend(page)
            prefixes.extend(common)
        return objects, prefixes


# ---------------------------------------------------------------------------
# Shared clients

_clients = {}
_default_clients = {}
_clients_lock = threading.Lock()


def clear_clients():
    """Close and forget every cached client (for example after the credentials change)."""
    with _clients_lock:
        clients = list(_clients.values())
        _clients.clear()
        _default_clients.clear()
    for client in clients:
        client.close()


def get_client(endpoint=None, credentials=None):
    """The session's client for this endpoint and access key (made on first use).

    Credentials are loaded once per client; with none given they come from load_credentials().
    """
    endpoint = endpoint or endpoint_from_env()
    default = credentials is None
    if default:
        with _clients_lock:
            client = _default_clients.get(endpoint)
        if client is not None:
            return client
        credentials = load_credentials()
    key = (endpoint, credentials.access_key)
    with _clients_lock:
        client = _clients.get(key)
        if client is None:
            client = _clients[key] = S3Client(endpoint, credentials, region_from_env())
        if default:
            _default_clients[endpoint] = client
        return client
