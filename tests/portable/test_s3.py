"""S3 client and storage layer, against a local stand-in server (no network, no real keys)."""

import os
import re
import socket
import stat
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from cxngff import s3, storage
from cxngff.s3 import Credentials, S3Client, sign_v4
from cxngff.storage import LocalStore, S3Store, StorageError
from s3standin import S3StandIn

BUCKET = "bkt"
SECRET = "TESTSECRET/0123456789abcdefghijklmnopqrstuv"
TOKEN = "TESTSESSIONTOKEN-abcdefghijklmnop"
CREDS = Credentials("TESTACCESSKEY", SECRET)
SIGNATURE = re.compile(r"[0-9a-f]{64}")


def clean(text):
    """No secret, token or signature in text."""
    assert SECRET not in text and TOKEN not in text
    assert "TESTSECRET" not in text
    assert not SIGNATURE.search(text)
    assert "Authorization" not in text and "Signature=" not in text


def fails(fn, *args, **kw):
    """The StorageError fn raises, with its text checked for secrets."""
    with pytest.raises(StorageError) as info:
        fn(*args, **kw)
    clean(str(info.value))
    clean(repr(info.value))
    return info.value


def write(root, key, data):
    path = os.path.join(root, *key.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


@pytest.fixture
def tree(tmp_path):
    """A small zarr-like bucket content: metadata, chunks, an empty file."""
    root = tmp_path / "bucket"
    write(root, "plain.txt", b"hello world, 0123456789")
    write(root, "empty.bin", b"")
    write(root, "zarr/.zgroup", b'{"zarr_format": 2}')
    write(root, "zarr/.zattrs", b'{"multiscales": []}')
    write(root, "zarr/0/.zarray", b'{"zarr_format": 2, "shape": [4, 4]}')
    for i in range(7):
        for j in range(3):
            write(root, f"zarr/0/{i}/{j}", bytes([i * 10 + j]) * (20 + i))
    write(root, "zarr/0c/other", b"x")  # shares the string prefix "zarr/0" with zarr/0/
    return str(root)


@pytest.fixture
def server(tree):
    srv = S3StandIn(tree, bucket=BUCKET, secret_key=SECRET).start()
    yield srv
    srv.stop()


@pytest.fixture
def client(server):
    c = S3Client(server.endpoint, CREDS, max_connections=4, timeout=5)
    yield c
    c.close()


@pytest.fixture
def fresh_caches():
    s3.clear_clients()
    storage.clear_stores()
    yield
    s3.clear_clients()
    storage.clear_stores()


# ---------------------------------------------------------------------------
# Signature


def test_sigv4_aws_get_object_vector():
    out = sign_v4(
        "GET",
        "examplebucket.s3.amazonaws.com",
        "/test.txt",
        {},
        {"Range": "bytes=0-9"},
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "AKIAIOSFODNN7EXAMPLE",
        "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "us-east-1",
        "20130524T000000Z",
    )
    auth = out["Authorization"]
    assert "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date" in auth
    assert auth.endswith(
        "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
    )
    assert auth.startswith(
        "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request"
    )
    assert out["x-amz-date"] == "20130524T000000Z"
    assert "x-amz-security-token" not in out


def test_sigv4_query_is_sorted_and_encoded():
    a = sign_v4(
        "GET",
        "h",
        "/b",
        {"prefix": "a b/", "list-type": "2"},
        {},
        "x",
        "k",
        "s",
        "us-east-1",
        "20130524T000000Z",
    )
    b = sign_v4(
        "GET",
        "h",
        "/b",
        [("list-type", "2"), ("prefix", "a b/")],
        {},
        "x",
        "k",
        "s",
        "us-east-1",
        "20130524T000000Z",
    )
    assert a == b


def test_sigv4_session_token_is_signed():
    out = sign_v4(
        "GET",
        "h",
        "/b",
        {},
        {},
        "x",
        "k",
        "s",
        "us-east-1",
        "20130524T000000Z",
        session_token=TOKEN,
    )
    assert out["x-amz-security-token"] == TOKEN
    assert "x-amz-security-token" in out["Authorization"]
    assert TOKEN not in out["Authorization"]


# ---------------------------------------------------------------------------
# URLs


@pytest.mark.parametrize(
    "url,expected",
    [
        ("s3://bkt/a/b.zarr", ("bkt", "a/b.zarr")),
        ("s3:bkt/a/b.zarr", ("bkt", "a/b.zarr")),
        ("s3:/bkt/a/b.zarr", ("bkt", "a/b.zarr")),
        ("S3://bkt/a/b.zarr/", ("bkt", "a/b.zarr")),
        ("s3://bkt", ("bkt", "")),
        ("s3://bkt/", ("bkt", "")),
    ],
)
def test_parse_s3_url(url, expected):
    assert s3.parse_s3_url(url) == expected


@pytest.mark.parametrize("url", ["s3://", "s3:", "http://bkt/a", "/local/path", "s3:///a"])
def test_parse_s3_url_rejects(url):
    fails(s3.parse_s3_url, url)


def test_path_helpers(tmp_path):
    assert storage.is_url("s3://b/k") and storage.is_url("S3:b/k") and not storage.is_url("/b/k")
    assert storage.normalize("s3:b/k/a/") == "s3://b/k/a"
    assert storage.normalize("s3://b") == "s3://b"
    assert storage.join("s3://b/k/", "0", "/1/") == "s3://b/k/0/1"
    assert storage.join(str(tmp_path), "0", "1") == os.path.join(str(tmp_path), "0", "1")
    assert storage.basename("s3://b/k/a.zarr/") == "a.zarr"
    assert storage.basename(str(tmp_path) + os.sep) == tmp_path.name
    assert storage.normalize(str(tmp_path) + os.sep) == str(tmp_path)


# ---------------------------------------------------------------------------
# Reads through the stand-in


def test_get_range_suffix_head(client, tree):
    data = b"hello world, 0123456789"
    assert client.get(BUCKET, "plain.txt") == data
    assert client.get_range(BUCKET, "plain.txt", 6, 5) == b"world"
    assert client.get_range(BUCKET, "plain.txt", 18, 100) == data[18:]  # clamped at the end
    assert client.get_suffix(BUCKET, "plain.txt", 4) == b"6789"
    assert client.get_suffix(BUCKET, "plain.txt", 1000) == data
    assert client.head(BUCKET, "plain.txt") == len(data)
    assert client.get(BUCKET, "empty.bin") == b""
    assert client.head(BUCKET, "empty.bin") == 0


def test_missing_key_is_none(client):
    assert client.get(BUCKET, "nope") is None
    assert client.get(BUCKET, "zarr/0/9/9") is None
    assert client.get_range(BUCKET, "nope", 0, 5) is None
    assert client.get_suffix(BUCKET, "nope", 5) is None
    assert client.head(BUCKET, "nope") is None
    assert client.head(BUCKET, "zarr") is None  # a prefix, not an object


def test_range_not_satisfiable(client):
    err = fails(client.get_range, BUCKET, "plain.txt", 1000, 5)
    assert "416" in str(err)


def test_key_with_odd_characters(server, client, tree):
    write(tree, "odd dir/a+b=c&d#e.txt", b"odd")
    assert client.get(BUCKET, "odd dir/a+b=c&d#e.txt") == b"odd"
    assert client.list(BUCKET, "odd dir/")[0] == ["odd dir/a+b=c&d#e.txt"]


def test_list_with_pagination(server, client):
    server.max_page = 5
    keys, prefixes = client.list(BUCKET, "zarr/0/")
    assert prefixes == []
    assert keys == sorted(keys)
    assert keys[0] == "zarr/0/.zarray" and len(keys) == 1 + 7 * 3
    pages = [r for r in server.requests if "list-type" in r[1]]
    assert len(pages) == 5  # 22 keys, 5 per page
    assert sum("continuation-token" in r[1] for r in pages) == 4


def test_list_delimiter(server, client):
    keys, prefixes = client.list(BUCKET, "zarr/", delimiter="/")
    assert keys == ["zarr/.zattrs", "zarr/.zgroup"]
    assert prefixes == ["zarr/0/", "zarr/0c/"]
    server.max_page = 1
    assert client.list(BUCKET, "zarr/", delimiter="/") == (keys, prefixes)
    assert client.list(BUCKET, "nothing/") == ([], [])


# ---------------------------------------------------------------------------
# Failures (each with a wall-clock bound)


def test_unreachable_endpoint():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()  # nothing listens here now
    client = S3Client(f"http://127.0.0.1:{port}", CREDS, timeout=2)
    t0 = time.monotonic()
    err = fails(client.get, BUCKET, "plain.txt")
    assert time.monotonic() - t0 < 5
    assert "127.0.0.1" in str(err) and "s3://bkt/plain.txt" in str(err)


def test_bad_secret_mentions_credentials(server):
    bad = S3Client(server.endpoint, Credentials("TESTACCESSKEY", "wrong" + SECRET), timeout=5)
    t0 = time.monotonic()
    err = fails(bad.get, BUCKET, "plain.txt")
    assert time.monotonic() - t0 < 2  # not retried
    assert "credentials" in str(err) and "SignatureDoesNotMatch" in str(err)
    assert "wrong" not in str(err)
    assert len(server.requests) == 1


@pytest.mark.parametrize("ending", ["\r", "\n", "\r\n", " \r\n"])
@pytest.mark.parametrize("which", ["token", "access key", "both"])
def test_a_credential_with_a_line_ending_never_reaches_an_error_text(server, which, ending):
    """http.client rejects a header value with CR or LF and quotes it in its ValueError: the
    session token and the access key (in the Authorization header) are header values."""
    token = TOKEN + ending if which in ("token", "both") else TOKEN
    access = "TESTACCESSKEY" + ending if which in ("access key", "both") else "TESTACCESSKEY"
    bad = S3Client(server.endpoint, Credentials(access, SECRET, token), timeout=5)
    t0 = time.monotonic()
    err = fails(bad.get, BUCKET, "plain.txt")  # a StorageError, nothing quoted from the headers
    for text in (str(err), repr(err)):
        assert TOKEN not in text and "TESTACCESSKEY" not in text and "AWS4-HMAC" not in text
        assert "TESTSESSION" not in text
    assert "s3://bkt/plain.txt" in str(err)
    assert time.monotonic() - t0 < 1  # not retried
    assert server.requests == []  # nothing was sent
    fails(bad.head, BUCKET, "plain.txt")
    fails(bad.get_range, BUCKET, "plain.txt", 0, 4)
    fails(bad.list, BUCKET, "")
    assert server.requests == []


def test_credentials_from_the_environment_and_the_file_lose_line_endings(tmp_path, server):
    env = {
        "AWS_ACCESS_KEY_ID": "idA\r\n",
        "AWS_SECRET_ACCESS_KEY": SECRET + "\n",
        "AWS_SESSION_TOKEN": " " + TOKEN + "\r\n",
    }
    c = s3.load_credentials(env, home=str(tmp_path))
    assert (c.access_key, c.secret_key, c.session_token) == ("idA", SECRET, TOKEN)
    path = tmp_path / "creds"
    path.write_bytes(
        f"[default]\r\naws_access_key_id = {'TESTACCESSKEY'}\r\n"
        f"aws_secret_access_key = {SECRET}\r\naws_session_token = {TOKEN}\r\n".encode()
    )
    path.chmod(0o600)
    c = s3.load_credentials({"AWS_SHARED_CREDENTIALS_FILE": str(path)}, home=str(tmp_path))
    assert (c.access_key, c.secret_key, c.session_token) == ("TESTACCESSKEY", SECRET, TOKEN)
    assert "\r" not in c.access_key + c.secret_key + c.session_token
    # a whitespace-only token is no token
    env = {"AWS_ACCESS_KEY_ID": "a", "AWS_SECRET_ACCESS_KEY": "b", "AWS_SESSION_TOKEN": " \r\n"}
    assert s3.load_credentials(env, home=str(tmp_path)).session_token is None


def test_unknown_access_key_mentions_credentials(server):
    err = fails(S3Client(server.endpoint, Credentials("NOPE", SECRET)).get, BUCKET, "plain.txt")
    assert "credentials" in str(err) and "InvalidAccessKeyId" in str(err)


def test_missing_bucket(client):
    err = fails(client.get, "other-bucket", "plain.txt")
    assert "no such bucket" in str(err)
    fails(client.list, "other-bucket", "")


def test_hang_times_out(server, monkeypatch):
    monkeypatch.setenv("CHIMERAX_NGFF_S3_TIMEOUT", "1")
    client = S3Client(server.endpoint, CREDS)
    assert client.timeout == 1
    server.hang = True
    t0 = time.monotonic()
    err = fails(client.get, BUCKET, "plain.txt")
    assert time.monotonic() - t0 < 6  # about 3 x timeout at most
    assert "timed out" in str(err)


def test_503_then_success(server, client):
    server.fail_503 = 2
    t0 = time.monotonic()
    assert client.get(BUCKET, "plain.txt") == b"hello world, 0123456789"
    assert time.monotonic() - t0 < 4
    assert len(server.requests) == 3


def test_503_forever_gives_up(server, client):
    server.fail_503 = 10
    err = fails(client.get, BUCKET, "plain.txt")
    assert "503" in str(err) and "SlowDown" in str(err)
    assert len(server.requests) == 3  # one try and two retries


def test_stale_connection_is_retried_without_counting(server, client):
    server.close_after = True
    for _ in range(4):
        assert client.get(BUCKET, "plain.txt") == b"hello world, 0123456789"
    assert server.connections_opened == 4  # a fresh one each time, never an error


def test_keep_alive_reuses_one_connection(server, client):
    for _ in range(10):
        client.get(BUCKET, "plain.txt")
    client.head(BUCKET, "plain.txt")
    client.get(BUCKET, "nope")  # an error reply must not spoil the connection either
    client.list(BUCKET, "zarr/")
    assert server.connections_opened == 1


def test_concurrency_is_bounded_by_the_pool(server, tree):
    for i in range(64):
        write(tree, f"many/{i}", bytes([i]) * (1000 + i))
    client = S3Client(server.endpoint, CREDS, max_connections=4, timeout=10)
    server.reset_counters()
    with ThreadPoolExecutor(64) as pool:
        got = list(pool.map(lambda i: client.get(BUCKET, f"many/{i}"), range(64)))
    assert got == [bytes([i]) * (1000 + i) for i in range(64)]
    assert 1 <= server.max_open <= 4
    assert server.connections_opened <= 4


def test_pool_size_from_environment(server, monkeypatch):
    monkeypatch.setenv("CHIMERAX_NGFF_S3_CONNECTIONS", "3")
    assert S3Client(server.endpoint, CREDS).max_connections == 3
    monkeypatch.setenv("CHIMERAX_NGFF_S3_CONNECTIONS", "junk")
    assert S3Client(server.endpoint, CREDS).max_connections == 16


# ---------------------------------------------------------------------------
# Secrets stay out of text


def test_secrets_not_in_reprs(server, client):
    store = S3Store(BUCKET, "zarr", client)
    for text in (repr(CREDS), str(CREDS), repr(client), str(client), repr(store), str(store)):
        clean(text)
    assert "TESTACCESSKEY" in repr(CREDS)
    assert repr(CREDS) == "Credentials(access_key='TESTACCESSKEY', secret=***)"
    tokened = Credentials("k", SECRET, TOKEN)
    clean(repr(tokened) + str(tokened))


# ---------------------------------------------------------------------------
# Credentials and endpoint


def test_credentials_from_environment(tmp_path):
    env = {"AWS_ACCESS_KEY_ID": "idA", "AWS_SECRET_ACCESS_KEY": SECRET, "AWS_SESSION_TOKEN": TOKEN}
    c = s3.load_credentials(env, home=str(tmp_path))
    assert (c.access_key, c.secret_key, c.session_token) == ("idA", SECRET, TOKEN)


def _credentials_file(tmp_path, mode, text=None):
    path = tmp_path / "creds"
    path.write_text(
        text
        or f"[default]\naws_access_key_id = fileid\n"
        f"aws_secret_access_key = {SECRET}\n\n[other]\naws_access_key_id = otherid\n"
        f"aws_secret_access_key = other%secret\naws_session_token = {TOKEN}\n"
    )
    path.chmod(mode)
    return path


def test_credentials_from_file(tmp_path):
    path = _credentials_file(tmp_path, 0o600)
    env = {"AWS_SHARED_CREDENTIALS_FILE": str(path)}
    c = s3.load_credentials(env, home=str(tmp_path))
    assert (c.access_key, c.secret_key, c.session_token) == ("fileid", SECRET, None)
    c = s3.load_credentials({**env, "AWS_PROFILE": "other"}, home=str(tmp_path))
    assert (c.access_key, c.secret_key, c.session_token) == ("otherid", "other%secret", TOKEN)
    # a half-set environment does not hide the file
    c = s3.load_credentials({**env, "AWS_ACCESS_KEY_ID": "only-the-id"}, home=str(tmp_path))
    assert c.access_key == "fileid"


def test_credentials_from_default_home_file(tmp_path):
    (tmp_path / ".aws").mkdir()
    path = tmp_path / ".aws" / "credentials"
    path.write_text(f"[default]\naws_access_key_id = homeid\naws_secret_access_key = {SECRET}\n")
    path.chmod(0o600)
    assert s3.load_credentials({}, home=str(tmp_path)).access_key == "homeid"


@pytest.mark.skipif(os.name == "nt", reason="file modes")
@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604])
def test_credentials_file_mode_refused(tmp_path, mode):
    path = _credentials_file(tmp_path, mode)
    assert stat.S_IMODE(path.stat().st_mode) == mode
    err = fails(s3.load_credentials, {"AWS_SHARED_CREDENTIALS_FILE": str(path)}, str(tmp_path))
    assert str(path) in str(err) and f"chmod 600 {path}" in str(err)


def test_no_credentials_says_where_it_looked(tmp_path):
    err = fails(s3.load_credentials, {}, str(tmp_path))
    text = str(err)
    assert "AWS_ACCESS_KEY_ID" in text and "AWS_SECRET_ACCESS_KEY" in text
    assert os.path.join(str(tmp_path), ".aws", "credentials") in text
    path = _credentials_file(tmp_path, 0o600, "[default]\naws_access_key_id = x\n")
    err = fails(s3.load_credentials, {"AWS_SHARED_CREDENTIALS_FILE": str(path)}, str(tmp_path))
    assert "[default]" in str(err)


def _lab_file(tmp_path, mode, name="lab-credentials", text=None):
    path = tmp_path / name
    path.write_text(
        text
        or f"[default]\naws_access_key_id = labid\n"
        f"aws_secret_access_key = {SECRET}\naws_session_token = {TOKEN}\n\n"
        f"[other]\naws_access_key_id = otherlabid\naws_secret_access_key = other%secret\n"
    )
    path.chmod(mode)
    return path


def test_lab_file_used_when_nothing_else(tmp_path):
    lab = _lab_file(tmp_path, 0o640)
    env = {"CHIMERAX_NGFF_S3_SHARED_CREDENTIALS": str(lab)}
    c = s3.load_credentials(env, home=str(tmp_path))
    assert (c.access_key, c.secret_key, c.session_token) == ("labid", SECRET, TOKEN)


def test_lookup_order_env_then_user_file_then_lab_file(tmp_path):
    lab = _lab_file(tmp_path, 0o640)
    user = _credentials_file(tmp_path, 0o600)
    env = {"CHIMERAX_NGFF_S3_SHARED_CREDENTIALS": str(lab)}
    both = {**env, "AWS_SHARED_CREDENTIALS_FILE": str(user)}
    keys = {"AWS_ACCESS_KEY_ID": "envid", "AWS_SECRET_ACCESS_KEY": SECRET}
    assert s3.load_credentials({**both, **keys}, home=str(tmp_path)).access_key == "envid"
    assert s3.load_credentials(both, home=str(tmp_path)).access_key == "fileid"
    # a user file without the profile falls through to the lab file
    other = {**both, "AWS_PROFILE": "missing"}
    assert s3.load_credentials(other, home=str(tmp_path)).access_key == "labid"
    assert s3.load_credentials(env, home=str(tmp_path)).access_key == "labid"


def test_lab_file_ignores_aws_profile(tmp_path):
    lab = _lab_file(tmp_path, 0o640)
    env = {"CHIMERAX_NGFF_S3_SHARED_CREDENTIALS": str(lab), "AWS_PROFILE": "other"}
    assert s3.load_credentials(env, home=str(tmp_path)).access_key == "labid"


def test_lab_file_default_path_when_env_unset(tmp_path, monkeypatch):
    lab = _lab_file(tmp_path, 0o640)
    monkeypatch.setattr(s3, "DEFAULT_SHARED_CREDENTIALS", str(lab))
    assert s3.load_credentials({}, home=str(tmp_path)).access_key == "labid"


def test_lab_file_off_when_env_empty(tmp_path, monkeypatch):
    lab = _lab_file(tmp_path, 0o640)
    monkeypatch.setattr(s3, "DEFAULT_SHARED_CREDENTIALS", str(lab))
    err = fails(s3.load_credentials, {"CHIMERAX_NGFF_S3_SHARED_CREDENTIALS": ""}, str(tmp_path))
    assert "no S3 credentials" in str(err) and "lab file" not in str(err)


@pytest.mark.skipif(os.name == "nt", reason="file modes")
@pytest.mark.parametrize("mode", [0o640, 0o600, 0o440, 0o400])
def test_lab_file_mode_accepted(tmp_path, mode):
    lab = _lab_file(tmp_path, mode)
    env = {"CHIMERAX_NGFF_S3_SHARED_CREDENTIALS": str(lab)}
    assert s3.load_credentials(env, home=str(tmp_path)).access_key == "labid"


@pytest.mark.skipif(os.name == "nt", reason="file modes")
@pytest.mark.parametrize("mode", [0o660, 0o644, 0o604, 0o642, 0o666])
def test_lab_file_mode_refused(tmp_path, mode):
    lab = _lab_file(tmp_path, mode)
    assert stat.S_IMODE(lab.stat().st_mode) == mode
    env = {"CHIMERAX_NGFF_S3_SHARED_CREDENTIALS": str(lab)}
    err = fails(s3.load_credentials, env, str(tmp_path))
    assert str(lab) in str(err) and f"chmod 640 {lab}" in str(err)
    assert SECRET not in str(err)


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs a user that file modes apply to",
)
def test_unreadable_lab_file_is_no_credentials(tmp_path):
    lab = _lab_file(tmp_path, 0o000)
    env = {"CHIMERAX_NGFF_S3_SHARED_CREDENTIALS": str(lab)}
    err = fails(s3.load_credentials, env, str(tmp_path))
    assert "no S3 credentials" in str(err) and "(not readable)" in str(err)


def test_no_credentials_names_the_lab_file(tmp_path):
    lab = tmp_path / "absent"
    env = {"CHIMERAX_NGFF_S3_SHARED_CREDENTIALS": str(lab)}
    text = str(fails(s3.load_credentials, env, str(tmp_path)))
    assert text.endswith(f", and for the lab file {lab} (not found)")
    lab = _lab_file(tmp_path, 0o640, text="[default]\naws_access_key_id = x\n")
    env = {"CHIMERAX_NGFF_S3_SHARED_CREDENTIALS": str(lab)}
    text = str(fails(s3.load_credentials, env, str(tmp_path)))
    assert text.endswith(f", and for the lab file {lab} (no complete [default] profile)")


def test_endpoint_precedence(tmp_path):
    config = tmp_path / "config"
    config.write_text(
        "[default]\nendpoint_url = https://from-config:1\n\n"
        "[profile lab]\nendpoint_url = https://lab-config:2\n"
    )
    env = {"AWS_CONFIG_FILE": str(config)}
    assert s3.endpoint_from_env(env, str(tmp_path)) == "https://from-config:1"
    assert (
        s3.endpoint_from_env({**env, "AWS_PROFILE": "lab"}, str(tmp_path)) == "https://lab-config:2"
    )
    assert (
        s3.endpoint_from_env({**env, "AWS_ENDPOINT_URL": "https://generic:3"}, str(tmp_path))
        == "https://generic:3"
    )
    both = {**env, "AWS_ENDPOINT_URL": "https://generic:3", "AWS_ENDPOINT_URL_S3": "https://s3:4"}
    assert s3.endpoint_from_env(both, str(tmp_path)) == "https://s3:4"
    assert s3.endpoint_from_env({}, str(tmp_path)) == "https://endor.sdstate.edu:9000"


def test_region_precedence():
    assert s3.region_from_env({}) == "us-east-1"
    assert s3.region_from_env({"AWS_DEFAULT_REGION": "d"}) == "d"
    assert s3.region_from_env({"AWS_DEFAULT_REGION": "d", "AWS_REGION": "r"}) == "r"


def test_get_client_is_shared_per_endpoint(server, tmp_path, monkeypatch, fresh_caches):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "TESTACCESSKEY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    a = s3.get_client(server.endpoint)
    assert s3.get_client(server.endpoint) is a
    assert s3.get_client(server.endpoint, Credentials("TESTACCESSKEY", SECRET)) is a
    assert s3.get_client(server.endpoint, Credentials("another", SECRET)) is not a
    assert s3.get_client("http://127.0.0.1:1") is not a
    assert a.get(BUCKET, "plain.txt") == b"hello world, 0123456789"


# ---------------------------------------------------------------------------
# Storage interface


def _stores(server, client, tree):
    return {
        "root": (LocalStore(tree), S3Store(BUCKET, "", client)),
        "prefixed": (LocalStore(os.path.join(tree, "zarr")), S3Store(BUCKET, "zarr/", client)),
    }


def test_local_and_s3_stores_agree(server, client, tree):
    for name, (local, remote) in _stores(server, client, tree).items():
        keys = [
            "plain.txt",
            "empty.bin",
            ".zattrs",
            ".zgroup",
            "0/.zarray",
            "0/3/1",
            "0/6/2",
            "missing",
            "0/9/9",
            "0",
            "0/",
            "nope/deeper/key",
        ]
        for key in keys:
            if local.exists(key) != remote.exists(key):
                pytest.fail(f"{name}: exists({key!r}) differs")
        for key in keys:
            if os.path.isdir(local._path(key)):
                continue  # reading a directory is an error locally, a missing key remotely
            data = local.read(key)
            assert data == remote.read(key), (name, key)
            if data is None:
                for store in (local, remote):
                    assert store.read_range(key, 3, 8) is None
                    assert store.read_suffix(key, 5) is None
                continue
            if data:
                assert local.read_range(key, 3, 8) == remote.read_range(key, 3, 8), (name, key)
                assert local.read_range(key, 0, 4000) == remote.read_range(key, 0, 4000)
                assert local.read_suffix(key, 5) == remote.read_suffix(key, 5), (name, key)
                assert local.read_suffix(key, 4000) == remote.read_suffix(key, 4000)
                assert local.read_range(key, 3, 8) == data[3:11]
                for store in (local, remote):
                    fails(store.read_range, key, len(data), 5)
            else:
                for store in (local, remote):
                    fails(store.read_suffix, key, 5)
        for prefix in ("", "0/", "0/3/", "0", "0/3", ".z", "zz", "0/.zarray"):
            assert local.list(prefix) == remote.list(prefix), (name, prefix)
        assert local.exists("0/0") is False and local.exists("") is False
        assert remote.exists("0/0") is False


def test_store_listing_contents(server, client):
    remote = S3Store(BUCKET, "zarr", client)
    assert remote.list("0c") == ["0c/other"]
    assert remote.list("0") == sorted(
        ["0c/other", "0/.zarray"] + [f"0/{i}/{j}" for i in range(7) for j in range(3)]
    )
    assert remote.list("0/6") == ["0/6/0", "0/6/1", "0/6/2"]


def test_urls(tree, client):
    assert S3Store(BUCKET, "", client).url() == "s3://bkt"
    assert S3Store(BUCKET, "", client).url("a/b") == "s3://bkt/a/b"
    assert S3Store(BUCKET, "x/y", client).url() == "s3://bkt/x/y"
    assert S3Store(BUCKET, "x/y/", client).url("a/b") == "s3://bkt/x/y/a/b"
    local = LocalStore(tree)
    assert local.url() == tree
    assert local.url("a/b") == os.path.join(tree, "a", "b")


def test_s3store_caches_metadata_only(server, client):
    store = S3Store(BUCKET, "zarr", client)
    server.reset_counters()
    for _ in range(5):
        assert store.read(".zattrs") == b'{"multiscales": []}'
        assert store.read("zarr.json") is None  # absence is remembered too
        assert store.exists(".zgroup")
        assert store.read("0/.zarray") is not None
    assert len(server.requests) == 4
    server.reset_counters()
    for _ in range(3):
        store.read("0/1/1")
        store.exists("0/1/1")
    assert len(server.requests) == 6  # chunk data and plain keys are never cached


def test_resolve(server, tree, monkeypatch, tmp_path, fresh_caches):
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", server.endpoint)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "TESTACCESSKEY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    store, key = storage.resolve("s3://bkt/zarr/0")
    assert key == "zarr/0"
    assert store.url(key) == "s3://bkt/zarr/0"
    assert store.read(key + "/.zarray") == b'{"zarr_format": 2, "shape": [4, 4]}'
    store2, key2 = storage.resolve("s3:bkt/zarr/0/.zarray")
    assert store2 is store and key2 == "zarr/0/.zarray"  # one store (and cache) per bucket
    other, _ = storage.resolve("s3://elsewhere/x")
    assert other is not store

    local, key = storage.resolve(os.path.join(tree, "zarr") + os.sep)
    assert local.url(key) == os.path.join(tree, "zarr")
    assert local.read(key + "/.zgroup") == b'{"zarr_format": 2}'
    parent, name = storage.resolve(tree)
    assert parent.list(name + "/zarr/0c") == [name + "/zarr/0c/other"]


def test_resolve_without_credentials_is_a_clear_error(tmp_path, monkeypatch, fresh_caches):
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "absent"))
    err = fails(storage.resolve, "s3://bkt/x")
    assert "AWS_ACCESS_KEY_ID" in str(err)
