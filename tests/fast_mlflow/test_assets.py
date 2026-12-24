import gzip

import pytest

from mlflow.server import app

pytest.importorskip("zopfli")
brotli = pytest.importorskip("brotli")
zstd = pytest.importorskip("zstandard")

from dev.fast_mlflow.precompress import precompress


@pytest.mark.parametrize(
    ("accept", "encoding", "decoder"),
    [
        ("br,gzip,zstd", "br", brotli.decompress),
        ("br;q=0,gzip", "gzip", gzip.decompress),
        ("zstd", "zstd", zstd.ZstdDecompressor().decompress),
        ("identity", None, bytes),
    ],
)
def test_precompressed_assets(tmp_path, monkeypatch, accept, encoding, decoder):
    monkeypatch.setattr(app, "static_folder", str(tmp_path))
    monkeypatch.setenv("MLFLOW_FAST_READS", "true")
    html = b"<!doctype html><html><head></head><body></body></html>"
    (tmp_path / "index.html").write_bytes(html)
    file = tmp_path / "main.aabbccdd.js"
    raw = b"const value = 'Hello';\n" * 150
    file.write_bytes(raw)
    first = precompress(tmp_path)
    assert first["identity"] == len(raw)
    assert first == precompress(tmp_path)
    file.touch()  # A wheel can unpack the source file after its encoded variants.
    headers = {"Accept-Encoding": accept}
    url = "/static-files/" + file.name
    with app.test_client() as client:
        assert b'meta name="mlflow-fast-reads"' in client.get("/").data
        response = client.get(url, headers=headers)
        assert response.status_code == 200
        assert response.mimetype == "application/javascript"
        assert response.cache_control.immutable
        assert response.headers.get("Content-Encoding") == encoding
        assert "Accept-Encoding" in response.vary
        assert decoder(response.data) == raw
        assert (
            client.get(
                url, headers={**headers, "If-None-Match": response.headers["ETag"]}
            ).status_code
            == 304
        )
        partial = client.get(url, headers={**headers, "Range": "bytes=0-8"})
        assert partial.status_code == 206
        assert partial.data == raw[:9]
        assert "Content-Encoding" not in partial.headers
        assert client.get("/static-files/../secret.js").status_code == 404
        for ext in (".br", ".zst", ".gz"):
            (tmp_path / (file.name + ext)).write_bytes(b"broken")
        damaged = client.get(url, headers=headers)
        assert not damaged.headers.get("Content-Encoding")
        assert damaged.data == raw
        precompress(tmp_path)
        file.write_bytes(b"new")
        assert client.get(url, headers=headers).data == b"new"
        monkeypatch.setenv("MLFLOW_FAST_READS", "false")
        assert client.get("/").data == html
        assert client.get(url, headers=headers).data == b"new"
