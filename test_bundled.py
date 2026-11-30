import functools
import tempfile
import threading
import urllib.request
import urllib.error
from pathlib import Path
from http.server import ThreadingHTTPServer
from serve_bundled import RangeHandler

with tempfile.TemporaryDirectory() as directory:
    data = bytes(range(256)) * 100
    Path(directory, "fixture.bin").write_bytes(data)
    handler = functools.partial(RangeHandler, directory=directory)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/fixture.bin"
            for start, end in [(0, 7), (123, 987), (len(data)-10, len(data)-1)]:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})) as response:
                    assert response.status == 206
                    assert response.headers["Content-Range"] == f"bytes {start}-{end}/{len(data)}"
                    assert response.read() == data[start:end+1]
            try:
                urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={len(data)}-"}))
                raise AssertionError("Expected 416")
            except urllib.error.HTTPError as error:
                assert error.code == 416
            with urllib.request.urlopen(url) as response:
                assert response.read() == data
            print("PASS HTTP range, EOF, invalid range and ordinary GET")
        finally:
            server.shutdown()
