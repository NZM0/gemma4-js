"""Development-only HTTPS server with bounded HTTP byte-range responses."""
import argparse
import os
from pathlib import Path
import re
import ssl
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class RangeHandler(SimpleHTTPRequestHandler):
    # Development only: HTML and all imported modules must be from one build.
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_head(self):
        self.remaining = None
        header = self.headers.get("Range")
        if not header:
            # Do not allow a stale module to survive a conditional 304 response.
            if "If-Modified-Since" in self.headers:
                del self.headers["If-Modified-Since"]
            return super().send_head()
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return None
        file = path.open("rb")
        size = os.fstat(file.fileno()).st_size
        match = re.fullmatch(r"bytes=(\d+)-(\d*)", header)
        start = int(match[1]) if match else size
        end = min(int(match[2]), size - 1) if match and match[2] else size - 1
        if start >= size or end < start:
            file.close()
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        self.remaining = end - start + 1
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(self.remaining))
        self.end_headers()
        file.seek(start)
        return file

    def copyfile(self, source, outputfile):
        if self.remaining is None:
            return super().copyfile(source, outputfile)
        while self.remaining:
            block = source.read(min(self.remaining, 64 * 1024))
            if not block:
                break
            outputfile.write(block)
            self.remaining -= len(block)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cert", type=Path, default=Path.home() / "local-https/cert.pem")
    parser.add_argument("--key", type=Path, default=Path.home() / "local-https/key.pem")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(args.cert), str(args.key))
    with ThreadingHTTPServer(("0.0.0.0", args.port), RangeHandler) as server:
        server.socket = context.wrap_socket(server.socket, server_side=True)
        print(f"HTTPS Range server on port {args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
