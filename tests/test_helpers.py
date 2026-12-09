"""test_helpers.py - shared fixtures for the test_*.py scripts (fake LLM server, table builders)."""
import csv
import sys
from pathlib import Path
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

# x ranges of the 5 columns of the synthetic balance-sheet layout: name | code | note | value 1 | value 2
COLUMN_X = [(0, 800), (800, 940), (940, 1080), (1080, 1480), (1480, 1830)]


def fmt_vn(v: int) -> str:
    """1234567 -> '1.234.567'; -1234 -> '(1.234)'."""
    s = f"{abs(v):,}".replace(",", ".")
    return f"({s})" if v < 0 else s


def ocr_item(text, col, y, xr=COLUMN_X):
    """One OCR line centred in column `col` at height y."""
    x = (xr[col][0] + xr[col][1]) / 2
    return {"text": text, "bbox": [round(x - 40), round(y - 15), round(x + 40), round(y + 15)]}


def geo_cell(r, c, text, items, xr=COLUMN_X):
    """A step-6 style cell with its OCR lines ("items")."""
    return {"position": [r, c, 1, 1], "bbox": [xr[c][0], 0, xr[c][1], 10], "text": text, "items": items}


def grid_cells(rows):
    """[[text, ...], ...] -> cells without coordinates."""
    return [{"position": [r, c, 1, 1], "text": t} for r, row in enumerate(rows) for c, t in enumerate(row)]


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root
from utils.common import REFERENCE_CSV  # noqa: E402


def load_reference_rows(path=REFERENCE_CSV):
    """Flat reference CSV -> [(code, name, statement)]."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [(r["code"].strip(), r["name"].strip(), (r.get("statement") or "").strip())
                for r in csv.DictReader(f)]


def reference_for(statement, path=REFERENCE_CSV):
    return [(c, n) for c, n, st in load_reference_rows(path) if st == statement]


class QuietHandler(BaseHTTPRequestHandler):
    """Base handler for fake LLM servers: no request logging + JSON helpers."""

    def log_message(self, *a):
        pass

    def read_json(self):
        return json.loads(self.rfile.read(int(self.headers["Content-Length"])))

    def send_json(self, obj, status=200, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(json.dumps(obj).encode())

    def send_chat(self, content: str):
        """200 OK with an OpenAI-style chat completion."""
        self.send_json({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})


def start_server(handler) -> str:
    """Start a fake OpenAI-compatible server in a thread. -> base URL."""
    srv = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_port}/v1"
