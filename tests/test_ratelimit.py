"""test_ratelimit.py - a 429 with a too-long wait stops and names the limit; a short wait retries as before."""

import time

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python <folder>/<file>.py` works

from utils import llm_client as L
from tests.test_helpers import QuietHandler, start_server

MODE = {"retry_after": "9999", "n": 0}
MSG = ("Rate limit reached for model `m` in organization `o` service tier `on_demand` on tokens per day (TPD): "
       "Limit 500000, Used 499000, Requested 5000. Please try again in 19m16s.")


class H(QuietHandler):
    def do_POST(self):
        self.read_json()
        MODE["n"] += 1
        if MODE["retry_after"] is not None and MODE["n"] <= int(MODE.get("fail_first", 99)):
            self.send_json({"error": {"message": MSG}}, 429, {"Retry-After": MODE["retry_after"]})
            return
        self.send_chat('{"rows": []}')


def main():
    url = start_server(H)
    assert L.rate_limit_kind(MSG) == "tokens per day (TPD)", L.rate_limit_kind(MSG)
    # 1156 s wait > max_wait -> stop IMMEDIATELY and name the limit
    t0 = time.time()
    llm = L.LLM(url, "m", None, max_wait=600)
    try:
        llm.chat_json("s", "u")
        raise AssertionError("must stop")
    except L.LLMRateLimited as e:
        assert "tokens per day (TPD)" in str(e) and "re-run" in str(e), e
        assert isinstance(e, L.LLMFatal)
    assert time.time() - t0 < 5 and MODE["n"] == 1, (time.time() - t0, MODE)
    # short wait (0 s) -> retry normally, then succeed
    MODE.update({"retry_after": "0", "n": 0, "fail_first": 2})
    llm = L.LLM(url, "m", None, max_wait=600)
    assert llm.chat_json("s", "u") == {"rows": []} and MODE["n"] == 3
    print("RATELIMIT: ALL TESTS PASSED")


if __name__ == "__main__":
    main()
