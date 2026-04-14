import requests
import re

_session = None
_crumb   = None

def _init():
    global _session, _crumb
    s = requests.Session()
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/123.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
    })
    s.get("https://finance.yahoo.com", timeout=10)
    r = s.get("https://query2.finance.yahoo.com/v1/test/csrfToken", timeout=10)
    _crumb   = r.text.strip()
    _session = s

def get_session():
    global _session
    if _session is None:
        _init()
    return _session

def get_crumb():
    global _crumb
    if _crumb is None:
        _init()
    return _crumb

def reset():
    global _session, _crumb
    _session = None
    _crumb   = None