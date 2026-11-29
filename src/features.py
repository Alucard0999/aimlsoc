import ipaddress
from urllib.parse import urlsplit
import pandas as pd
import tldextract

_EXT = tldextract.TLDExtract(include_psl_private_domains=True)

KEYWORDS = (
    "login", "signin", "verify", "secure", "account", "update",
    "confirm", "bank", "password", "wallet", "support", "billing",
)


def normalize_url(u, assume_scheme=None):
    u = str(u).strip()
    if assume_scheme and "://" not in u:
        u = assume_scheme + "://" + u
    try:
        p = urlsplit(u)
        if not p.scheme or not p.netloc:
            return None
        return p._replace(
            scheme=p.scheme.lower(),
            netloc=p.netloc.lower(),
            path=p.path.rstrip("/"),
        ).geturl()
    except ValueError:
        return None


def _host_parts(url):
    p = urlsplit(url)
    host = p.hostname or ""
    is_ip = False
    try:
        ipaddress.ip_address(host)
        is_ip = True
    except ValueError:
        pass
    if host.startswith("www."):
        host = host[4:]
    if is_ip:
        return p, host, 0, 0, True
    e = _EXT(host)
    n_sub = len([s for s in e.subdomain.split(".") if s])
    return p, host, n_sub, len(e.suffix), False


def extract_features_full(url):
    p, host, n_sub, tld_len, is_ip = _host_parts(url)
    n = len(url)
    digits = sum(c.isdigit() for c in url)
    low = url.lower()
    return {
        "url_len": n,
        "host_len": len(host),
        "path_len": len(p.path),
        "query_len": len(p.query),
        "n_dots": url.count("."),
        "n_hyphens": url.count("-"),
        "n_underscores": url.count("_"),
        "n_digits": digits,
        "digit_ratio": digits / n if n else 0.0,
        "n_slashes": url.count("/"),
        "n_at": url.count("@"),
        "n_qmark": url.count("?"),
        "n_eq": url.count("="),
        "n_amp": url.count("&"),
        "n_percent": url.count("%"),
        "n_subdomains": n_sub,
        "is_ip": int(is_ip),
        "is_https": int(p.scheme == "https"),
        "n_keywords": sum(low.count(k) for k in KEYWORDS),
    }


def extract_features_host(url):
    p, host, n_sub, tld_len, is_ip = _host_parts(url)
    n = len(host)
    digits = sum(c.isdigit() for c in host)
    low = host.lower()
    return {
        "host_len": n,
        "host_dots": host.count("."),
        "host_hyphens": host.count("-"),
        "host_underscores": host.count("_"),
        "host_digits": digits,
        "host_digit_ratio": digits / n if n else 0.0,
        "n_subdomains": n_sub,
        "tld_len": tld_len,
        "is_ip": int(is_ip),
        "has_punycode": int("xn--" in low),
        "n_keywords": sum(low.count(k) for k in KEYWORDS),
    }


def build_matrix(urls, kind):
    fn = extract_features_full if kind == "full" else extract_features_host
    return pd.DataFrame([fn(u) for u in urls])