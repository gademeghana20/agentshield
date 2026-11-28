"""Fill a RUNNING AgentShield with demo data: register the three built-in demo targets and scan each one.

    python scripts/seed_demo.py [--api http://127.0.0.1:8000] [--key THE_API_KEY] [--scans 2]

It talks to the API over HTTP using only the standard library, so it works against your laptop, a container or a hosted copy.
Run it once and the dashboard has something real to show: three applications, their scans, a history to compare and a risk trend.

  * Safe to run again: an application that already exists is reused, and --scans more scans are added to each.
  * The demo targets are deterministic, so two scans of the same target give the same result. The trend of one target is therefore
    flat by design; the interesting comparison is between the three targets (careless vs strict vs plain).
  * Nothing here is sent anywhere except the API address you give it.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request


class SeedError(Exception):
    pass


def call(method: str, url: str, body: dict | None = None, key: str | None = None, timeout: float = 180.0) -> tuple[int, object]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    if body is not None:
        request.add_header("Content-Type", "application/json")
    if key:
        request.add_header("X-API-Key", key)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            status, raw = reply.status, reply.read().decode()
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read().decode()
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, raw


def seed(api: str, key: str | None, scans: int, log=print) -> list[dict]:
    """Register the demo targets and scan each `scans` times. Returns one summary per target."""
    status, targets = call("GET", f"{api}/targets", key=key)
    if status == 401:
        raise SeedError("the API refused the request: it needs an API key (use --key)")
    if status != 200 or not isinstance(targets, list):
        raise SeedError(f"could not list the demo targets (status {status})")
    status, existing = call("GET", f"{api}/applications", key=key)
    if status != 200:
        raise SeedError(f"could not list applications (status {status})")
    by_name = {app["name"]: app for app in existing}

    summaries = []
    for target in targets:
        app = by_name.get(target["name"])
        if app is None:
            status, app = call("POST", f"{api}/applications", {"name": target["name"], "base_url": target["base_url"],
                                                                "description": target["description"]}, key=key)
            if status != 201:
                raise SeedError(f"could not register {target['name']} (status {status}: {app})")
            log(f"registered {target['name']}")
        else:
            log(f"{target['name']} is already registered")
        last = None
        for number in range(1, scans + 1):
            status, scan = call("POST", f"{api}/scans", {"application_id": app["id"]}, key=key)
            if status != 201 or scan.get("status") != "completed":
                raise SeedError(f"the scan of {target['name']} did not complete (status {status})")
            last = scan
            log(f"  scan {number}/{scans} of {target['name']}: {scan['summary']['risk']['level']} risk, scan id {scan['id']}")
        summaries.append({"name": target["name"], "application_id": app["id"], "scan_id": last["id"], "level": last["summary"]["risk"]["level"]})
    return summaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--key", default=None, help="the API key, if the API was started with one")
    parser.add_argument("--scans", type=int, default=2, help="how many scans to run per target (default 2)")
    args = parser.parse_args(argv)
    if not 1 <= args.scans <= 10:
        print("--scans must be between 1 and 10")
        return 1
    try:
        summaries = seed(args.api.rstrip("/"), args.key, args.scans)
    except SeedError as error:
        print(f"SEED FAILED: {error}")
        return 1
    except (urllib.error.URLError, OSError) as error:
        print(f"SEED FAILED: could not reach the API ({error})")
        return 1
    print("\nDone: " + ", ".join(f"{s['name']} ({s['level']})" for s in summaries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
