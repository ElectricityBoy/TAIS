"""Exemplo de extração via Zabbix API exatamente como em um Zabbix real.

Uso (com o Mock rodando):  python examples/test_extraction.py --url http://127.0.0.1:8000/api_jsonrpc.php
"""

from __future__ import annotations

import argparse
import json
from typing import Any

EXPECTED_STEP = 60


class ZabbixClient:
    def __init__(self, api_url: str, http: Any) -> None:
        self.api_url = api_url
        self.http = http
        self.token: str | None = None
        self._id = 0

    def call(self, method: str, params: Any) -> Any:
        self._id += 1
        headers = {"Content-Type": "application/json-rpc"}
        if self.token and method not in ("apiinfo.version", "user.login"):
            headers["Authorization"] = f"Bearer {self.token}"
        resp = self.http.post(
            self.api_url,
            json={"jsonrpc": "2.0", "method": method, "params": params, "id": self._id},
            headers=headers,
        )
        resp.raise_for_status()
        body = resp.json()
        if "error" in body:
            raise RuntimeError(f"{method}: {body['error']}")
        return body["result"]

    def login(self, username: str, password: str) -> None:
        self.token = self.call("user.login", {"username": username, "password": password})


def run_extraction_demo(
    api_url: str,
    username: str = "Admin",
    password: str = "zabbix",
    client: Any | None = None,
    sample_size: int = 8,
) -> dict[str, Any]:
    own_client = client is None
    if own_client:
        import httpx

        client = httpx.Client(timeout=60.0)
    try:
        zbx = ZabbixClient(api_url, client)
        version = zbx.call("apiinfo.version", [])
        zbx.login(username, password)

        hosts = zbx.call(
            "host.get",
            {"output": ["hostid", "host"], "search": {"host": "CLB_SUB_*_VST"}, "searchWildcardsEnabled": True},
        )
        items = zbx.call(
            "item.get",
            {
                "output": ["itemid", "hostid", "key_", "value_type", "units"],
                "hostids": [h["hostid"] for h in hosts],
                "filter": {"key_": ["icmpping", "icmppingsec", "icmppingloss"]},
            },
        )
        items_by_host: dict[str, dict[str, dict[str, str]]] = {}
        for it in items:
            items_by_host.setdefault(it["hostid"], {})[it["key_"]] = it

        sample = hosts[:sample_size]
        missing_minutes = 0
        outage_minutes = 0
        per_host: list[dict[str, Any]] = []
        for h in sample:
            host_items = items_by_host[h["hostid"]]
            ping_rows = zbx.call(
                "history.get",
                {"history": 3, "itemids": host_items["icmpping"]["itemid"], "sortfield": "clock", "sortorder": "ASC"},
            )
            sec_rows = zbx.call(
                "history.get",
                {"history": 0, "itemids": host_items["icmppingsec"]["itemid"], "sortfield": "clock", "sortorder": "ASC"},
            )
            clocks = [int(r["clock"]) for r in ping_rows]
            # Buraco de coleta = timestamp ausente (nunca tratar como ping=0)
            gaps = sum((b - a) // EXPECTED_STEP - 1 for a, b in zip(clocks, clocks[1:]) if b - a > EXPECTED_STEP)
            downs = sum(1 for r in ping_rows if r["value"] == "0")
            online_lat = [float(r["value"]) for r in sec_rows if float(r["value"]) > 0]
            missing_minutes += gaps
            outage_minutes += downs
            per_host.append(
                {
                    "host": h["host"],
                    "samples": len(ping_rows),
                    "missing_min": gaps,
                    "outage_min": downs,
                    "median_ms": round(sorted(online_lat)[len(online_lat) // 2], 1) if online_lat else None,
                }
            )

        zbx.call("user.logout", [])
        return {
            "api_version": version,
            "total_hosts": len(hosts),
            "total_items": len(items),
            "sample_hosts_extracted": len(sample),
            "detected_missing_minutes": missing_minutes,
            "detected_outage_minutes": outage_minutes,
            "per_host": per_host,
        }
    finally:
        if own_client:
            client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extração de teste contra a Zabbix API (mock ou real)")
    parser.add_argument("--url", default="http://127.0.0.1:8000/api_jsonrpc.php")
    parser.add_argument("--user", default="Admin")
    parser.add_argument("--password", default="zabbix")
    args = parser.parse_args()
    print(json.dumps(run_extraction_demo(args.url, args.user, args.password), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
