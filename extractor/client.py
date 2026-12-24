"""Cliente resiliente Zabbix JSON-RPC 2.0 (Zabbix 6.x/7.x) com retry exponencial e re-login."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any

import httpx

logger = logging.getLogger("extractor.client")

PUBLIC_METHODS = frozenset({"apiinfo.version", "user.login"})
TARGET_ITEM_KEYS = ("icmpping", "icmppingsec", "icmppingloss")


class ZabbixRpcClientError(RuntimeError):
    """Erro retornado pelo envelope JSON-RPC 2.0 da Zabbix API."""

    def __init__(self, method: str, code: int, message: str, data: str) -> None:
        super().__init__(f"Zabbix RPC error on {method} [{code}] {message}: {data}")
        self.method = method
        self.code = code
        self.message = message
        self.data = data

    @property
    def is_not_authorized(self) -> bool:
        text = f"{self.message} {self.data}".lower()
        return self.code in (-32602, -32500) and (
            "not authorized" in text
            or "session terminated" in text
            or "re-login" in text
            or "authorisation is not valid" in text
        )


@dataclass(frozen=True)
class HostRecord:
    hostid: int
    host: str


@dataclass(frozen=True)
class ItemRecord:
    itemid: int
    hostid: int
    key_: str
    value_type: int
    lastclock: int


class ZabbixApiClient:
    """Cliente HTTP/JSON-RPC 2.0 compatível com Zabbix 6.x e 7.x."""

    def __init__(
        self,
        api_url: str,
        username: str | None = None,
        password: str | None = None,
        api_token: str | None = None,
        verify_ssl: bool = True,
        timeout_sec: float = 60.0,
        max_retries: int = 4,
        backoff_base_sec: float = 0.5,
        http_client: Any | None = None,
    ) -> None:
        self.api_url = api_url
        self.username = username
        self.password = password
        self._static_token = api_token
        self.token: str | None = api_token
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_sec = max(0.0, float(backoff_base_sec))
        self._owns_http = http_client is None
        self._http = (
            httpx.Client(timeout=timeout_sec, verify=verify_ssl)
            if http_client is None
            else http_client
        )
        self._req_id = 0
        self._logged_in_via_credentials = False
        self.retry_count = 0
        self.relogin_count = 0

    def close(self) -> None:
        if self._owns_http and hasattr(self._http, "close"):
            self._http.close()

    def __enter__(self) -> ZabbixApiClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def can_relogin(self) -> bool:
        return self._static_token is None and bool(self.username) and self.password is not None

    def get_api_version(self) -> str:
        return str(self.call("apiinfo.version", []))

    def login(self) -> str:
        if self._static_token:
            self.token = self._static_token
            self._logged_in_via_credentials = False
            return self.token

        if not self.username or self.password is None:
            raise ValueError("Credenciais Zabbix ausentes (informe username/password ou ZABBIX_API_TOKEN).")

        # Zabbix 6.4+ e 7.x usam "username"; Zabbix 6.0 aceita "username" ou "user" (fallback se necessário)
        try:
            tok = self.call(
                "user.login",
                {"username": self.username, "password": self.password},
                _allow_relogin=False,
            )
        except ZabbixRpcClientError as err:
            if err.code == -32602 and "username" in err.data.lower() and "unexpected" in err.data.lower():
                tok = self.call(
                    "user.login",
                    {"user": self.username, "password": self.password},
                    _allow_relogin=False,
                )
            else:
                raise

        self.token = str(tok)
        self._logged_in_via_credentials = True
        logger.info("Autenticado com sucesso na Zabbix API como '%s'.", self.username)
        return self.token

    def logout(self) -> None:
        if self._logged_in_via_credentials and self.token:
            try:
                self.call("user.logout", [], _allow_relogin=False)
            except Exception as exc:  # pragma: no cover - logout best-effort
                logger.warning("Falha não-crítica ao encerrar sessão Zabbix: %s", exc)
            finally:
                self.token = None
                self._logged_in_via_credentials = False

    def call(self, method: str, params: Any, *, _allow_relogin: bool = True) -> Any:
        if method not in PUBLIC_METHODS and not self.token:
            self.login()

        relogin_attempted = False
        attempt = 0

        while True:
            self._req_id += 1
            headers = {"Content-Type": "application/json-rpc"}
            if method not in PUBLIC_METHODS and self.token:
                headers["Authorization"] = f"Bearer {self.token}"

            payload = {
                "jsonrpc": "2.0",
                "method": method,
                "params": params,
                "id": self._req_id,
            }

            try:
                response = self._http.post(self.api_url, json=payload, headers=headers)
            except (httpx.TransportError, httpx.TimeoutException, OSError) as exc:
                if attempt >= self.max_retries:
                    logger.error(
                        "Falha definitiva de transporte em %s após %d tentativas: %s",
                        method,
                        attempt + 1,
                        exc,
                    )
                    raise
                delay = self.backoff_base_sec * (2**attempt)
                self.retry_count += 1
                attempt += 1
                logger.warning(
                    "Erro transitório em %s (%s). Retry %d/%d em %.3fs...",
                    method,
                    exc,
                    attempt,
                    self.max_retries,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)
                continue

            status = int(response.status_code)
            if status >= 500 or status == 429:
                if attempt >= self.max_retries:
                    response.raise_for_status()
                delay = self.backoff_base_sec * (2**attempt)
                self.retry_count += 1
                attempt += 1
                logger.warning(
                    "HTTP %d transitório em %s. Retry %d/%d em %.3fs...",
                    status,
                    method,
                    attempt,
                    self.max_retries,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)
                continue

            response.raise_for_status()
            body = response.json()

            if "error" in body and body["error"] is not None:
                err_obj = body["error"]
                rpc_err = ZabbixRpcClientError(
                    method=method,
                    code=int(err_obj.get("code", -32500)),
                    message=str(err_obj.get("message", "")),
                    data=str(err_obj.get("data", "")),
                )
                if (
                    _allow_relogin
                    and not relogin_attempted
                    and method not in PUBLIC_METHODS
                    and rpc_err.is_not_authorized
                    and self.can_relogin
                ):
                    relogin_attempted = True
                    self.relogin_count += 1
                    logger.warning(
                        "Sessão expirada/não autorizada em %s (%s). Executando re-login automático...",
                        method,
                        rpc_err.data,
                    )
                    self.login()
                    continue
                raise rpc_err

            return body.get("result")

    def discover_hosts(self, pattern: str = "CLB_SUB_*_VST") -> list[HostRecord]:
        raw_hosts = self.call(
            "host.get",
            {
                "output": ["hostid", "host"],
                "search": {"host": pattern},
                "searchWildcardsEnabled": True,
                "sortfield": "hostid",
                "sortorder": "ASC",
            },
        )
        hosts = [
            HostRecord(hostid=int(h["hostid"]), host=str(h["host"]))
            for h in raw_hosts
        ]
        hosts.sort(key=lambda x: x.hostid)
        return hosts

    def discover_items(self, hostids: list[int]) -> list[ItemRecord]:
        if not hostids:
            return []
        raw_items = self.call(
            "item.get",
            {
                "output": ["itemid", "hostid", "key_", "value_type", "lastclock"],
                "hostids": [str(hid) for hid in hostids],
                "filter": {"key_": list(TARGET_ITEM_KEYS)},
                "sortfield": "itemid",
                "sortorder": "ASC",
            },
        )
        items = [
            ItemRecord(
                itemid=int(it["itemid"]),
                hostid=int(it["hostid"]),
                key_=str(it["key_"]),
                value_type=int(it["value_type"]),
                lastclock=int(it.get("lastclock") or 0),
            )
            for it in raw_items
        ]
        items.sort(key=lambda x: x.itemid)
        return items

    def fetch_history(
        self,
        history_type: int,
        itemids: list[int],
        time_from: int,
        time_till: int,
    ) -> list[dict[str, str]]:
        if not itemids:
            return []
        res = self.call(
            "history.get",
            {
                "output": ["itemid", "clock", "value"],
                "history": int(history_type),
                "itemids": [str(iid) for iid in itemids],
                "time_from": int(time_from),
                "time_till": int(time_till),
                "sortfield": ["itemid", "clock"],
                "sortorder": "ASC",
            },
        )
        return list(res)
