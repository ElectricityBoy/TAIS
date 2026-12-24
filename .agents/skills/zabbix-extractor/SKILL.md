---
name: zabbix-extractor
description: >-
  Use when extracting VSAT telemetry from the Mock or real Zabbix JSON-RPC API, tuning 12h/host batching, retry/re-login logic, Parquet Hive partitioning, or missing-data completeness reports (Agent 2: extractor/).
---

# Agente 2 — Extrator Zabbix API para Parquet (`extractor`)

## Escopo
Gerencia `extractor/` e seus testes `tests/test_extractor_*.py`. Segue estritamente a Seção 2 de `docs/pipeline-contract.md`.

## Procedimento de Execução

1. **Garantir que o Mock Zabbix (ou Zabbix real) esteja acessível** (ex.: `http://127.0.0.1:8000/api_jsonrpc.php`).
2. **Executar extração em lotes (grupos de hosts × janelas de 12h):**
   `.\.venv\Scripts\python -m extractor --url http://127.0.0.1:8000/api_jsonrpc.php --out data`
3. **Verificar artefatos gerados:**
   - Parquet particionado: `data/parquet/vsat_metrics/date=YYYY-MM-DD/*.parquet`
   - Completude por host: `data/reports/completeness_by_host.csv`
   - Janelas ausentes: `data/reports/missing_windows.csv`
   - Manifesto da extração: `data/reports/extraction_manifest.json`
4. **Rodar testes automatizados:**
   `.\.venv\Scripts\pytest tests/test_extractor_*.py -v`

## Regras Críticas
- **Nunca** preencha timestamps ausentes com `ping = 0`; use `ping = <NA>` (`Int8` nulável) e `is_missing = True`.
- Use apenas chamadas compatíveis com Zabbix real 6.x/7.x (`user.login`, `host.get` com `searchWildcardsEnabled=True`, `item.get`, `history.get` separado para `history=3` e `history=0`).
