---
name: infra-simulator
description: >-
  Use when generating or modifying VSAT synthetic telemetry, adjusting host profiles or rain-fade physics, inspecting SQLite ground-truth events, or running/extending the FastAPI Zabbix JSON-RPC 2.0 Mock server (Agent 1: src/zabbix_vsat_sim/).
---

# Agente 1 — Simulador de Infraestrutura Zabbix VSAT (`zabbix_vsat_sim`)

## Escopo
Gerencia `src/zabbix_vsat_sim/` e o banco sintético `data/zabbix_sim.db`. Leia `docs/pipeline-contract.md` antes de alterar schemas ou contratos JSON-RPC.

## Comandos Principais (PowerShell)

1. **Gerar base sintética (200 hosts × 7 dias):**
   `.\.venv\Scripts\zabbix-vsat-sim generate --db data/zabbix_sim.db --hosts 200 --days 7 --seed 42`
2. **Inspecionar volumetria e eventos de ground truth (`sim_events`):**
   `.\.venv\Scripts\zabbix-vsat-sim inspect --db data/zabbix_sim.db`
3. **Subir o Mock da Zabbix API (JSON-RPC 2.0):**
   `.\.venv\Scripts\zabbix-vsat-sim serve --db data/zabbix_sim.db --host 127.0.0.1 --port 8000`
4. **Validar suíte de testes do simulador:**
   `.\.venv\Scripts\pytest tests/test_catalog.py tests/test_generator.py tests/test_db.py tests/test_api_jsonrpc.py tests/test_cli_and_e2e.py -v`

## Invariantes Obrigatórias
- Nomenclatura `CLB_SUB_{SIGLA}_VST`: siglas com 1 terminal não levam número; siglas com 2+ terminais usam `01..NN`.
- `icmpping == 0` implica `icmppingsec == 0.0` e `icmppingloss == 100.0`.
- Buracos de coleta (`maintenance_gap`, `random_gap`) omitem linhas de `history` e `history_uint` simultaneamente nos 3 itens do host.
- `history.get` retorna strings em todos os campos escalares, assume `history=3` por padrão quando omitido e não trunca linhas quando `limit` não é informado.
