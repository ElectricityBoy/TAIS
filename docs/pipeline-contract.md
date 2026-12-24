# Contrato do Pipeline — Simulador → Extrator → ML

Documento de referência compartilhado pelos três módulos. Toda mudança de schema passa por aqui primeiro.

```mermaid
flowchart LR
    A["Agente 1: zabbix_vsat_sim (SQLite + Mock JSON-RPC)"] -->|"Zabbix API JSON-RPC"| B["Agente 2: extractor/"]
    B -->|"Parquet particionado + relatório de completude"| C["Agente 3: ml/"]
    C --> D["data/reports/ml/"]
```

## 1. Fonte (Agente 1 — pronto)

- Endpoint: `http://127.0.0.1:8000/api_jsonrpc.php` (alias `/zabbix/api_jsonrpc.php`), login `Admin` / `zabbix` (env `ZABBIX_SIM_USER` / `ZABBIX_SIM_PASSWORD`).
- Subir: `zabbix-vsat-sim generate` e depois `zabbix-vsat-sim serve` (ou `create_app(SimConfig(db_path=...))` com `fastapi.testclient.TestClient` em testes).
- Métodos: `apiinfo.version`, `user.login` (`username` ou `user`), `user.logout`, `host.get`, `item.get`, `history.get`.
- Token: header `Authorization: Bearer <token>` (7.x) ou `"auth"` no corpo (6.x).
- Itens por host: `icmpping` (`value_type=3`, consultar com `history=3`), `icmppingsec` (`value_type=0`, **ms**, `history=0`), `icmppingloss` (`value_type=0`, %, `history=0`).
- `history.get` sem `limit` retorna todas as linhas do filtro; todos os campos vêm como string.
- Coleta de 60 s; buracos = timestamps **ausentes** (as três métricas somem juntas).
- Quando `icmpping=0`: `icmppingsec=0`, `icmppingloss=100`.
- Erro de sessão: código `-32602`, `data` = `"Not authorized."` → refazer login. Banco ausente: `-32500`.
- Ground truth (só para validar, **nunca** como feature): tabela `sim_events` no SQLite (`rain_fade_degradation`, `rain_fade_outage`, `abrupt_outage`, `partial_rain_fade`, `maintenance_gap`, `random_gap`).

## 2. Saída do Agente 2 (`extractor/`) — consumida pelo Agente 3

### 2.1 Dataset de métricas
Caminho: `data/parquet/vsat_metrics/date=YYYY-MM-DD/part-<n>.parquet` (particionamento estilo Hive por data UTC, legível com `pandas.read_parquet("data/parquet/vsat_metrics")`).

Grade **completa** de 1 minuto por host na janela extraída (timestamps faltantes viram linhas explícitas com `is_missing=True`).

| coluna | tipo (pandas / arrow) | regra |
|---|---|---|
| `timestamp` | `datetime64[ns, UTC]` | minuto alinhado |
| `clock` | `int64` | epoch em segundos |
| `hostid` | `int64` | |
| `host` | `string` | `CLB_SUB_*_VST` |
| `ping` | `Int8` (nulável) | `1`, `0` ou `<NA>` quando ausente — **nunca 0 por falta de dado** |
| `response_time_ms` | `float64` | `NaN` quando ausente |
| `packet_loss_pct` | `float64` | `NaN` quando ausente |
| `is_missing` | `bool` | `True` se nenhuma das 3 métricas veio naquele minuto |
| `gap_id` | `Int32` (nulável) | id sequencial por host da sequência contígua de minutos ausentes; `<NA>` se presente |
| `gap_length_min` | `Int32` (nulável) | tamanho da sequência ausente à qual o minuto pertence |

Linha presente com métricas parciais (ex.: veio `icmpping` mas não `icmppingsec`) mantém `is_missing=False` e a métrica faltante como `NaN`/`<NA>`.

### 2.2 Relatórios
- `data/reports/completeness_by_host.csv` — `host, hostid, expected_points, present_points, missing_points, completeness_pct, n_gaps, longest_gap_min, first_clock, last_clock`.
- `data/reports/missing_windows.csv` — `host, hostid, gap_id, start_timestamp, end_timestamp, length_min`.
- `data/reports/extraction_manifest.json` — janela (`time_from`, `time_till`), nº de hosts/itens, linhas, duração, versão da API, parâmetros de chunking.

## 3. Saída do Agente 3 (`ml/`)
- `data/reports/ml/eda_host_stats.csv`, `data/reports/ml/pre_failure_patterns.csv`
- `data/reports/ml/benchmark.csv` (modelo × horizonte × métricas) e `data/reports/ml/benchmark.md`
- Divisão temporal fixa: treino = primeiros 5 dias da janela, teste = últimos 2 dias.
