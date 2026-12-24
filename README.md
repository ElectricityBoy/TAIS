# TAIS — Simulador Zabbix VSAT, Extrator JSON-RPC e Manutenção Preditiva (ML)

Ambiente local completo em Python — projetado para rodar com fluidez em um **computador comum** (Windows/Linux, sem servidores externos ou alto consumo de RAM) — simulando **200 terminais VSAT (`CLB_SUB_{SIGLA}_VST`)** monitorados via **Zabbix** a cada **1 minuto por 7 dias** (~6 milhões de pontos de telemetria ICMP), acompanhado de pipeline de extração resiliente para Parquet e benchmark de previsão de quedas (*rain fade*).

---

## Arquitetura Multi-Agente e Módulos

O projeto é organizado em três módulos integrados por [docs/pipeline-contract.md](docs/pipeline-contract.md) e documentados para agentes em [AGENTS.md](AGENTS.md) + `.agents/skills/`:

| Etapa / Agente | Módulo | Responsabilidade |
|---|---|---|
| **1. Infraestrutura & Simulação** (`infra-simulator`) | `src/zabbix_vsat_sim/` | Catálogo de 200 hosts `CLB_SUB_{SIGLA}_VST`, gerador NumPy vetorizado (perfis individuais 500–750 ms, *rain fade* de 15–45 min antes de ~66% das quedas, quedas abruptas, degradações parciais e buracos reais de coleta omitidos), SQLite indexado (`WITHOUT ROWID`) e **Mock Zabbix API JSON-RPC 2.0 em FastAPI** (`apiinfo.version`, `user.login`, `user.logout`, `host.get`, `item.get`, `history.get`). |
| **2. Engenharia de Dados Zabbix API** (`zabbix-extractor`) | `extractor/` | Descoberta automática de hosts/itens via JSON-RPC, extração resiliente em lotes (grupos de hosts × janelas de 12h com `tqdm`, retry exponencial e re-login automático), pivoteamento em grade completa de 1 min preservando `ping=<NA>` e `is_missing=True` (sem converter buracos em `ping=0`), Parquet particionado (`data/parquet/vsat_metrics/`) e relatórios de completude (`data/reports/`). |
| **3. Ciência de Dados & Preditiva** (`vsat-predictive-ml`) | `ml/` | EDA automatizada por host e assinatura pré-queda, feature engineering causal por host (janelas 5m/15m/60m apenas em `ping==1` ativo + z-score robusto calculado só no treino), alvos de falha em 15m e 30m, split temporal 5 dias treino / 2 dias teste com embargo e benchmark **LightGBM global vs Isolation Forest por host** (`data/reports/ml/`). |

---

## Instalação Rápida (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\pip install -e ".[dev,pipeline]"
```

*(Compatível com Python >= 3.9).*

---

## Execução Ponta a Ponta com 1 Comando

Para gerar os dados sintéticos, subir o Mock da Zabbix API em background, extrair os 200 hosts via JSON-RPC para Parquet, encerrar o Mock e rodar o benchmark de Machine Learning:

```powershell
.\run_pipeline.ps1
```

Opções úteis:
- `.\run_pipeline.ps1 -SkipGenerate` — reaproveita `data\zabbix_sim.db` já gerado.
- `.\run_pipeline.ps1 -SkipMl` — executa apenas simulação + extração Parquet.

---

## Uso Individual de Cada Etapa

### Etapa 1 — Simulador e Mock da Zabbix API (`zabbix-vsat-sim`)

```powershell
# 1. Gerar 7 dias de dados (1 em 1 min) para 200 hosts VSAT (~135 MB em SQLite)
.\.venv\Scripts\zabbix-vsat-sim generate --db data/zabbix_sim.db --hosts 200 --days 7 --seed 42

# 2. Inspecionar contagens e ground truth de eventos simulados (sim_events)
.\.venv\Scripts\zabbix-vsat-sim inspect --db data/zabbix_sim.db

# 3. Subir o servidor Mock JSON-RPC 2.0 (padrão: http://127.0.0.1:8000/api_jsonrpc.php)
.\.venv\Scripts\zabbix-vsat-sim serve --db data/zabbix_sim.db --host 127.0.0.1 --port 8000
```

- **Credenciais padrão:** usuário `Admin`, senha `zabbix` (customizáveis via `ZABBIX_SIM_USER`, `ZABBIX_SIM_PASSWORD`, `ZABBIX_SIM_DB_PATH`).
- **Compatibilidade Zabbix 6.x e 7.x:** aceita tanto `Authorization: Bearer <token>` (Zabbix 7.x) quanto `"auth": "<token>"` no corpo JSON-RPC (Zabbix 6.x), e `username` ou `user` em `user.login`.
- **Unidades e tipos reais:**
  - `icmpping` (`value_type = 3`, `history = 3`): `"1"` (online) ou `"0"` (sem comunicação).
  - `icmppingsec` (`value_type = 0`, `history = 0`, **escala direta em `ms`**): baseline individual entre `500.0` e `750.0` ms (`"0"` quando `icmpping = 0`).
  - `icmppingloss` (`value_type = 0`, `history = 0`, `%`): `"0"` a `"100"` (`"100"` quando `icmpping = 0`).
- **Script rápido de demonstração da API:**
  ```powershell
  .\.venv\Scripts\python examples/test_extraction.py --url http://127.0.0.1:8000/api_jsonrpc.php
  ```

### Etapa 2 — Extrator Zabbix API → Parquet (`extractor`)

Funciona sem alterações contra o Mock local ou contra um servidor Zabbix real:

```powershell
.\.venv\Scripts\python -m extractor `
  --url http://127.0.0.1:8000/api_jsonrpc.php `
  --user Admin `
  --password zabbix `
  --batch-hosts 25 `
  --window-hours 12 `
  --out data
```

Artefatos gerados:
- `data/parquet/vsat_metrics/date=YYYY-MM-DD/part-*.parquet` (~18 MB para 2.016.000 linhas)
- `data/reports/completeness_by_host.csv`
- `data/reports/missing_windows.csv`
- `data/reports/extraction_manifest.json`

### Etapa 3 — EDA e Previsão de Quedas (`ml`)

```powershell
.\.venv\Scripts\python -m ml run --data data --out data/reports/ml
```

Artefatos gerados:
- `data/reports/ml/eda_host_stats.csv`
- `data/reports/ml/pre_failure_patterns.csv`
- `data/reports/ml/benchmark.csv`
- `data/reports/ml/benchmark.md`

---

## Testes Automatizados

```powershell
.\.venv\Scripts\pytest -v -p no:warnings
```
