# AGENTS.md — Arquitetura Multi-Agente do Projeto TAIS (Simulação, Extração e ML VSAT)

Este repositório implementa um ambiente completo de simulação e análise preditiva de enlaces de satélite **VSAT monitorados via Zabbix** (200 terminais `CLB_SUB_{SIGLA}_VST`, coleta de 1 em 1 minuto por 7 dias), projetado para rodar com fluidez em um **computador comum** (Windows/Linux, sem servidores externos).

## Fonte Única de Verdade de Integração

Qualquer alteração entre módulos deve respeitar [docs/pipeline-contract.md](docs/pipeline-contract.md).

## Agentes Responsáveis e Fronteiras de Código

| Agente | Skill de Runbook | Diretório / Escopo | Responsabilidade |
|---|---|---|---|
| **Agente 1 — Engenheiro de Infraestrutura e Simulação** | `.agents/skills/infra-simulator/SKILL.md` | `src/zabbix_vsat_sim/`, `examples/`, `tests/test_catalog.py`, `tests/test_generator.py`, `tests/test_db.py`, `tests/test_api_jsonrpc.py`, `tests/test_cli_and_e2e.py` | Geração sintética realista (perfis por host 500–750 ms, *rain fade* 15–45 min, quedas abruptas e buracos de coleta omitidos) em SQLite `WITHOUT ROWID` + Mock FastAPI JSON-RPC 2.0 compatível com Zabbix 6.x/7.x. |
| **Agente 2 — Engenheiro de Dados Zabbix API** | `.agents/skills/zabbix-extractor/SKILL.md` | `extractor/`, `tests/test_extractor_*.py` | Coleta resiliente via JSON-RPC (`host.get`, `item.get`, `history.get` em chunks de hosts × 12h com retry e re-login), pivoteamento em grade completa de 1 minuto sem converter buracos em `ping=0` (`ping=<NA>`, `is_missing=True`), escrita em Parquet particionado (`data/parquet/vsat_metrics/`) e relatórios de completude (`data/reports/`). |
| **Agente 3 — Cientista de Dados (Séries Temporais & Manutenção Preditiva)** | `.agents/skills/vsat-predictive-ml/SKILL.md` | `ml/`, `tests/ml_fixtures.py`, `tests/test_ml_*.py` | EDA por host, feature engineering causal por host (janelas 5m/15m/60m apenas em `ping==1` ativo + z-score robusto sem leakage), target de queda em 15m/30m, split temporal 5d treino / 2d teste com embargo e benchmark LightGBM global vs Isolation Forest por host (`data/reports/ml/`). |

## Regras Globais Inegociáveis

1. **Semântica de ausência vs queda:** Timestamps faltantes na API representam perda de coleta/manutenção (`is_missing = True`, `ping = <NA>`), **jamais** indisponibilidade do terminal (`ping = 0`).
2. **Unidade de latência:** `icmppingsec` opera em **escala direta em milissegundos (`ms`)** (`500.0`–`750.0` ms em baseline; `0.0` quando `icmpping = 0`).
3. **Zero Data Leakage no ML:** `sim_events` no SQLite é estritamente *ground truth* de auditoria pós-predição; nunca pode entrar em features, seleção de threshold ou criação de alvos.
4. **Ambiente local:** Use sempre o ambiente virtual `.venv` (`.\.venv\Scripts\python`, `.\.venv\Scripts\pytest`). No Windows PowerShell 5.1, não utilize `&&` para encadear comandos.
