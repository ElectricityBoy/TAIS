---
name: vsat-predictive-ml
description: >-
  Use when running EDA on VSAT Parquet metrics, engineering per-host rolling/z-score features, or training and benchmarking 15m/30m outage prediction models such as LightGBM and Isolation Forest (Agent 3: ml/).
---

# Agente 3 — Ciência de Dados e Manutenção Preditiva VSAT (`ml`)

## Escopo
Gerencia `ml/` e seus testes `tests/test_ml_*.py`. Consome `data/parquet/vsat_metrics/` conforme `docs/pipeline-contract.md` e publica resultados em `data/reports/ml/`.

## Procedimento de Execução

1. **Executar EDA, feature engineering e benchmark temporal (5 dias treino / 2 dias teste):**
   `.\.venv\Scripts\python -m ml run --data data --out data/reports/ml`
2. **Inspecionar saídas:**
   - Estatísticas por host: `data/reports/ml/eda_host_stats.csv`
   - Assinaturas pré-queda: `data/reports/ml/pre_failure_patterns.csv`
   - Tabela de métricas (15m e 30m): `data/reports/ml/benchmark.csv`
   - Relatório técnico: `data/reports/ml/benchmark.md`
3. **Rodar testes anti-leakage e de pipeline:**
   `.\.venv\Scripts\pytest tests/test_ml_*.py -v`

## Regras Anti-Leakage
- Estatísticas de normalização por host (mediana e IQR do z-score robusto) vêm **apenas** dos minutos online (`ping == 1`, `is_missing == False`) dos primeiros 5 dias (treino).
- Janelas móveis (5m, 15m, 60m) são estritamente causais e mascaram `ping == 0` (`response_time_ms == 0`) e `is_missing == True`.
- Aplicar embargo de `h` minutos no final do treino e escolher thresholds apenas na fatia de validação interna ao treino.
- `sim_events` (`data/zabbix_sim.db`) só pode ser consultado na etapa final de relatório para estratificar recall entre `rain_fade_outage` e `abrupt_outage`.
