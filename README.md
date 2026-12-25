<h1 id="inicio" align="center">
  <div>
    <a href="https://www.python.org/">
      <img height="52" src="https://upload.wikimedia.org/wikipedia/commons/thumb/c/c3/Python-logo-notext.svg/1200px-Python-logo-notext.svg.png" alt="Python"/>
    </a>
    &nbsp;&nbsp;
    <a href="https://fastapi.tiangolo.com/">
      <img height="52" src="https://fastapi.tiangolo.com/img/icon-white.svg" alt="FastAPI"/>
    </a>
    &nbsp;&nbsp;
    <a href="https://pandas.pydata.org/">
      <img height="52" src="https://upload.wikimedia.org/wikipedia/commons/thumb/2/22/Pandas_mark.svg/1200px-Pandas_mark.svg.png" alt="Pandas"/>
    </a>
    &nbsp;&nbsp;
    <a href="https://scikit-learn.org/">
      <img height="52" src="https://upload.wikimedia.org/wikipedia/commons/thumb/0/05/Scikit_learn_logo_small.svg/2560px-Scikit_learn_logo_small.svg.png" alt="Scikit-Learn"/>
    </a>
  </div>
  <br/>
  Simulação Zabbix API e Manutenção Preditiva de Redes VSAT para Smart Grids (TAIS) 📡⚡
</h1>

> **Autor:** Elder dos Santos Guedes Pereira
>
> **Área:** Engenharia Elétrica — Redes de Telecomunicações, *Smart Grids* & *Machine Learning* (UFBA)
>
> **Projeto:** TAIS (*Tecnologia de Análise de Anomalias de Sistema*) — Bancada Sintética Zabbix JSON-RPC + Extração Parquet + Previsão de Falhas VSAT

---

## Sobre o Trabalho

### Introdução

Este repositório implementa uma bancada completa de **simulação física-operacional, extração resiliente via API do Zabbix e predição de quedas (*Machine Learning*)** para **200 terminais de satélite VSAT** de subestações (`CLB_SUB_{SIGLA}_VST`), monitorados minuto a minuto ao longo de **7 dias** (~6 milhões de pontos de telemetria ICMP) e projetada para executar integralmente em um **computador comum**, sem necessidade de servidores dedicados ou acesso à rede SCADA de produção.

O ambiente reproduz com fidelidade os fenômenos reais observados em enlaces geoestacionários e na operação do Zabbix: perfis individuais de latência base (`500 ms` a `750 ms`) e ruído autocorrelacionado por subestação, eventos de atenuação atmosférica por chuva (*rain fade* com rampas de degradação de **15 a 45 minutos** antes da perda de sincronismo `ping = 0`), quedas abruptas por falha elétrica/modem e **lacunas reais de coleta/manutenção** (timestamps omitidos, preservados como `<NA>` sem jamais serem confundidos com indisponibilidade `ping = 0`).

Este projeto inclui:

- **Simulador Físico VSAT & Banco Indexado (`src/zabbix_vsat_sim/`):** Geração vetorizada em NumPy de `icmpping`, `icmppingsec` (em `ms`) e `icmppingloss` (em `%`) distribuída em 50 localidades das 5 macrorregiões brasileiras, persistida em SQLite `WITHOUT ROWID` com tabela de auditoria *ground truth* (`sim_events`).
- **Mock da Zabbix API JSON-RPC 2.0 (`FastAPI`):** Implementação fiel dos métodos `apiinfo.version`, `user.login`, `user.logout`, `host.get`, `item.get` e `history.get`, compatível simultaneamente com Zabbix 6.x e 7.x.
- **Extrator Resiliente Zabbix → Parquet (`extractor/`):** Descoberta automática de ativos `CLB_SUB_*_VST`, coleta em lotes (*chunking* de grupos de hosts × janelas de 12h) com barra de progresso, *retry* exponencial e *re-login* automático, pivoteamento em grade completa de 1 minuto particionada em Parquet Hive (`date=YYYY-MM-DD`) e relatórios de completude.
- **Engenharia de Atributos Temporais sem *Data Leakage* (`ml/`):** Janelas móveis causais (`5m`, `15m`, `60m`) restritas a períodos online ativos e escalonamento **Z-Score Robusto** (mediana e IQR) ajustado exclusivamente no histórico de treino de cada terminal.
- **Benchmark Preditivo (Supervisionado Global vs. Anomalia por Host):** Comparação temporal rigorosa (5 dias de treino com embargo / 2 dias de teste) entre **LightGBM Global**, **Isolation Forest individual por host + regra de persistência** e baseline heurístico para antecipação de quedas em horizontes de **15 e 30 minutos**.

---

### Resultados Alcançados

- **Escalabilidade em Computador Comum:** Geração de **5.961.381 registros** brutos no SQLite (`135 MB`) em `~37 s` (< 100 MB de RAM), extração HTTP JSON-RPC completa de **2.016.000 linhas tabulares** em `93 s` (`17,9 MB` em Parquet) e pipeline completo de EDA + treinamento ML em `~2m43s`.
- **Integridade de Dados Faltantes:** Reconstrução exata das **1.137 janelas sem coleta** (`28.873` minutos ausentes, completude média de **98,57%**), mantendo `100%` dos buracos como `ping = <NA>` / `is_missing = True` e evitando falsas quedas operacionais.
- **Precisão e Discriminação (*LightGBM Global*):** Alcance de **90,31% de *Precision*** (`F1 = 0,7074`, `PR-AUC = 0,6407`) no horizonte de 15 minutos, com apenas **0,080 falsos alertas por host-dia** (redução de **87%** nos falsos alarmes frente ao *Isolation Forest* puro ao distinguir *rain fades* críticos de chuvas moderadas que não derrubam o link).
- **Antecipação Operacional (*Lead Time*):** Detecção antecipada de **99,21% (`15m`)** a **100,00% (`30m`)** de todas as quedas causadas por *rain fade* no conjunto de teste, com tempo médio de antecedência de **13,4 minutos** (modelo de 15m) e **24,2 minutos** (modelo de 30m) antes da interrupção do enlace.

<p align="center">
  <img src="docs/assets/vsat_overview.svg" width="840" alt="Telemetria VSAT Extraída e Assinatura Global Pré-Queda"/>
</p>

#### 📊 Tabela Comparativa do Benchmark (Conjunto de Teste — Últimos 2 Dias / 190 Quedas)

| Horizonte | Modelo | Precision | Recall (min) | F1-Score | PR-AUC | Recall Quedas *Rain Fade* | Antecedência Média | Falsos Alertas / Host-Dia |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **15 min** | **LightGBM Global** | **90,31%** | **58,14%** | **0,7074** | **0,6407** | **99,21%** (125/126) | **13,40 min** | **0,080** |
| **15 min** | Isolation Forest (por Host) | 24,55% | 53,81% | 0,3372 | 0,1880 | 99,21% (125/126) | 12,22 min | 0,605 |
| **15 min** | Baseline Persistência (Z-Score) | 53,76% | 53,63% | 0,5370 | 0,5338 | 100,00% (126/126) | 12,08 min | 0,218 |
| **30 min** | **LightGBM Global** | **87,76%** | **51,96%** | **0,6527** | **0,5728** | **100,00%** (126/126) | **24,15 min** | **0,275** |
| **30 min** | Isolation Forest (por Host) | 31,35% | 45,57% | 0,3715 | 0,2085 | 100,00% (126/126) | 20,70 min | 0,953 |
| **30 min** | Baseline Persistência (Z-Score) | 54,02% | 41,95% | 0,4723 | 0,4073 | 100,00% (126/126) | 19,07 min | 0,405 |

> 🔹 *Nota metodológica:* As 64 quedas abruptas do período de teste (falta de energia local / reset de modem sem atenuação prévia) apresentaram ~0% de detecção antecipada, comprovando a ausência de *data leakage* temporal no pipeline.

---

### 🖥️ Arquitetura Multi-Agente e Como Executar

O projeto está estruturado em três módulos desacoplados governados pelo contrato de dados em [`docs/pipeline-contract.md`](docs/pipeline-contract.md) e pelas especificações de agentes em [`AGENTS.md`](AGENTS.md):

```mermaid
flowchart LR
    A["1. Simulador & Mock Zabbix API\n(src/zabbix_vsat_sim)"] -->|"JSON-RPC 2.0\n(chunks 25 hosts x 12h)"| B["2. Extrator Resiliente\n(extractor/)"]
    B -->|"Parquet Hive + Completude\n(ping=<NA> em gaps)"| C["3. EDA & Preditiva VSAT\n(ml/)"]
    C --> D["Relatórios & Benchmark\n(data/reports/ml/)"]
```

#### 1. Instalação do Ambiente

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\pip install -e ".[dev,pipeline]"
```

#### 2. Execução Completa com 1 Comando (Windows PowerShell)

```powershell
# Gera o banco SQLite, sobe o Mock FastAPI, extrai os 200 hosts via JSON-RPC para Parquet e roda o ML
.\run_pipeline.ps1
```

#### 3. Execução Individual por Etapa

```powershell
# Etapa 1 — Gerar telemetria sintética (200 hosts x 7 dias) e subir Mock Zabbix API
.\.venv\Scripts\zabbix-vsat-sim generate --db data/zabbix_sim.db --hosts 200 --days 7 --seed 42
.\.venv\Scripts\zabbix-vsat-sim inspect --db data/zabbix_sim.db
.\.venv\Scripts\zabbix-vsat-sim serve --db data/zabbix_sim.db --port 8000

# Etapa 2 — Extrair da Zabbix API (Mock local ou servidor Zabbix real) para Parquet particionado
.\.venv\Scripts\python -m extractor --url http://127.0.0.1:8000/api_jsonrpc.php --out data

# Etapa 3 — Rodar EDA por host e Benchmark de Previsão de Quedas (15m e 30m)
.\.venv\Scripts\python -m ml run --data data --out data/reports/ml

# Suíte de Testes Automatizados (29 testes unitários, contrato, resiliência e anti-leakage)
.\.venv\Scripts\pytest -v -p no:warnings
```

---

## Colaborador

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/ElectricityBoy">
        <img src="https://avatars.githubusercontent.com/u/65613154?v=4" width="100px;" alt="Elder Pereira"/>
        <br />
        <sub><b>Elder Pereira 💻</b></sub>
      </a>
    </td>
  </tr>
</table>

[⬆ Voltar ao topo](#inicio)
