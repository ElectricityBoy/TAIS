# Design Specification — Simulador de Ambiente Zabbix para 200 Hosts VSAT

**Data:** 2026-12-22  
**Escopo:** Projeto Python local de geração de telemetria sintética VSAT + Mock JSON-RPC da Zabbix API em FastAPI.

---

## 1. Intenção e Motivação (Intent & Why)

O objetivo deste projeto é simular fielmente, em um **computador comum de trabalho** (desktop/notebook padrão, sem servidores externos ou alto consumo de RAM/CPU), um ambiente Zabbix monitorando **200 terminais VSAT** ao longo de **7 dias** com granularidade de **1 minuto**.

O sistema servirá como bancada de homologação local para scripts e pipelines de extração via Zabbix API (`JSON-RPC 2.0`), permitindo validar autenticação, paginação, filtros temporais, tipagem (`history` float vs unsigned int), tratamento de *rain fade*, quedas e lacunas reais de coleta antes de apontar o extrator para o servidor Zabbix de produção.

---

## 2. Objetivos, Não-Objetivos e Anti-Objetivos

### Objetivos (Goals)
1. **Inventário realista de 200 hosts VSAT** nomeados no padrão `CLB_SUB_{SIGLA}_VST`, distribuídos entre siglas reais de localidades/regiões brasileiras:
   - Se uma sigla possuir **apenas 1 host**, não há sufixo numérico (ex.: `CLB_SUB_BVB_VST`).
   - Se uma sigla possuir **2 ou mais hosts**, todos recebem numeração sequencial com 2 dígitos iniciando em `01` (ex.: `CLB_SUB_SSA01_VST`, `CLB_SUB_SSA02_VST`).
2. **Série temporal de 7 dias (10.080 minutos)** para 3 métricas ICMP por host (600 itens no total):
   - `icmpping`: disponibilidade (`1` = online, `0` = sem comunicação).
   - `icmppingsec`: tempo de resposta **em escala direta em milissegundos (`ms`)**, com baseline individual por host entre `500.0` ms e `750.0` ms (e `0.0` quando `icmpping = 0`).
   - `icmppingloss`: perda de pacotes em percentual de `0.0` a `100.0` (`100.0` quando `icmpping = 0`).
3. **Comportamento físico e operacional realista:**
   - Perfil individual por host (latência base própria, nível de jitter/ruído próprio, suscetibilidade regional a intempéries).
   - Eventos de degradação gradual (*rain fade*) com duração de **15 a 45 minutos** (aumento progressivo de latência e perda de pacotes) precedendo parte das quedas (`icmpping = 0`), além de quedas abruptas (ex.: falta de energia) e degradações parciais que se recuperam sem cair totalmente.
   - **Buracos reais de coleta** (timestamps ausentes no banco, nunca preenchidos com zero) tanto em falhas aleatórias de coleta/proxy quanto em janelas de manutenção programadas.
4. **Mock Zabbix API (JSON-RPC 2.0 em FastAPI)** implementando `user.login` (mais `apiinfo.version` para compatibilidade com bibliotecas clientes), `host.get`, `item.get` e `history.get` lendo diretamente da base sintética.
5. **Eficiência para computador comum:** geração reproduzível via `seed` com baixo pico de memória (< 100 MB RAM), execução rápida (< 20 s) e armazenamento local indexado em SQLite (~180–280 MB).

### Não-Objetivos (Non-Goals)
- Interface web (frontend) do Zabbix, motor de *triggers*/alertas (`problem.get`, `event.get`), agregação `trend.get` ou execução real de `fping` na rede.
- Endpoints de escrita na API (`host.create`, `item.create`, `history.push`).

### Anti-Objetivos (Anti-Goals)
- **Não preencher buracos de coleta com `0`:** ausência de coleta e indisponibilidade (`icmpping = 0`) têm semânticas distintas e precisam ser diferenciáveis pelo extrator.
- **Não carregar os ~6 milhões de registros em RAM** no FastAPI.
- **Não quebrar a serialização JSON-RPC do Zabbix:** IDs, `clock`, `value` e `ns` devem ser retornados como **strings**, e `history.get` deve respeitar a separação real entre `history=0` (float) e `history=3` (unsigned int, padrão quando omitido).

---

## 3. Restrições (Constraints)

- **Hardware alvo:** computador comum (Windows 10/11 ou Linux corporativo, 8–16 GB RAM, disco SSD padrão).
- **Stack enxuta e portável (decisão do builder):** Python 3.9+, usando apenas pacotes com *wheels* pré-compiladas (`numpy`, `fastapi`, `uvicorn`, `pydantic`, `httpx`, `pytest`) e `sqlite3` nativo da biblioteca padrão (zero necessidade de compilador C++ ou Docker).
- **Determinismo:** toda geração aceita `--seed` (padrão `42`) e âncora temporal configurável (`--end-time` ou últimos 7 dias alinhados ao minuto fechado) para permitir testes repetíveis.

---

## 4. Abordagens Consideradas (Approaches)

1. **NumPy + SQLite indexado espelhando o schema do Zabbix (Escolhida)**
   - Geração vetorizada *host-a-host* em NumPy com gravação transacional em lote no SQLite (`hosts`, `items`, `history` float e `history_uint` inteiro, usando chave primária composta `(itemid, clock) WITHOUT ROWID`).
   - *Vantagens:* consumo mínimo de RAM na geração e na API, latência de poucos milissegundos nas consultas paginadas de `history.get`, zero serviços externos e inspeção simples com qualquer cliente SQLite.
   - *Custo:* ~10–20 segundos na geração inicial e ~200–250 MB em disco.
2. **NumPy + Parquet + DuckDB embarcado (Descartada)**
   - Maior compressão em disco (~40 MB), porém adiciona dependências mais pesadas (`duckdb`/`pyarrow`) e tem latência por requisição superior ao B-Tree do SQLite em cargas de centenas de chamadas JSON-RPC pequenas.
3. **Geração determinística *on-the-fly* em memória sem banco (Descartada)**
   - Zero disco, mas exige recalcular séries inteiras em CPU a cada lote de `history.get` e impede auditar o banco bruto antes de rodar o extrator.

---

## 5. Decisões Definidas e Especificação Técnica

### 5.1 Convenções Definidas pelo Usuário
- **Escala de `icmppingsec`:** valores persistidos e retornados **diretamente em milissegundos (`ms`)** (ex.: `"612.34"`), com baseline por host entre `500.0` e `750.0` ms.
- **Arquitetura de persistência:** NumPy + SQLite local pensando em execução fluida em computador comum.

### 5.2 Geração do Inventário de Hosts (`CLB_SUB_{SIGLA}_VST`) — *Decisão do Builder*
- Catálogo com ~45 siglas reais de localidades brasileiras agrupadas por macrorregião climática (Norte, Nordeste, Centro-Oeste, Sudeste, Sul), ex.: `MAO`, `BEL`, `PVH`, `RBR`, `MCP`, `BVB`, `STM`, `MAB`, `SSA`, `FOR`, `REC`, `SLZ`, `THE`, `NAT`, `JPA`, `MCZ`, `AJU`, `IOS`, `PNZ`, `BSB`, `GYN`, `CGB`, `CGR`, `GRU`, `CGH`, `VCP`, `SJK`, `RAO`, `GIG`, `SDU`, `CNF`, `UDI`, `VIX`, `CWB`, `LDB`, `FLN`, `JNV`, `POA`, `CXJ`, etc.
- Os 200 hosts são distribuídos com pesos variados entre as siglas (garantindo tanto siglas com múltiplos terminais, ex.: `CLB_SUB_SSA01_VST`..`CLB_SUB_SSA12_VST`, quanto siglas remotas com terminal único, ex.: `CLB_SUB_BVB_VST`).
- **IDs no padrão Zabbix:** `hostid` iniciando em `10101` (`"10101"`..`"10300"`), `itemid` iniciando em `20001` (3 itens consecutivos por host: `icmpping`, `icmppingsec`, `icmppingloss`), e um Host Group padrão `"VSAT / Telecom"` (`groupid = "50"`).

### 5.3 Modelo Físico-Estatístico das Séries Temporais (7 dias = 10.080 minutos) — *Decisão do Builder*
Para cada host $h$, gera-se um vetor de timestamps `clock` com passo de `60s` (`T = 10080` pontos):

1. **Perfil Base do Host:**
   - `base_latency_ms` $\sim \text{Uniform}(500.0, 750.0)$ (refletindo posição orbital/elevação da antena e backhaul).
   - `noise_std_ms` $\sim \text{Uniform}(6.0, 28.0)$ com ruído autocorrelacionado AR(1) ($\phi \in [0.4, 0.75]$) + leve oscilação diurna ($\pm 5$ a $15$ ms nos horários de pico de tráfego do hub).
   - Perda basal em céu limpo: `0.0%` na grande maioria dos minutos, com micro-perdas esporádicas isoladas (`5%`–`25%` em < 0.5% dos minutos normais, acompanhadas de leve pico de latência).

2. **Eventos Operacionais e Climáticos (não sobrepostos por host):**
   - **Quedas precedidas por *Rain Fade* (~65% das quedas, 1 a 5 eventos/semana dependendo da região):**
     - **Fase de degradação pré-queda (`15` a `45` minutos):** rampa crescente convexa ($t^\gamma$, $\gamma \in [1.3, 2.2]$) onde `icmpping = 1`, `icmppingsec` sobe gradualmente até `+150` a `+550` ms acima do baseline (com aumento proporcional de jitter) e `icmppingloss` sobe de `0%` até `60%`–`95%`.
     - **Fase de corte total (*outage*, `5` a `90` minutos):** `icmpping = 0`, `icmppingsec = 0.0`, `icmppingloss = 100.0`.
     - **Fase de retorno (`3` a `12` minutos):** recuperação gradual de perda/latência de volta ao baseline.
   - **Quedas abruptas sem degradação prévia (~35% das quedas, ex.: queda de energia local / reboot de IDU, 0 a 2 eventos/semana):**
     - Transição imediata de operação normal para `icmpping = 0`, `icmppingsec = 0.0`, `icmppingloss = 100.0` por `10` a `120` minutos, seguida de retorno imediato.
   - **Degradações parciais sem queda (1 a 4 eventos/semana):**
     - Atenuação moderada por `15` a `45` minutos (latência `+80` a `+250` ms, perda `10%` a `50%`) que retorna ao normal sem zerar `icmpping`.

3. **Buracos de Coleta (Dados Faltantes / Timestamps Omitidos):**
   - Aplicados como máscara final de remoção antes da inserção no SQLite (nenhuma linha é gravada para os 3 itens do host naqueles timestamps):
     - **Janelas de manutenção programada:** 1 a 2 janelas globais/regionais na semana (ex.: madrugada `02:00`–`03:30` UTC-3, duração de `30` a `120` min) afetando grupos de hosts, mais eventuais manutenções individuais.
     - **Falhas aleatórias de coleta/poller:** 2 a 6 micro-lacunas por host ao longo dos 7 dias (`2` a `20` minutos cada) em horários aleatórios.

### 5.4 Schema SQLite Otimizado — *Decisão do Builder*
Arquivo padrão: `data/zabbix_sim.db` (configurável via variável de ambiente `ZABBIX_SIM_DB_PATH`).
- `hosts (hostid INTEGER PRIMARY KEY, host TEXT UNIQUE, name TEXT, status INTEGER, region TEXT, sigla TEXT, base_latency_ms REAL, noise_std_ms REAL)`
- `host_groups (groupid INTEGER PRIMARY KEY, name TEXT)` e `hosts_groups (hostid INTEGER, groupid INTEGER, PRIMARY KEY (hostid, groupid))`
- `items (itemid INTEGER PRIMARY KEY, hostid INTEGER, name TEXT, key_ TEXT, value_type INTEGER, units TEXT, delay TEXT, status INTEGER, lastvalue TEXT, lastclock INTEGER)` com índice em `(hostid, key_)`.
- `history (itemid INTEGER NOT NULL, clock INTEGER NOT NULL, value REAL NOT NULL, ns INTEGER NOT NULL, PRIMARY KEY (itemid, clock)) WITHOUT ROWID` — armazena `icmppingsec` e `icmppingloss` (`value_type = 0`).
- `history_uint (itemid INTEGER NOT NULL, clock INTEGER NOT NULL, value INTEGER NOT NULL, ns INTEGER NOT NULL, PRIMARY KEY (itemid, clock)) WITHOUT ROWID` — armazena `icmpping` (`value_type = 3`).
- `sim_events (event_id INTEGER PRIMARY KEY, hostid INTEGER, event_type TEXT, start_clock INTEGER, end_clock INTEGER, details TEXT)` — tabela auxiliar de *ground truth* (invisível à API Zabbix, mas extremamente útil para o usuário conferir se seu extrator/detector capturou exatamente os *rain fades*, quedas e buracos gerados).

### 5.5 Contrato do Mock da Zabbix API (JSON-RPC 2.0 em FastAPI)
- **Endpoints HTTP:** `POST /api_jsonrpc.php` e alias `POST /zabbix/api_jsonrpc.php` (aceitando `application/json` e `application/json-rpc`), além de `GET /health` (retornando contagem de hosts, itens e janela temporal disponível no banco).
- **Envelope JSON-RPC 2.0:** suporta requisição única (objeto) e requisição em lote (*batch* JSON-RPC array). Valida `jsonrpc == "2.0"`, `method` e `id`, retornando erros padronizados Zabbix (`-32600`, `-32601`, `-32602`, `-32500` / não autorizado).
- **Autenticação compatível 6.x + 7.x:**
  - `user.login`: aceita `params.username` (Zabbix 6.4+/7.x) ou `params.user` (Zabbix ≤ 6.4) + `params.password` (padrão `Admin` / `zabbix`, configurável por env vars `ZABBIX_SIM_USER` e `ZABBIX_SIM_PASSWORD`). Retorna token hexadecimal de sessão.
  - Demais métodos autenticados (`host.get`, `item.get`, `history.get`) aceitam o token via header `Authorization: Bearer <token>` **ou** via campo `"auth": "<token>"` no corpo JSON-RPC.
  - `apiinfo.version`: público (sem autenticação), retorna `"7.0.0"` para permitir handshake de bibliotecas como `pyzabbix` e `zabbix_utils`.
- **Métodos de Dados:**
  - `host.get`: suporta `hostids`, `groupids`, `filter` (`host`, `name`, `status`), `search` (`host`, `name`, com suporte a `searchWildcardsEnabled`), `output` (`"extend"` ou lista de campos), `selectItems` (`"extend"` ou lista de campos), `selectHostGroups` / `selectGroups`, `sortfield`, `sortorder`, `limit`, `countOutput`.
  - `item.get`: suporta `itemids`, `hostids`, `filter` (`key_`, `value_type`, `status`, `host`), `search` (`key_`, `name`), `output` (`"extend"` ou lista de campos), `selectHosts`, `sortfield`, `sortorder`, `limit`, `countOutput`.
  - `history.get`:
    - `history`: `0` (consulta `history` float) ou `3` (consulta `history_uint` int). **Padrão `3` quando omitido**, idêntico ao Zabbix real.
    - Filtros: `itemids` (string ou lista), `hostids` (string ou lista), `time_from` (`clock >= time_from`), `time_till` (`clock <= time_till`).
    - Ordenação e paginação: `sortfield` (`"clock"`, `"itemid"`), `sortorder` (`"ASC"`, `"DESC"`), `limit` (inteiro/string), `output` (`"extend"` ou subconjunto de `["itemid", "clock", "value", "ns"]`), `countOutput`.
    - Serialização: todos os valores escalares nos objetos retornados (`hostid`, `itemid`, `clock`, `value`, `ns`, `value_type`, `status`) são serializados como `str`, replicando fielmente o comportamento do PHP do Zabbix.

---

## 6. Estrutura Inicial do Projeto e O Que Fica a Cargo do Builder

```text
TAIS/
├── pyproject.toml
├── README.md
├── src/
│   └── zabbix_vsat_sim/
│       ├── __init__.py
│       ├── config.py          # Configurações via env vars / defaults
│       ├── catalog.py         # Catálogo de siglas regionais e gerador dos 200 nomes CLB_SUB_{SIGLA}_VST
│       ├── generator.py       # Motor NumPy de perfis, rain fade, quedas e buracos de coleta
│       ├── db.py              # Schema SQLite WITHOUT ROWID, bulk writer e camada de queries
│       ├── cli.py             # CLI para gerar/inspecionar o banco e subir a API
│       └── api/
│           ├── __init__.py
│           ├── app.py         # Instância FastAPI e rotas /api_jsonrpc.php e /health
│           ├── auth.py        # Gerenciamento de tokens e suporte dual Zabbix 6.x / 7.x
│           ├── schemas.py     # Modelos JSON-RPC 2.0 e códigos de erro Zabbix
│           └── methods.py     # Handlers de apiinfo.version, user.login, host.get, item.get, history.get
├── examples/
│   └── test_extraction.py     # Script exemplo extraindo dados exatamente como em um Zabbix real
└── tests/
    ├── test_catalog.py
    ├── test_generator.py
    └── test_api_jsonrpc.py
```

**A cargo do builder na implementação:** calibração fina das probabilidades por macrorregião, formatação exata de floats (`round` para 4 casas em `icmppingsec` e 2 casas em `icmppingloss`), e mensagens de log/progresso na CLI durante a geração do SQLite.
