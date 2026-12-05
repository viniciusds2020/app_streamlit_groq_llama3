# Assistente RAG de PDFs com Streamlit, FastAPI, Qdrant e Groq

Aplicação para carregar um PDF e conversar com seu conteúdo. A interface Streamlit chama uma API FastAPI; embeddings multilíngues são gerados localmente com FastEmbed, vetores ficam no Qdrant e metadados/histórico no DuckDB. A geração usa Groq.

## Executar

Recomendado: Python 3.11.

```bash
git clone https://github.com/viniciusds2020/app_streamlit_groq_llama3.git
cd app_streamlit_groq_llama3
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GROQ_API_KEY="sua_chave"
export GROQ_MODEL="nome_de_um_modelo_disponivel_na_sua_conta"
```

Inicie o backend e o Streamlit em terminais separados:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
streamlit run app.py
```

Por padrão, o Qdrant grava em `data/qdrant` e o DuckDB em `data/rag.duckdb`. Para um servidor Qdrant, configure `QDRANT_URL` e, se necessário, `QDRANT_API_KEY`. Consulte [FASTAPI.md](FASTAPI.md) para Langfuse, configurações e limites. Nunca exponha a API local sem autenticação e autorização.

## Arquitetura

- `app.py` e `api_client.py`: interface e cliente HTTP
- `api.py`: endpoints FastAPI, request IDs e limites de upload
- `rag_service.py`: ingestão, recuperação, histórico e limites de sessão
- `retrieval.py`: embeddings FastEmbed e persistência de vetores no Qdrant
- `metadata_store.py`: metadados e histórico persistidos em DuckDB
- `observability.py`: tracing opcional de respostas no Langfuse
- `llm.py`: cliente Groq
- `ingestion.py`: leitura de PDF e limpeza do arquivo temporário

A aplicação mostra páginas recuperadas, que não devem ser confundidas com citações verificadas de cada afirmação. PDFs digitalizados sem camada de texto exigem OCR, ainda fora do escopo.

## Arquiteturas propostas: 100% na nuvem em AWS e Google Cloud

**Status:** o código atual é o protótipo local: Streamlit, FastAPI, DuckDB, Qdrant, FastEmbed e Groq, com Langfuse opcional. As duas arquiteturas abaixo são propostas de evolução, não implantações prontas ou testadas na nuvem. Em ambas, a aplicação, os dados e os modelos ficam na nuvem, e o tracing vai para **Langfuse Cloud**, sem depender do Docker ou do computador do desenvolvedor.

### Fluxo 1: ingestão do PDF

```mermaid
flowchart LR
    U["Usuário autenticado no Streamlit"] -->|"Envia o PDF"| API["FastAPI valida acesso e arquivo"]
    API -->|"Guarda o PDF privado com expiração"| OBJ["S3 / Cloud Storage"]
    API --> EXT["Extrai texto e divide por página e trecho"]
    EXT -->|"Texto, página, IDs e versão"| PG["PostgreSQL gerenciado"]
    EXT -->|"Texto dos trechos"| EMB["Titan no Bedrock / Gemini Embedding no Vertex AI"]
    EMB -->|"Piloto: vetores ligados aos trechos"| PG
    EMB -.->|"Alternativa: vetores, IDs, páginas e filtros"| IDX["OpenSearch / Vector Search"]
```

O PostgreSQL é a fonte dos trechos. No piloto, `pgvector` guarda os vetores no mesmo banco. Se a busca usar um índice dedicado, esse índice recebe os vetores e suas referências; o texto permanece no PostgreSQL. Escolha um caminho vetorial por implantação, não os dois.

### Fluxo 2: pergunta e resposta

```mermaid
flowchart LR
    U["Usuário no Streamlit"] -->|"Envia a pergunta"| API["FastAPI valida a sessão e os documentos permitidos"]
    API -->|"Gera o vetor da pergunta"| EMB["Mesmo modelo e dimensão da ingestão"]
    EMB -->|"Vetor e filtros autorizados"| BUSCA{"Onde buscar?"}
    BUSCA -->|"Piloto: similaridade com pgvector"| PG["PostgreSQL retorna trechos autorizados"]
    BUSCA -->|"Índice dedicado: consulta filtrada"| IDX["OpenSearch / Vector Search"]
    IDX -->|"Retorna IDs e páginas; a API revalida o acesso"| PG
    PG -->|"A API envia a pergunta e os trechos selecionados"| LLM["Bedrock Converse / Gemini no Vertex AI"]
    LLM -->|"A API devolve a resposta e as páginas recuperadas"| U
    API -.->|"rag.answer: ID, duração e outros metadados"| LF["Langfuse Cloud"]
```

No caminho com índice dedicado, os IDs localizam os trechos, mas não autorizam a leitura. A API confere o acesso no PostgreSQL antes de recuperar o texto e enviá-lo ao modelo. O trace não recebe o texto do PDF, a pergunta nem a resposta.

### Equivalentes por camada

| Componente atual | Arquitetura AWS | Arquitetura Google Cloud |
| --- | --- | --- |
| **Streamlit + FastAPI** | Imagens no **Amazon ECR**; serviços separados em **ECS com Fargate**. Entrada HTTPS autenticada por **Application Load Balancer**; FastAPI em rede privada, acessível pelo serviço de interface. | Imagens no **Artifact Registry**; serviços separados no **Cloud Run**. Interface com acesso protegido; a conta de serviço da interface chama a API não pública com token de identidade. |
| **DuckDB: sessões, metadados e histórico** | **Amazon RDS for PostgreSQL**; **Aurora PostgreSQL** como alternativa quando os requisitos de disponibilidade e escala justificarem. | **Cloud SQL for PostgreSQL**; **AlloyDB for PostgreSQL** como alternativa quando a carga justificar. |
| **DuckDB: SQL analítico sobre arquivos** | **Athena** consultando Parquet no **S3**. Opcional, não substitui o banco de sessões. | **BigQuery** para análise, inclusive tabelas externas sobre Parquet no **Cloud Storage**. Opcional, não substitui o banco de sessões. |
| **Qdrant: busca vetorial** | Começar com **pgvector no PostgreSQL gerenciado**. Avaliar **Amazon OpenSearch Serverless** se busca híbrida ou escala independente do banco forem prioridades. | Começar com **pgvector no PostgreSQL gerenciado**. Avaliar **Vertex AI Vector Search** se volume e latência justificarem um índice dedicado. |
| **FastEmbed: embeddings** | **Amazon Bedrock**, por exemplo **Titan Text Embeddings V2**. Comparar com alternativas disponíveis usando perguntas e PDFs em português. | **Gemini Embedding no Vertex AI**. Fixar o modelo e a dimensão de saída, validados com a mesma amostra em português. |
| **Groq: geração** | **Amazon Bedrock Runtime**, pela API **Converse**, com um modelo de geração compatível na região escolhida. | **Gemini no Vertex AI**, pela API de geração de conteúdo e com identidade da carga de trabalho. |
| **Arquivo original** | **S3 privado**, com criptografia e política de expiração. | **Cloud Storage privado**, com criptografia e política de expiração. |
| **Chaves, logs e tracing** | **AWS Secrets Manager**, papéis IAM por serviço e **CloudWatch**. Traces de RAG no **Langfuse Cloud**. | **Secret Manager**, contas de serviço por componente e **Cloud Logging**. Traces de RAG no **Langfuse Cloud**. |

### Decisões de arquitetura

- **Começar simples:** usar um PostgreSQL gerenciado com tabelas de documentos, trechos, sessões e histórico, e `pgvector` no mesmo banco. Reavaliar com latência p95, qualidade da recuperação, volume de vetores e custo. Em um índice dedicado, guardar vetores, identificadores, páginas e os campos necessários para filtrar por usuário/documento; a API carrega os trechos autorizados da fonte de dados. Excluir um documento também deve remover seus trechos, vetores e referências.
- **Embeddings e geração são diferentes:** FastAPI passa a chamar duas APIs gerenciadas, sem hospedar servidor de modelo próprio. Trocar FastEmbed por Titan ou Gemini Embedding exige gerar novos vetores e reindexar o acervo; não reutilizar os vetores antigos. Manter versão, dimensão e métrica de similaridade junto à configuração do índice.
- **Langfuse Cloud é SaaS:** criar um projeto por ambiente, configurar `LANGFUSE_BASE_URL` com o endpoint HTTPS da região escolhida e injetar as duas chaves pelo gerenciador de segredos. Correlacionar o ID da requisição com `rag.answer`, registrando metadados sanitizados. Os trechos usados na resposta vão ao provedor de geração, não ao trace. Confirmar residência dos dados e regras de saída de rede, já que o Langfuse Cloud é um serviço externo. Não reutilizar chaves da instância local. Se a política exigir manter o tracing na conta ou no projeto do cliente, o Langfuse tem opções self-hosted **na própria nuvem** via Terraform para [AWS](https://langfuse.com/self-hosting/deployment/aws) e [GCP](https://langfuse.com/self-hosting/deployment/gcp). É uma opção diferente do SaaS: acrescenta infraestrutura e operação.
- **Escala e segurança:** adicionar autenticação e autorização por sessão/documento, tirar estado e locks do processo, e coordenar ingestão, reindexação e expiração com operações idempotentes. Para uploads longos, mover a ingestão pra um worker com fila (**SQS** na AWS ou **Pub/Sub** no GCP). Usar concorrência e limites de upload explícitos. Não publicar o código local como está.

### Segurança: identidade, acesso aos PDFs e operação

**Status:** controles propostos para o piloto autenticado. A API local atual não implementa este modelo. O token de sessão do RAG identifica uma sessão, não substitui a identidade do usuário.

#### 1. Quem entra e quem pode chamar a API

| Fronteira | AWS | Google Cloud |
| --- | --- | --- |
| **Usuário → Streamlit** | HTTPS no Application Load Balancer com login via Cognito ou provedor OIDC corporativo. As tarefas do Streamlit aceitam tráfego só do balanceador. Se a interface usar as claims encaminhadas pelo ALB, validar a assinatura e o ARN do balanceador esperado; não confiar em cabeçalhos fornecidos pelo navegador. | Login OIDC via Identity Platform ou provedor corporativo. O Streamlit controla a sessão do usuário; a identidade da conta de serviço não é a identidade da pessoa. |
| **Streamlit → FastAPI** | FastAPI em serviço privado; Security Groups limitam o acesso ao caminho interno da interface. O Streamlit encaminha o token de acesso do usuário destinado à API. A restrição de rede é uma camada adicional, não uma autorização de documentos. | FastAPI no Cloud Run sem invocação pública. Só a conta de serviço do Streamlit recebe `roles/run.invoker` nesse serviço. Ela usa um token de identidade do Google em `X-Serverless-Authorization`; a credencial do usuário fica em `Authorization` (por exemplo, ID token do Identity Platform) e é validada pela aplicação. |

Em ambos os casos, a API verifica assinatura, emissor, validade e destinatário do token conforme o provedor, além do tipo e dos escopos exigidos. Deriva o usuário e sua organização a partir da identidade validada e das permissões armazenadas, nunca de um ID informado livremente pelo cliente. Se a UI usar cookies de sessão, configurá-los com `Secure` e `HttpOnly` e aplicar proteção contra CSRF nas operações que alteram dados.

#### 2. Qual usuário pode ver qual dado

- **Negar por padrão.** Vincular sessão, documento, trecho e histórico a uma organização e ao proprietário ou grupo autorizado. Validar permissão em upload, consulta, leitura e exclusão. Separar papéis de leitor, editor e administrador; ser administrador de uma organização não dá acesso a outras.
- **Filtrar antes da busca e revalidar antes da geração.** Com `pgvector`, aplicar o escopo na consulta PostgreSQL. Com índice dedicado, enviar filtros derivados no servidor e usar os IDs retornados apenas como referências. A API revalida permissões no PostgreSQL antes de buscar o texto. Não enviar ao modelo trechos, títulos ou páginas fora do escopo.
- **Usar RLS como segunda camada.** Propor políticas de acesso por linha no PostgreSQL para tabelas com dados de usuários. O papel de banco usado pela aplicação não deve ser dono das tabelas, superusuária ou ter `BYPASSRLS`. Em conexões reutilizadas, manter o contexto de autorização limitado à transação.

#### 3. Como proteger documentos, credenciais e traces

- **Dados e upload:** buckets e bancos privados, TLS e criptografia em repouso. Validar tamanho e estrutura do PDF, limitar tempo e recursos do parser e aplicar cotas por usuário ou organização. Definir prazo de retenção e excluir o PDF, os trechos, os vetores e o histórico associado conforme a política do piloto.
- **Credenciais e rede:** usar papéis IAM de tarefa na AWS ou contas de serviço no GCP, separados por componente e com permissões mínimas. Guardar chaves do Langfuse e outros segredos só no gerenciador de segredos, com rotação. Restringir a saída aos serviços usados e separar ambientes e dados de clientes.
- **Modelo e observabilidade:** tratar o texto do PDF como dado, não como instrução para o sistema. Enviar ao provedor do modelo apenas os trechos autorizados e necessários. No Langfuse Cloud, registrar ID da requisição, tempos e códigos de resultado, sem PDF, perguntas, respostas ou tokens. Registrar alterações de permissão e exclusões em auditoria separada, com acesso restrito.

**Critérios de aceite do piloto:** requisição sem credencial ou com token inválido é recusada; a identidade do serviço não concede acesso a PDFs; dois usuários de organizações diferentes não leem sessões ou documentos um do outro; retirar uma permissão bloqueia novas consultas; e logs e traces do teste não contêm nomes de arquivos, conteúdo ou segredos.

**Referências:** [Autenticação no ALB](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/listener-authenticate-users.html), [validação de tokens Cognito](https://docs.aws.amazon.com/cognito/latest/developerguide/amazon-cognito-user-pools-using-tokens-verifying-a-jwt.html), [chamadas autenticadas no Cloud Run](https://docs.cloud.google.com/run/docs/authenticating/service-to-service) [validação do ID token do usuário](https://firebase.google.com/docs/auth/admin/verify-id-tokens) e [Row-Level Security no PostgreSQL](https://www.postgresql.org/docs/current/ddl-rowsecurity.html).

### Observabilidade do RAG: Langfuse local, on-premises e na nuvem

**O que existe hoje:** `rag.langfuse_smoke` verifica conectividade e envio de um trace sintético. No fluxo da aplicação, `rag.answer` registra duração e metadados operacionais, sem o texto do PDF, pergunta ou resposta. A decomposição por etapa, os painéis, os alertas e as avaliações abaixo são **propostos**, não configurados pelo repositório.

| Ambiente | Traces e avaliação do RAG | Saúde da infraestrutura |
| --- | --- | --- |
| Desenvolvimento local | Langfuse self-hosted com Docker Compose, acessível por loopback; projeto de teste. | Logs da aplicação e dos containers; health checks da FastAPI. |
| On-premises | Langfuse self-hosted em infraestrutura interna, com HTTPS, acesso restrito e projeto próprio para cada ambiente. Para operação permanente, planejar backups e alta disponibilidade conforme o ambiente; não tratar o Compose local como produção. | OpenTelemetry/Prometheus e Grafana, ou as ferramentas corporativas existentes. Monitorar também os serviços que sustentam o próprio Langfuse. |
| AWS | Langfuse Cloud, com projeto e chaves do ambiente, ou Langfuse self-hosted na conta AWS se houver exigência de residência. | CloudWatch: ECS, balanceador, banco, fila e logs da FastAPI. |
| Google Cloud | Langfuse Cloud, com projeto e chaves do ambiente, ou Langfuse self-hosted no projeto GCP se houver exigência de residência. | Cloud Monitoring e Cloud Logging: Cloud Run, banco, fila e logs da FastAPI. |

A instrumentação de RAG é a mesma nos ambientes, desde que o servidor seja compatível com o SDK. Mudam o endpoint HTTPS de `LANGFUSE_BASE_URL` (loopback HTTP apenas no desenvolvimento local), as chaves e a configuração de rede. Não reutilizar credenciais entre ambientes.

#### O que acompanhar no Langfuse

| Fluxo | Traces e etapas propostas | O que observar |
| --- | --- | --- |
| Ingestão | `rag.ingest` com validação, extração, embeddings e indexação. | Tempo por etapa, taxa de falha, volume processado e versão do embedding. |
| Pergunta e resposta | `rag.answer` com embeddings da consulta, `rag.retrieve` e `rag.generate`. | Latência p95 total e por etapa; falhas e timeouts; recuperação vazia; uso de tokens e custo quando informados pelo provedor ou calculáveis com tabela de preços conhecida. Custo do modelo não equivale ao custo total da nuvem. |
| Qualidade | Dataset de PDFs sintéticos com perguntas, respostas e páginas esperadas. | Acerto da página recuperada e da resposta esperada em versões comparáveis. Ausência de erro técnico não mede qualidade da resposta. |

Correlacionar os logs da FastAPI com o trace por um ID de requisição, e comparar resultados por ambiente e versão do aplicativo. Usar uma lista explícita de campos permitidos para a telemetria: por exemplo, duração, resultado, provedor/modelo e quantidade de páginas recuperadas. Não exportar nomes de arquivos, documentos, perguntas, respostas, chaves ou mensagens de exceção sem tratamento. Se adicionar instrumentação automática de modelos, confirmar que ela não captura entradas ou saídas.

**Alertas e validação do piloto:** medir uma linha de base antes de fixar limiares. Começar com alerta de p95 e de volume de falhas, com janela e volume mínimo de amostras. Usar a ferramenta de infraestrutura para disponibilidade, CPU, memória, fila e falta de telemetria: não receber traces não prova que o RAG está saudável. Carregar um PDF sintético, conferir as etapas do trace e o mesmo ID nos logs, e verificar que a API continua respondendo se a exportação de traces estiver indisponível.

**Referências:** [SDKs e compatibilidade](https://langfuse.com/docs/observability/sdk/overview), [métricas do Langfuse](https://langfuse.com/docs/metrics/overview) e [alertas](https://langfuse.com/docs/observability/features/alerts).

### Infraestrutura como código (Terraform)

**Proposta, não implementada neste repositório.** Usar Terraform para reproduzir um ambiente por nuvem sem copiar configurações do console. Manter módulos AWS e GCP separados: a entrada é parecida (projeto, região, ambiente e orçamento), mas rede, IAM e serviços são diferentes.

```text
infra/
  bootstrap/                       # estado remoto e identidade inicial do CI
  aws/modules/                     # VPC, ECS/ALB, RDS, S3, IAM, logs e orçamento
  gcp/modules/                     # rede, Cloud Run, Cloud SQL, GCS, IAM, logs e orçamento
  environments/
    aws/pilot/
    gcp/pilot/
```

1. **Bootstrap e estado:** criar um backend remoto por conta/projeto e separar os estados por ambiente. Na AWS, S3 privado, versionado e criptografado, com `use_lockfile`; no GCP, Cloud Storage privado, versionado e com o bloqueio do backend GCS. Restringir leitura/escrita do estado à equipe responsável.
2. **Implantação:** módulos declaram rede, identidades, execução, persistência e controles de custo. Para Bedrock e Vertex AI, autenticar com identidades da carga, sem chaves de longa duração. Criar valores dos segredos do Langfuse fora do Terraform e passar apenas referências à aplicação; não incluir os valores no código, estado ou planos. Criar os projetos do Langfuse Cloud separadamente e injetar só referências aos segredos na implantação.
3. **CI e mudanças:** PR roda `terraform fmt -check` e `terraform validate`; `plan` com credenciais temporárias de escopo limitado apenas em execuções confiáveis. Revisar o plano e exigir aprovação explícita antes de `apply`. Não publicar o plano bruto como artefato público. Fixar versões de Terraform/provedores, versionar o arquivo de lock e marcar recursos com ambiente, aplicação e responsável pelos custos.
4. **Após o apply:** migrações de banco e smoke test são passos separados. Conferir acesso autenticado, isolamento entre usuários e trace com PDF sintético antes de liberar tráfego. Documentar rollback de imagem, restauração de estado e destruição do piloto sem remover backups por engano.

Referências: [backend S3](https://developer.hashicorp.com/terraform/language/backend/s3) e [backend GCS](https://developer.hashicorp.com/terraform/language/backend/gcs).

### FinOps: estimativa do piloto e custo de operar

**Estimativa de planejamento em USD, consultada em 04/12/2026, sem impostos, créditos ou descontos.** Referência: AWS `us-east-1` e GCP `us-central1` para infraestrutura; modelos usam as tarifas de referência indicadas abaixo. Não é cotação para o Brasil nem dimensionamento de produção. Supõe um piloto em zona única, sem alta disponibilidade no banco, com `pgvector` no próprio PostgreSQL, 20 GiB no banco e 1 GiB de PDFs. Carga mensal: 100 PDFs, 1.000 respostas, 2 milhões de tokens de entrada e 300 mil de saída na geração, e 1 milhão de tokens de embeddings. Dimensionar de novo com o tráfego medido.

| Custo mensal de nuvem e SaaS | AWS | Google Cloud |
| --- | ---: | ---: |
| Execução | **US$ 36**: duas tarefas Linux/x86 de 0,5 vCPU e 1 GiB por 730 h. | **US$ 1,06** antes da franquia: cobrança por requisição, zero instâncias mínimas e hipótese de 40 mil vCPU-s + 40 mil GiB-s ativos nos dois serviços. Contabilizar o tempo ativo das sessões do Streamlit. |
| Rede fixa | **US$ 49,28**: um ALB público (US$ 16,43) e um NAT Gateway (US$ 32,85) por 730 h, para a topologia com egress privado. | **Sem componente fixo adicional no cenário**: ingress autenticado padrão do Cloud Run e egress externo padrão. Se exigir balanceador dedicado, IAP via balanceador, Cloud NAT ou saída privada, recalcular. |
| PostgreSQL e disco | **US$ 20–35** de reserva de planejamento para RDS Single-AZ pequeno + disco; confirmar classe e SKU no calculador. | **US$ 52,71**: Cloud SQL com 1 vCPU, 3,75 GiB e 20 GiB SSD por 730 h. |
| Geração e embeddings | **~US$ 0,21**: Nova Lite a US$ 0,06/0,24 por milhão de tokens de entrada/saída (referência AWS para Ohio; conferir a região de execução) e Titan V2 a US$ 0,02/milhão. | **~US$ 0,47**: Gemini 2.5 Flash-Lite a US$ 0,10/0,40 por milhão de entrada/saída e Gemini Embedding a US$ 0,15/milhão de tokens. Tarifas globais de referência; confirme o endpoint e a região exigidos. |
| Armazenamento, rede variável e monitoramento nativo | **US$ 10–25** de reserva para S3, logs, LCU, IPv4 público, tráfego e backups adicionais de baixo volume. | **US$ 5–15** de reserva para Cloud Storage, logs, tráfego e backups adicionais de baixo volume. |
| Langfuse Cloud | **US$ 0 no Hobby** se volume e requisitos couberem no plano; Core tem base de **US$ 29**, mais eventual excedente. | Mesma premissa. |
| **Faixa inicial de infraestrutura e SaaS, com Hobby** | **~US$ 115–150/mês** | **~US$ 60–70/mês** |

Os perfis de execução são diferentes por desenho; o exemplo não prova que uma nuvem seja mais barata para a mesma capacidade. Não inclui alta disponibilidade, índice vetorial dedicado, ambientes extras, WAF, IdP pago, OCR, avaliações com outro modelo ou trabalho humano. Cada trace, observação e score pode consumir unidades do Langfuse; não dimensionar o plano apenas pelo número de perguntas. Para on-premises, trocar o SaaS por uma conta de capacidade local: compute, disco, backups, rede e horas de operação do próprio Langfuse.

#### Esforço de implementação e operação

| Entrega do primeiro piloto, numa nuvem | Faixa inicial |
| --- | ---: |
| Terraform, IAM/rede, segredos, CI e deploy isolado | 16–28 h |
| Adaptadores PostgreSQL/`pgvector` e modelos, autenticação e testes de isolamento | 24–40 h |
| Tracing e painéis, teste com PDF sintético, runbook e primeira calibração de custos | 12–20 h |
| **Total único estimado** | **52–88 h** |

**Custo único = horas × valor-hora.** A US$ 60/h, só como exemplo de cálculo, seriam **US$ 3.120–5.280** para o primeiro piloto. A segunda nuvem deve ser estimada à parte: reutiliza testes e interfaces, não a configuração de rede e IAM. Reservar **3–6 h/mês** de operação inicial para revisar relatórios, alertas, retenção e incidentes leves; isso é mão de obra separada das faturas de nuvem. As faixas são hipóteses, não esforço medido nem SLA.

**Controle mensal:** criar orçamentos e alertas de custo por ambiente; alertas não são um teto de gasto. Para limitar consumo, definir cotas de upload e chamadas, tamanho de contexto, limites de concorrência, máximos de instâncias e retenção de logs/traces. Acompanhar **custo por resposta bem-sucedida** e **custo de ingestão por PDF**, separando custo fixo do variável. Revisar o estimado contra a fatura e a telemetria depois do primeiro ciclo.

**Referências de preços:** [AWS Fargate/ALB/NAT](https://docs.aws.amazon.com/solutions/latest/prebid-server-deployment-on-aws/cost1.html), [RDS PostgreSQL](https://aws.amazon.com/rds/postgresql/pricing/), [Bedrock](https://aws.amazon.com/bedrock/pricing/), [referência Nova Lite](https://aws.amazon.com/blogs/machine-learning/effective-cost-optimization-strategies-for-amazon-bedrock/), [Cloud Run](https://cloud.google.com/run/pricing), [Cloud SQL](https://cloud.google.com/sql/pricing), [modelos Google](https://cloud.google.com/model-garden/pricing) e [Langfuse](https://langfuse.com/pricing).

### Recomendações para um primeiro piloto

- **AWS:** ECS/Fargate + RDS PostgreSQL com `pgvector` + S3 + Bedrock + Langfuse Cloud.
- **GCP:** Cloud Run + Cloud SQL PostgreSQL com `pgvector` + Cloud Storage + Vertex AI (Gemini e Gemini Embedding) + Langfuse Cloud.

Em cada piloto: carregar um PDF sintético, fazer uma pergunta com resposta conhecida, validar a página recuperada e localizar `rag.answer` no Langfuse Cloud. Depois, testar isolamento entre usuários, substituição de uma instância sem perder sessão e exclusão do PDF e dos derivados. Só registrar o piloto como validado quando essas evidências passarem.

**Referências:** [ECS/Fargate](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/AWS_Fargate.html), [opções vetoriais AWS](https://docs.aws.amazon.com/decision-guides/latest/decision-guides/vector-database-guide.html), [Cloud Run](https://docs.cloud.google.com/run/docs/container-contract), [Cloud SQL para RAG](https://docs.cloud.google.com/sql/docs/postgres/ai-overview), [Vector Search para RAG](https://docs.cloud.google.com/architecture/gen-ai-rag-vertex-ai-vector-search) e [tracing com Langfuse Cloud](https://langfuse.com/docs/observability/get-started).

## Testes

```bash
python -m pytest -q
```

Os testes não exigem credenciais Groq ou Langfuse. O backend local é single-process; os diretórios de Qdrant e o arquivo DuckDB guardam conteúdo dos documentos e não são criptografados automaticamente.

## Limites e segurança do upload

O processamento valida bytes e estrutura do PDF, rejeita PDFs protegidos por senha, limita páginas e caracteres extraídos e exclui o arquivo temporário ao terminar ou falhar. Limites operacionais configuráveis:

| Variável | Padrão | Efeito |
| --- | ---: | --- |
| `RAG_MAX_PDF_BYTES` | `10485760` (10 MiB) | Rejeita uploads acima do limite |
| `RAG_MAX_PDF_PAGES` | `100` | Rejeita documentos com mais páginas |
| `RAG_MAX_EXTRACTED_CHARS` | `1000000` | Rejeita texto excessivo antes de indexar |
| `RAG_MAX_CONCURRENT_OPERATIONS` | `2` | Limita uploads e perguntas simultâneos |

Essas verificações não substituem limites de CPU, memória e tempo no processo/contêiner, nem autenticação, autorização e políticas de retenção adequadas.

Consulte `openspec/changes/` para os critérios de arquitetura e segurança.
