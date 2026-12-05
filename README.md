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

**Estrutura proposta, não implementada no repositório.** Para o piloto, manter um *root module* por ambiente e provedor. O bootstrap fica separado porque cria o backend remoto que os demais componentes usam. Módulos reaproveitam padrões, mas AWS e GCP não precisam fingir que compartilham o mesmo modelo de rede ou IAM.

```text
infra/
  bootstrap/
    aws/sa-east-1/               # bucket de estado, chave e identidade de CI
    gcp/southamerica-east1/     # bucket de estado, chave e identidade de CI
  modules/
    aws/                        # foundation/, data/, app/, operations/
    gcp/                        # foundation/, data/, app/, operations/
  live/
    aws/sa-east-1/pilot/         # root: providers, módulos e inputs do piloto AWS
    gcp/southamerica-east1/pilot/ # root: providers, módulos e inputs do piloto GCP
```

- **Foundation:** rede e sub-redes, limites de ingresso/egresso e identidades. **Data:** PostgreSQL gerenciado, bucket privado e backups. **App:** registro de imagens, execução, roteamento e referências a segredos. **Operations:** retenção de logs, exportação de métricas, tags, orçamento e alertas. O root liga esses módulos por inputs e outputs, sem copiar código entre ambientes.
- **Estados:** backend remoto, privado, versionado e criptografado; S3 com `use_lockfile` na AWS e backend GCS com locking no GCP. Um estado por piloto, além do bootstrap. Só separar estados de rede, dados e app quando houver motivo concreto, como donos diferentes ou ciclos de mudança independentes. Ambientes de produção não compartilham o estado nem a conta/projeto do piloto.
- **Entrega:** PR roda `terraform fmt -check` e `terraform validate`. Rodar `plan` apenas em execução confiável, com credenciais temporárias via OIDC/federação. Fixar versões dos provedores e versionar o lockfile. Revisar mudanças e exigir aprovação antes de `apply`; não publicar planos brutos. Bedrock e Vertex AI usam identidades da carga. Valores das chaves do Langfuse são cadastrados fora do Terraform e referenciados pela aplicação.
- **Ciclo dos dados:** aplicar infraestrutura, rodar migração PostgreSQL separadamente, subir imagens versionadas e validar login, isolamento e trace. Proteger banco e buckets contra exclusão acidental; revisar backups e separar o procedimento de desligar o piloto do de excluir dados e recursos.

#### Divisão arquivo por arquivo

**Em cada root de piloto** (`infra/live/aws/sa-east-1/pilot/` e `infra/live/gcp/southamerica-east1/pilot/`):

| Arquivo | Responsabilidade |
| --- | --- |
| `backend.tf` | Configura o backend remoto daquele ambiente (S3 ou GCS), apontando para o bucket já criado no bootstrap. Sem credenciais no arquivo. |
| `versions.tf` | Declara a versão mínima do Terraform e as restrições dos providers. Versionar o `.terraform.lock.hcl` gerado para cada root. |
| `providers.tf` | Define a região e a conta/projeto do provedor. A autenticação vem da identidade da execução, não de chaves no arquivo. |
| `main.tf` | Compõe `foundation`, `data`, `app` e `operations`, passando, por exemplo, a rede de `foundation` para `data` e os endpoints de `data` para `app`. |
| `variables.tf` | Tipos, descrições e validações para região, ambiente, capacidade, retenção e orçamento. |
| `locals.tf` | Convenções de nomes e tags/labels que se repetem dentro do root. Só criar se houver repetição. |
| `terraform.tfvars.example` | Exemplo de entradas sem segredos: região, projeto/conta, ambiente, limites e orçamento em dólares. |
| `outputs.tf` | Endpoints úteis e identificadores operacionais permitidos, sem retornar chaves, senhas ou tokens. |

**Em cada módulo**, começar com `main.tf`, `variables.tf` e `outputs.tf` (e `versions.tf` quando declarar requisitos de provider). Se um módulo crescer, separar por assunto dentro da mesma pasta:

| Módulo | Arquivos quando houver volume | O que contém |
| --- | --- | --- |
| `foundation/` | `network.tf`, `iam.tf` | VPC, sub-redes e identidades da aplicação/worker; não confundir com a identidade privilegiada do bootstrap. |
| `data/` | `postgres.tf`, `objects.tf` | Banco, disco/backup, bucket de PDFs e ciclo de vida. Migração de esquema roda fora do Terraform. |
| `app/` | `registry.tf`, `compute.tf`, `routing.tf` | ECR ou Artifact Registry, ECS ou Cloud Run, ingress e referências de segredos. |
| `operations/` | `logging.tf`, `budgets.tf`, `alerts.tf` | Retenção de logs, orçamento e alertas de infraestrutura. Os painéis do Langfuse não fazem parte do piloto Terraform inicial. |

**No bootstrap**, além dos arquivos comuns, usar `state.tf` para o bucket/criptografia/versionamento e `ci_identity.tf` para a federação do CI. O bootstrap tem execução e estado próprios: o root de piloto não cria nem controla o backend que usa.

O Terraform lê os arquivos `.tf` de **uma pasta** como uma configuração única. Dividir arquivos melhora a leitura; não cria estados separados nem ordem de execução. Dependências vêm das referências entre recursos/módulos. Não versionar estados, planos, `.terraform/` ou arquivos de variáveis com segredos.

Referências: [estrutura de módulos](https://developer.hashicorp.com/terraform/language/modules/develop/structure), [arquivos de configuração](https://developer.hashicorp.com/terraform/language/files), [Terraform S3](https://developer.hashicorp.com/terraform/language/backend/s3) e [Terraform GCS](https://developer.hashicorp.com/terraform/language/backend/gcs).

### FinOps: piloto em São Paulo (USD)

**Reserva orçamentária preliminar, não cotação oficial.** Infraestrutura de referência: AWS **São Paulo (`sa-east-1`)** e Google Cloud **São Paulo (`southamerica-east1`)**. Valores em USD, sem impostos, conversão cambial, descontos ou créditos. Os intervalos abaixo são premissas de planejamento: as tarifas de todos os SKUs regionais não foram validadas. Gere uma cotação salva nos calculadores oficiais antes de aprovar o piloto.

**Carga mensal de referência:** 100 PDFs, 1.000 respostas, 20 GiB de PostgreSQL e 1 GiB de PDFs. Sem banco de alta disponibilidade ou índice vetorial dedicado; usa `pgvector`. Geração de 2 milhões de tokens de entrada e 300 mil de saída; 1 milhão de tokens de embeddings. Não inclui OCR, WAF, IdP pago ou trabalho humano.

| Reserva mensal | AWS São Paulo | GCP São Paulo |
| --- | ---: | ---: |
| Execução | **US$ 55–65**: duas tarefas Fargate Linux/x86 de 0,5 vCPU e 1 GiB, ligadas por 730 h. | **US$ 2–5**: dois serviços Cloud Run, sem instância mínima, hipótese de 40 mil vCPU-s e 40 mil GiB-s ativos; considerar as sessões WebSocket do Streamlit. |
| Rede fixa | **US$ 75–105**: um ALB público e um NAT Gateway, por 730 h. IPv4 público, tráfego NAT e LCU entram na reserva variável. | **Sem reserva fixa adicional neste desenho**: ingress padrão autenticado do Cloud Run e saída externa padrão. Acrescentar custo se o cliente exigir Cloud NAT, balanceador dedicado ou outro caminho privado. |
| PostgreSQL e SSD | **US$ 35–55**: RDS PostgreSQL Single-AZ de classe pequena, com 20 GiB; selecionar a classe no calculador. | **US$ 75–100**: Cloud SQL PostgreSQL, uma zona, referência de 1 vCPU, 3,75 GiB de RAM e 20 GiB SSD, por 730 h. |
| Modelos | **US$ 1–5** de reserva para geração e embeddings, a recalcular com modelos e endpoints permitidos. | **US$ 1–5** de reserva para geração e embeddings, a recalcular com modelos e endpoints permitidos. |
| Storage, rede variável, backup e observabilidade nativa | **US$ 15–35**: S3, backups, IPv4, LCU, tráfego/NAT variável e logs. | **US$ 10–25**: Cloud Storage, backups, tráfego e logs. |
| Langfuse Cloud | **US$ 0** se o plano Hobby atender uso e requisitos; Core parte de **US$ 29/mês**, mais eventual excedente. | Mesma premissa. |
| **Orçamento mensal arredondado com Hobby** | **~US$ 180–270** | **~US$ 90–135** |

**Região da infraestrutura não é residência ponta a ponta.** O [Titan Text Embeddings V2](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-titan-text-embeddings-v2.html) lista inferência local em São Paulo, mas a [ficha do Nova Lite](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-lite.html) não lista essa região. No Google Cloud, confirmar localidade de cada modelo de geração e embeddings; não assumir que um endpoint global processa só no Brasil. O [Langfuse Cloud](https://langfuse.com/security/data-regions) não lista uma região brasileira. Se houver exigência de manter dados e traces no país, selecionar modelos com processamento autorizado e orçar Langfuse self-hosted no Brasil. O custo dessa alternativa não está na linha Hobby.

**Esforço de implementação:** 16–28 h para Terraform/IAM/CI; 24–40 h para adaptadores, autenticação e testes; 12–20 h para observabilidade, validação e runbook. **Total inicial: 52–88 h** na primeira nuvem, ou **US$ 3.120–5.280** se a taxa ilustrativa for US$ 60/h. A taxa não é preço de mercado. Para operar, reservar **3–6 h/mês**, separadas da fatura, e estimar a segunda nuvem após validar a primeira.

**Como recalcular:** replicar as quantidades acima no [AWS Pricing Calculator](https://calculator.aws/) e no [Google Cloud Pricing Calculator](https://cloud.google.com/products/calculator), selecionando as regiões de São Paulo. Conferir [RDS](https://aws.amazon.com/rds/postgresql/pricing/), [Cloud SQL](https://cloud.google.com/sql/pricing), [Cloud Run](https://cloud.google.com/run/pricing) e [Langfuse](https://langfuse.com/pricing) nas tabelas oficiais; confirmar preços de modelos e disponibilidade no endpoint escolhido. Durante o piloto, acompanhar custo por resposta bem-sucedida e por PDF, separar custo fixo do variável e revisar após a primeira fatura. Alertas de orçamento não desligam recursos nem limitam chamadas automaticamente.

### Requisitos e critérios de aceite

**Metas iniciais propostas, não medidas e sem compromisso de SLA.** Usar o mesmo conjunto de PDFs sintéticos e de perguntas, o mesmo volume e a mesma janela de medição nos dois pilotos. Se os modelos forem diferentes, registrar o modelo e a versão em cada resultado. A referência de capacidade é a mesma de FinOps: 100 PDFs e 1.000 perguntas por mês.

| Critério | Meta inicial e evidência esperada |
| --- | --- |
| **Capacidade e latência** | Simular até duas perguntas simultâneas. Em pelo menos 100 execuções bem-sucedidas, medir o p95 do envio na interface até a resposta completa; alvo inicial de até **8 s**. Reportar falhas e partidas frias separadamente. Medir também tempo de upload até índice consultável; alvo de **90 s** para um PDF sintético com até 30 páginas de texto e dentro do limite de tamanho. |
| **Recuperação e qualidade** | Em pelo menos 30 perguntas respondíveis com páginas de referência, a página esperada deve estar entre as cinco primeiras em **pelo menos 90%** dos casos. Revisar se a resposta está apoiada nos trechos corretos e reportar essa taxa separadamente. Usar outro conjunto de perguntas sem resposta no PDF para validar que o sistema admite a falta de evidência. |
| **Segurança e residência** | Não pode haver acesso cruzado entre usuários/organizações nos testes de isolamento e revogação. Registrar região de PDFs, banco, backups, processamento de modelos e traces; se residência no Brasil for obrigatória, não aprovar destinos não autorizados. |
| **Operação e custo** | Correlacionar uma resposta e uma falha simulada ao respectivo trace ou log pelo ID da requisição, sem conteúdo ou credenciais. Registrar custo observado por PDF indexado e por resposta bem-sucedida, distinguindo custo fixo, variável e faixas estimadas em FinOps. |
| **Recuperação** | Demonstrar restauração em ambiente separado. Metas iniciais: **RPO de até 24 h** (perda máxima tolerada de dados) e **RTO de até 4 h** (prazo para restabelecer o serviço), medidas no exercício de restauração, não presumidas porque há backups. |

**Regra de decisão AWS × GCP:** primeiro eliminar qualquer opção que não cumpra os requisitos obrigatórios de segurança e residência. Entre as opções elegíveis, comparar qualidade da recuperação, p95 de resposta, custo observado e horas de operação. Registrar cenário, configuração, resultado e link da evidência em um resumo por nuvem. Até executar os testes, marcar os resultados como **pendentes**, não como aprovados.

### Falhas, recuperação e continuidade

| Situação | Comportamento esperado no piloto |
| --- | --- |
| **O PDF não sustenta uma resposta** | Informar que faltou evidência. Não inventar uma resposta nem apresentar páginas recuperadas como prova de uma afirmação que não está no documento. |
| **Modelo indisponível ou com timeout** | Encerrar dentro do limite configurado, com poucas retentativas apenas em erros transitórios. Informar que a resposta não pôde ser gerada e registrar o ID da requisição. Não trocar automaticamente de provedor ou região. |
| **Banco, índice ou autorização indisponível** | Recusar a consulta sem liberar dados fora do escopo. Não usar cache de outro usuário nem pular a checagem de acesso. |
| **Falha durante a ingestão** | Distinguir documento recebido, em processamento, pronto e com falha. Não publicar índice parcial; manter a última versão válida, se houver. Reexecutar com a mesma identidade de documento/versão para não duplicar registros. |
| **Langfuse indisponível** | O caminho de resposta não depende da entrega do trace. Registrar a falha de exportação nos logs de infraestrutura, sem conteúdo sensível, e alertar se a falta de telemetria persistir. |

**Como recuperar:** recriar a infraestrutura a partir do Terraform e restaurar PostgreSQL e objetos de um ponto compatível. Com `pgvector`, conferir se os vetores restaurados correspondem à versão dos trechos; com índice dedicado, reconstruir o índice a partir do material autorizado restaurado. Se for necessário reembutir, usar a versão e a dimensão de embeddings documentadas. Não reativar documentos excluídos nem permissões revogadas depois da data do backup. Validar a consulta sintética, os testes de isolamento e os tempos de recuperação antes de voltar a servir tráfego.

**Como voltar de uma versão:** implantar a imagem anterior por tag imutável ou digest, com migrações de banco compatíveis com essa versão. Se não houver compatibilidade, decidir entre corrigir e avançar ou restaurar de acordo com o teste de recuperação; não assumir que reverter a imagem desfaz a migração. Os procedimentos operacionais detalhados e seus responsáveis ficam em um runbook a preparar antes do piloto.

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
