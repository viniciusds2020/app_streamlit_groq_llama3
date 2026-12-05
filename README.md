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
