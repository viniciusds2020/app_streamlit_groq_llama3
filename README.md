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

## AWS e Google Cloud: arquiteturas-alvo

**Status:** este repositório implementa a execução local. As opções abaixo são propostas de implantação, não ambientes publicados ou validados. Não basta colocar o código atual em um contêiner: a API ainda não autentica usuários e mantém estado e controles de concorrência no processo local.

```mermaid
flowchart LR
    U["Usuário autenticado"] --> UI["Streamlit"]
    UI --> API["FastAPI"]
    API --> Q["Qdrant remoto<br/>trechos e vetores"]
    API --> DB["PostgreSQL<br/>sessões, metadados e histórico"]
    API -. "PDF original, se houver retenção" .-> OBJ["S3 / Cloud Storage"]
    API --> LLM["Groq<br/>geração a partir dos trechos recuperados"]
    API -. "metadados de tracing" .-> LF["Langfuse"]
```

| Camada | AWS | Google Cloud |
| --- | --- | --- |
| Aplicação | Imagens no Amazon ECR; Streamlit e FastAPI em serviços distintos no Amazon ECS com Fargate. Entrada HTTPS autenticada no Application Load Balancer; API acessível apenas pela rede interna. | Imagens no Artifact Registry; Streamlit e FastAPI em serviços distintos no Cloud Run. Entrada da interface protegida por identidade; a conta de serviço do Streamlit invoca a API não pública com um token de identidade. |
| Sessões e histórico | Amazon RDS for PostgreSQL. | Cloud SQL for PostgreSQL. |
| PDF original, se necessário | Bucket S3 privado, com política de expiração. | Bucket Cloud Storage privado, com política de expiração. |
| Trechos e vetores | Qdrant remoto, gerenciado ou operado em rede privada. | Qdrant remoto, gerenciado ou operado em rede privada. |
| Segredos e operação | AWS Secrets Manager e papéis IAM por serviço; logs no CloudWatch e traces no Langfuse. | Secret Manager e contas de serviço por componente; logs no Cloud Logging e traces no Langfuse. |

Referências: [ECS com Fargate](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/AWS_Fargate.html), [contrato de execução do Cloud Run](https://docs.cloud.google.com/run/docs/container-contract) e [Qdrant gerenciado](https://qdrant.tech/documentation/managed-cloud/).

### O que reutilizar e o que implementar

- **Reutilizar:** o código já aceita Qdrant remoto por `QDRANT_URL` e `QDRANT_API_KEY`. FastEmbed continua rodando na API, e a Groq continua como provedor de geração. Configure saída HTTPS para os serviços usados. Os trechos recuperados usados para responder vão para a Groq; não confundir isso com a telemetria do Langfuse, que não inclui o conteúdo neste projeto.
- **Implementar antes de atender usuários ou escalar:** autenticação e autorização por sessão/documento; adaptador PostgreSQL no lugar do DuckDB; e coordenação de reindexação e limpeza entre réplicas. O DuckDB segue como opção local, não como banco compartilhado por contêineres. S3 e Cloud Storage são opcionais: o código atual não guarda o PDF original. Se a retenção for necessária, implemente o upload e a exclusão também para trechos, vetores e histórico.
- **Configurar observabilidade:** apontar `LANGFUSE_BASE_URL` para uma instância acessível pela API, com chaves no gerenciador de segredos. O Langfuse local em `localhost:3000` não fica acessível às réplicas na nuvem. Correlacionar o ID da requisição da FastAPI com `rag.answer`, sem enviar texto do documento, pergunta ou resposta ao trace.

### Como validar um piloto

1. Em ambiente isolado, fazer upload de um PDF sintético, perguntar algo com resposta conhecida e conferir a página recuperada. Correlacionar o ID da requisição com o trace `rag.answer`.
2. Substituir uma instância da API e confirmar que sessões e vetores continuam disponíveis; testar também que um usuário não consegue ler a sessão de outro.
3. Verificar limites de upload, retenção e exclusão. Medir latência p95 e tempo de inicialização antes de aumentar réplicas.

**Por onde começar:** Cloud Run é um bom primeiro piloto se a prioridade for demonstrar contêineres stateless com pouca operação. ECS/Fargate é uma alternativa quando a rede e os serviços do cliente já estão na AWS. Em ambos os casos, o investimento principal é tornar o estado e os limites independentes do processo, não trocar de provedor de modelo.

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
