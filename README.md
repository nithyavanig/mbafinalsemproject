## Instructions to run individual modules

## Activate local venv

.\.venv\Scripts\Activate.ps1

## Install

python -m pip install -r requirements.txt

## To run Embedding Service

python -c "from app.services.embedding import EmbeddingService; print(EmbeddingService().run())"

## Verify embeddings in Neon console

SELECT COUNT(\*)
FROM public.usecase_embeddings;

## Check the embedding dimensions:

SELECT
usecase_id,
vector_dims(embedding) AS dimensions
FROM public.usecase_embeddings
LIMIT 10;

## Perform a sample similarity search

## Once embeddings are populated, you can test pgvector using two existing historical records.

SELECT
a.usecase_id AS source_usecase,
b.usecase_id AS similar_usecase,

    ROUND(
        (1 - (a.embedding <=> b.embedding))::numeric,
        4
    ) AS cosine_similarity

FROM public.usecase_embeddings a

CROSS JOIN public.usecase_embeddings b

WHERE a.usecase_id = '101'
AND a.usecase_id <> b.usecase_id

ORDER BY a.embedding <=> b.embedding

LIMIT 5;

## Replace '101' with an actual use case ID. This query finds the five historical use cases most similar to use case 101. It demonstrates vector similarity without requiring a new embedding to be generated.

## Execute benchmarking

python -c "from app.services.model_evaluation import ModelEvaluationService; import json; print(json.dumps(ModelEvaluationService().run(), indent=2))"

python -c "from app.services.model_evaluation import ModelEvaluationService; import json; print(json.dumps(ModelEvaluationService().run(), indent=2))"

## Expected output location

rag-service/
└── model_evaluation_reports/
└── model_benchmark_report.json

## How to evaluate whether predictions improved

Your previous results were:

Model Domain Subdomain Risk Tier
MiniLM 95% 27% 45%
BGE-small 100% 30% 44%
E5-base 100% 31% 43%

After running the enhanced benchmark, compare the same metrics using the same dataset split
