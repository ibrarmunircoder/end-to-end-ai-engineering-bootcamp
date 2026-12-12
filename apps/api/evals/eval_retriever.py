import os
import boto3

from langsmith import Client
from qdrant_client import QdrantClient
from langchain_aws import BedrockEmbeddings, ChatBedrockConverse
from langchain_core.outputs import LLMResult

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall, Faithfulness, ResponseRelevancy
from api.agents.retrieval_generation import rag_pipeline

bedrock_runtime = boto3.client(
    service_name="bedrock-runtime",
    region_name=os.environ.get("AWS_REGION")
)
qdrant_client = QdrantClient(url="http://localhost:6333")
ls_client = Client(api_key=os.environ.get("LANGSMITH_API_KEY_EVAL_DATASET"))


def is_bedrock_finished(response: LLMResult) -> bool:
  for gen_list in response.generations:
    for gen in gen_list:
      msg = getattr(gen, "message", None)
      meta = getattr(msg, "response_metadata", None) or {}
      info = getattr(gen, "generation_info", None) or {}
      stop_reason = meta.get("stop_reason") or info.get("stop_reason")

      # Bedrock Converse uses 'end_turn' for normal completion and 'max_tokens' when truncated
      if stop_reason in {"max_tokens", "length"}:
        return False
  return True

ragas_llm = LangchainLLMWrapper(ChatBedrockConverse(model="us.anthropic.claude-haiku-4-5-20251001-v1:0", temperature=0), is_finished_parser=is_bedrock_finished)
ragas_embeddings = LangchainEmbeddingsWrapper(BedrockEmbeddings(model_id="amazon.titan-embed-text-v1"))

async def ragas_faithfulness(run, example):
    sample = SingleTurnSample(
        user_input=run.inputs["x"]["question"],
        response=run.outputs["answer"],
        retrieved_contexts=run.outputs["retrieved_context"]
    )

    scorer = Faithfulness(llm=ragas_llm)

    return await scorer.single_turn_ascore(sample)


async def ragas_response_relevancy(run, example):
    sample = SingleTurnSample(
        user_input=run.inputs["x"]["question"],
        response=run.outputs["answer"],
        retrieved_contexts=run.outputs["retrieved_context"]
    )

    scorer = ResponseRelevancy(
        llm=ragas_llm,
        embeddings=ragas_embeddings
    )

    return await scorer.single_turn_ascore(sample)


async def ragas_context_precision_id_based(run, example):
    sample = SingleTurnSample(
        retrieved_context_ids=run.outputs["retrieved_context_ids"],
        reference_context_ids=example.outputs["reference_context_ids"]
    )

    scorer = IDBasedContextPrecision()

    return await scorer.single_turn_ascore(sample)


async def ragas_context_recall_id_based(run, example):
    sample = SingleTurnSample(
        retrieved_context_ids=run.outputs["retrieved_context_ids"],
        reference_context_ids=example.outputs["reference_context_ids"]
    )

    scorer = IDBasedContextRecall()

    return await scorer.single_turn_ascore(sample)


results = ls_client.evaluate(
   lambda x: rag_pipeline(x["question"], qdrant_client),
   data="rag-evaluation-dataset",
   evaluators=[
    ragas_faithfulness,
    ragas_response_relevancy,
    ragas_context_precision_id_based,
    ragas_context_recall_id_based,
   ],
   experiment_prefix="retriever",
   max_concurrency=10
)