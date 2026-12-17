import boto3
import json
import instructor
import numpy as np
from instructor import Mode
from api.core.config import config
from langsmith import traceable, get_current_run_tree

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import MatchValue, Filter, FieldCondition, Document, Prefetch, FusionQuery
from qdrant_client import models
from api.agents.utils.prompt_management import prompt_template_config

bedrock_runtime = boto3.client(
    service_name="bedrock-runtime",
    region_name=config.AWS_REGION,
)

class RAGUsedContext(BaseModel):
    id: str = Field(description="The ID of the item used to answer the question")
    description: str = Field(description="Short description of the item used to answer the question")

class RAGGenerationResponse(BaseModel):
    answer: str = Field(description="The answer to the question")
    references: list[RAGUsedContext] = Field(description="List of items used to answer the question")

@traceable(
    # Give span a name so we don't rely on the function name
    name="embed_query",
    run_type="embedding",
    metadata={"ls_provider": "amazon_bedrock", "ls_model_name": "amazon.titan-embed-text-v1"}
)
def get_embedding(text, model="amazon.titan-embed-text-v2:0"):
    body = json.dumps({
    "inputText": text
    })

    response = bedrock_runtime.invoke_model(
        body=body,
        modelId=model,
        accept="application/json",
        contentType="application/json",
    )
    response_body = json.loads(response["body"].read())
    embedding = response_body["embedding"]
    current_run = get_current_run_tree()
    if current_run is not None:
        input_tokens = response_body["inputTextTokenCount"]
        current_run.metadata["usage_metadata"] = {
            "input_tokens": input_tokens,
        }

    return embedding

@traceable(
    name="retrieve_data",
    run_type="retriever"
)
def retrieve_data(query, qdrant_client, k=5):
    embedding = get_embedding(query)
    results = qdrant_client.query_points(
        collection_name="Amazon-items-collection-01-hybrid-search",
        prefetch=[
            Prefetch(
                query=embedding,
                using="amazon.titan-embed-text-v2",
                limit=20
            ),
            Prefetch(
                query=Document(
                    text=query,
                    model="qdrant/bm25"
                ),
                using="bm25",
                limit=20
            )
        ],
        query=FusionQuery(fusion=models.Fusion.RRF),
        limit=k
    )

    retrieved_context_ids = []
    retrieved_context = []
    similarity_scores = []
    retrieved_context_ratings = []

    for result in results.points:
        retrieved_context_ids.append(result.payload["parent_asin"])
        retrieved_context.append(result.payload["description"])
        retrieved_context_ratings.append(result.payload["average_rating"])
        similarity_scores.append(result.score)


    return {
        "retrieved_context_ids": retrieved_context_ids,
        "retrieved_context": retrieved_context,
        "similarity_scores": similarity_scores,
        "retrieved_context_ratings": retrieved_context_ratings
    }

@traceable(
    name="format_retrieved_context",
    run_type="prompt"
)
def process_context(context):
    formatted_context = ""

    for id, chunk, rating in zip(context["retrieved_context_ids"], context["retrieved_context"], context["retrieved_context_ratings"]):
        formatted_context += f"- ID: {id}, rating: {rating}, description: {chunk}\n"
    return formatted_context


@traceable(
    name="build_prompt",
    run_type="prompt"
)
def build_prompt(preprocessed_context, question):

    template = prompt_template_config("api/agents/prompts/retrieval_generation.yaml", "retrieval_generation")

    prompt = template.render(preprocessed_context=preprocessed_context, question=question)

    return prompt

@traceable(
    name="generate_answer",
    run_type="llm",
    metadata={"ls_provider": "amazon_bedrock", "ls_model_name": "us.anthropic.claude-sonnet-4-6"}
)
def generate_function(prompt) -> RAGGenerationResponse:
    client = instructor.from_bedrock(
        bedrock_runtime,
        mode=Mode.TOOLS
    )
    response, raw_response = client.create_with_completion(
        modelId="us.anthropic.claude-sonnet-4-6",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "text": prompt
                    }
                ]
            }
        ],
        inferenceConfig={
            "temperature": 0
        },
        response_model=RAGGenerationResponse
    )

    current_run = get_current_run_tree()
    if current_run is not None:
        usage = raw_response["usage"] 
        current_run.metadata["usage_metadata"] = {
            "input_tokens": usage["inputTokens"],
            "output_tokens": usage["outputTokens"],
            "total_tokens": usage["totalTokens"]
        }

    return response

@traceable(
    name="rag_pipeline"
)
def rag_pipeline(question, qdrant_client, top_k=5):


    retrieved_context = retrieve_data(question, qdrant_client, top_k)
    preprocessed_context = process_context(retrieved_context)
    prompt = build_prompt(preprocessed_context, question)
    answer = generate_function(prompt)

    final_result = {
        "original_output": answer,
        "answer": answer.answer,
        "references": answer.references,
        "question": question,
        "retrieved_context_ids": retrieved_context["retrieved_context_ids"],
        "retrieved_context": retrieved_context["retrieved_context"],
        "similarity_scores": retrieved_context["similarity_scores"]
    }

    return final_result


def rag_pipeline_wrapper(question, top_k=5):
    qdrant_client = QdrantClient(url="http://qdrant:6333")

    result = rag_pipeline(question, qdrant_client, top_k)

    used_context = []
    dummy_vector = np.zeros(1024).tolist()

    for item in result.get("references", []):
        payload = qdrant_client.query_points(
            collection_name="Amazon-items-collection-01-hybrid-search",
            query=dummy_vector,
            using="amazon.titan-embed-text-v2",
            limit=1,
            with_payload=True,
            query_filter=Filter(
                must=[
                    FieldCondition(
                        key="parent_asin",
                        match=MatchValue(value=item.id)
                    )
                ]
            )
        ).points[0].payload
        image_url = payload.get("image")
        price = payload.get("price")
        if image_url:
            used_context.append({
                "image_url": image_url,
                "price": price,
                "description": item.description
            })

    return {
        "answer": result["answer"],
        "used_context": used_context
    }
