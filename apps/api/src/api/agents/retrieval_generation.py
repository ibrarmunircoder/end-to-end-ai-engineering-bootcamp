from api.core.config import config
from langsmith import traceable, get_current_run_tree
import json
import boto3

bedrock_runtime = boto3.client(
    service_name="bedrock-runtime",
    region_name=config.AWS_REGION,
)

@traceable(
    # Give span a name so we don't rely on the function name
    name="embed_query",
    run_type="embedding",
    metadata={"ls_provider": "amazon_bedrock", "ls_model_name": "amazon.titan-embed-text-v1"}
)
def get_embedding(text, model="amazon.titan-embed-text-v1"):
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
        collection_name="Amazon-items-collection-00",
        query=embedding,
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

    prompt = f"""
You are a shopping assistant that can answer questions about the products in stock.

You will be given a question and a list of context.

Instructtions:
- You need to answer the question based on the provided context only.
- Never use word context and refer to it as the available products.

Context:
{preprocessed_context}

Question:
{question}
"""

    return prompt

@traceable(
    name="generate_answer",
    run_type="llm",
    metadata={"ls_provider": "amazon_bedrock", "ls_model_name": "us.anthropic.claude-sonnet-4-6"}
)
def generate_function(prompt):
    model = "us.anthropic.claude-sonnet-4-6"
    response = bedrock_runtime.converse(
        modelId=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "text": prompt
                    }
                ]
            }
        ]
    )
    content_blocks = response["output"]["message"]["content"]

    current_run = get_current_run_tree()
    if current_run is not None:
        usage = response["usage"] 
        current_run.metadata["usage_metadata"] = {
            "input_tokens": usage["inputTokens"],
            "output_tokens": usage["outputTokens"],
            "total_tokens": usage["totalTokens"]
        }

    return "".join(
        block["text"] for block in content_blocks if "text" in block
    )

@traceable(
    name="rag_pipeline"
)
def rag_pipeline(question, qdrant_client, top_k=5):


    retrieved_context = retrieve_data(question, qdrant_client, top_k)
    preprocessed_context = process_context(retrieved_context)
    prompt = build_prompt(preprocessed_context, question)
    answer = generate_function(prompt)

    final_result = {
        "answer": answer,
        "question": question,
        "retrieved_context_ids": retrieved_context["retrieved_context_ids"],
        "retrieved_context": retrieved_context["retrieved_context"],
        "similarity_scores": retrieved_context["similarity_scores"]
    }

    return final_result
