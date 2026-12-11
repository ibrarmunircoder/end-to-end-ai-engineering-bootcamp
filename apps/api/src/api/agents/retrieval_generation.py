from qdrant_client import QdrantClient
from api.core.config import config
import json
import boto3

bedrock_runtime = boto3.client(
    service_name="bedrock-runtime",
    region_name=config.AWS_REGION,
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
    return embedding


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

def process_context(context):
    formatted_context = ""

    for id, chunk, rating in zip(context["retrieved_context_ids"], context["retrieved_context"], context["retrieved_context_ratings"]):
        formatted_context += f"- ID: {id}, rating: {rating}, description: {chunk}\n"
    return formatted_context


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


def generate_function(prompt):
    response = bedrock_runtime.converse(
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
        ]
    )
    content_blocks = response["output"]["message"]["content"]
    return "".join(
        block["text"] for block in content_blocks if "text" in block
    )


def rag_pipeline(query, top_k=5):

    qdrant_client = QdrantClient(url="http://qdrant:6333")

    retrieved_context = retrieve_data(query, qdrant_client, top_k)
    preprocessed_context = process_context(retrieved_context)
    prompt = build_prompt(preprocessed_context, query)
    answer = generate_function(prompt)
    return answer
