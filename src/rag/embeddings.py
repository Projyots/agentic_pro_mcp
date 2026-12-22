"""
Azure OpenAI embeddings wrapper for LangChain.
"""
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from langchain_openai import AzureOpenAIEmbeddings

from src.config import get_settings


def get_embeddings() -> AzureOpenAIEmbeddings:
    s = get_settings()
    if s.azure_openai_api_key:
        return AzureOpenAIEmbeddings(
            azure_endpoint=s.azure_openai_endpoint,
            azure_deployment=s.azure_openai_embedding_deployment,
            api_key=s.azure_openai_api_key,
            api_version=s.azure_openai_api_version,
            chunk_size=16,
        )
    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
    )
    return AzureOpenAIEmbeddings(
        azure_endpoint=s.azure_openai_endpoint,
        azure_deployment=s.azure_openai_embedding_deployment,
        azure_ad_token_provider=token_provider,
        api_version=s.azure_openai_api_version,
        chunk_size=16,
    )
