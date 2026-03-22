"""PROVIDER 환경변수에 따라 LLM/임베딩 구현체를 반환하는 팩토리 모듈.

PROVIDER=local (기본): vLLM + HuggingFace
PROVIDER=aws       : AWS Bedrock (Claude + Titan Embeddings)
"""
import os
from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("PROVIDER", "local")


def get_llm():
    if PROVIDER == "aws":
        from langchain_aws import ChatBedrock
        return ChatBedrock(
            model_id=os.getenv("AWS_BEDROCK_MODEL", "anthropic.claude-3-5-sonnet-20241022-v2:0"),
            region_name=os.getenv("AWS_REGION", "ap-northeast-2"),
        )
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            base_url=os.getenv("VLLM_BASE_URL"),
            api_key="none",
            model=os.getenv("VLLM_MODEL", ""),
        )


def get_embeddings():
    if PROVIDER == "aws":
        from langchain_aws import BedrockEmbeddings
        return BedrockEmbeddings(
            model_id=os.getenv("AWS_BEDROCK_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"),
            region_name=os.getenv("AWS_REGION", "ap-northeast-2"),
        )
    else:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name=os.getenv("HF_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        )
