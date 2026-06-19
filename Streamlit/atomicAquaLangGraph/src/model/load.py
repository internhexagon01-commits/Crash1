from langchain_aws import ChatBedrock
import os
import boto3
from botocore.config import Config as BotocoreConfig

_BEDROCK_CONFIG = BotocoreConfig(
    read_timeout=60,
    connect_timeout=10,
    retries={"max_attempts": 2},
)

def load_model() -> ChatBedrock:
    """
    Get Bedrock model client with optimized settings.
    Uses IAM authentication via AWS credentials.
    
    Reads BEDROCK_MODEL_ID from environment variable.
    Default: us.anthropic.claude-sonnet-4-6
    """
    model_id = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-6")
    
    print(f"[MODEL] Loading Bedrock model: {model_id}")
    
    # Try to get credentials from Streamlit secrets first (for cloud deployment)
    try:
        import streamlit as st
        if ("AWS_ACCESS_KEY_ID" in st.secrets and 
            st.secrets["AWS_ACCESS_KEY_ID"] != "your-access-key-here" and
            len(st.secrets["AWS_ACCESS_KEY_ID"]) > 10):
            
            print("[MODEL] Using Streamlit secrets for AWS credentials")
            session = boto3.Session(
                aws_access_key_id=st.secrets["AWS_ACCESS_KEY_ID"],
                aws_secret_access_key=st.secrets["AWS_SECRET_ACCESS_KEY"],
                region_name="us-east-1"
            )
            client = session.client("bedrock-runtime", config=_BEDROCK_CONFIG)
            
            return ChatBedrock(
                model_id=model_id,
                client=client,
                model_kwargs={"temperature": 0.0, "max_tokens": 2000},
                streaming=True,
            )
    except (FileNotFoundError, KeyError, ImportError, AttributeError):
        pass
    
    # Fall back to default AWS credentials
    print("[MODEL] Using default AWS credentials (from aws configure or environment)")
    
    bedrock_client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        config=_BEDROCK_CONFIG,
    )
    
    return ChatBedrock(
        model_id=model_id,
        client=bedrock_client,
        model_kwargs={"temperature": 0.0, "max_tokens": 2000},
        streaming=True,
    )