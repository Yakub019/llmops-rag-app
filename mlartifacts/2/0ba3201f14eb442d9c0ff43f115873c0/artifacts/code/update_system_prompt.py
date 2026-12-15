from langfuse import get_client
from dotenv import load_dotenv
load_dotenv()

langfuse=get_client()

langfuse.update_prompt(
    name="RAG System Prompt",
    version=None,
    new_labels=["staging"]
    )