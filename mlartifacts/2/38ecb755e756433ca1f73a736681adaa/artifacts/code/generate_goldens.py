import os
from deepeval.synthesizer.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig,FiltrationConfig,ContextConstructionConfig
from deepeval.synthesizer.types import Evolution

from pathlib import Path
from dotenv import load_dotenv

from config.config import params_config
app_params = params_config.golden_dataset

ROOT_PATH = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_PATH / ".env")

from deepeval.models import OpenAIModel


class GroqOpenAIModel(OpenAIModel):
    def supports_structured_outputs(self):
        return False

    def supports_json_mode(self):
        return True


groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise RuntimeError("GROQ_API_KEY is missing from .env.")

def create_llm(model: str) -> GroqOpenAIModel:
    return GroqOpenAIModel(
        model=model,
        api_key=groq_api_key,
        base_url="https://api.groq.com/openai/v1",
        temperature=0.1,
        generation_kwargs={"max_tokens": 3072, "reasoning_effort": "low"},
    )


llm = create_llm(app_params.dataset_model)

from typing import List
from deepeval.models import DeepEvalBaseEmbeddingModel
from langchain_huggingface import HuggingFaceEmbeddings


class LocalHuggingFaceEmbedder(DeepEvalBaseEmbeddingModel):

    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    def load_model(self):
        return self.embeddings

    def embed_text(self, text: str) -> List[float]:
        return self.embeddings.embed_query(text)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return self.embeddings.embed_documents(texts)

    async def a_embed_text(self, text: str) -> List[float]:
        return self.embed_text(text)

    async def a_embed_texts(
        self, texts: List[str]
    ) -> List[List[float]]:
        return self.embed_texts(texts)

    def get_model_name(self):
        return "sentence-transformers/all-MiniLM-L6-v2"


#=========== Define Path ==================#

def genrate_goldens_dataset():

    GOLDENS_DIR = ROOT_PATH/"data"/"evaluation"/"goldens"
    DOCS_PATH = ROOT_PATH/"data"/"processed"
    GOLDENS_DIR.mkdir(exist_ok=True, parents=True)

    def get_docs_path(directory_path: Path | str) -> list[str]:
        directory_path = Path(directory_path)
        if not directory_path.exists() or not directory_path.is_dir():
            return []
        return [path.as_posix() for path in directory_path.glob("*.txt")]
            


    filteration_config = FiltrationConfig(
        synthetic_input_quality_threshold=app_params.filtration_config.filtration_threshold,
        max_quality_retries=app_params.filtration_config.max_quality_retries,
        critic_model=create_llm(app_params.filtration_config.filtration_critic_model),
    )
    evaluation_config = EvolutionConfig(
        num_evolutions=app_params.evolution_config.num_evolutions,
        evolutions={
            Evolution[name.upper()]: weight
            for name, weight in app_params.evolution_config.evolutions.items()
        }
    )

    local_embedder = LocalHuggingFaceEmbedder()

    context_config = ContextConstructionConfig(
        critic_model=create_llm(app_params.context_construction_config.context_critic_model),
        embedder=local_embedder,
        max_contexts_per_document=app_params.context_construction_config.max_contexts_per_document,
        context_quality_threshold=app_params.context_construction_config.context_threshold,
        max_retries=app_params.context_construction_config.max_context_retries,
        chunk_size=app_params.context_construction_config.context_chunk_size,
        chunk_overlap=app_params.context_construction_config.context_chunk_overlap,
    )

    #========== synthesizer ===========#
    synthesizer = Synthesizer(
        model=llm,
        async_mode=True,
        max_concurrent=1,
        filtration_config=filteration_config,
        evolution_config=evaluation_config
    )

    goldens = synthesizer.generate_goldens_from_docs(
        document_paths=get_docs_path(DOCS_PATH),
        max_goldens_per_context=app_params.max_goldens_per_context,
        context_construction_config=context_config
    )
    synthesizer.save_as(
        file_type="json",
        directory=GOLDENS_DIR.as_posix(),
        file_name=app_params.golden_dataset_filename
    )



if __name__ == "__main__":
    genrate_goldens_dataset()