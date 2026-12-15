from deepeval.dataset.dataset import EvaluationDataset
from deepeval.test_case.llm_test_case import LLMTestCase
from logging import INFO, Formatter, StreamHandler, getLogger
from time import sleep

# Create a named logger and send its messages to the terminal.
logger = getLogger(name="Dataset Logger")
handler = StreamHandler()
logger.addHandler(handler)
logger.setLevel(INFO)

# Format each log message with its timestamp, name, severity, and text.
formatter = Formatter(
    fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
handler.setFormatter(fmt=formatter)

# Load environment variables, such as API keys, from the .env file.
from dotenv import load_dotenv
load_dotenv()

# Read dataset filenames and other settings from the validated config.
from src.config.config import params_config
app_params = params_config.evaluation_dataset
golden_params = params_config.golden_dataset
expected_test_cases = params_config.evaluation.expected_test_cases

# Import the RAG workflow used to answer each golden input.
from src.app.rag_workflow import workflow

# Resolve input and output paths relative to the repository root.
from pathlib import Path
def generate_evaluation_dataset():

    ROOT_DIR = Path(__file__).resolve().parents[2]
    EVALUATION_DIR = ROOT_DIR/"data"/"evaluation"
    GOLDENS_PATH = EVALUATION_DIR/"goldens"/f"{golden_params.golden_dataset_filename}.json"
    EVALUATION_DATA_DIR = EVALUATION_DIR/"eval_dataset"
    # Create the output folder, including missing parent folders.
    EVALUATION_DATA_DIR.mkdir(exist_ok=True,parents=True)


    # Load the source golden examples and prepare an empty evaluation dataset.
    goldens_dataset = EvaluationDataset()
    goldens_dataset.add_goldens_from_json_file(file_path=str(GOLDENS_PATH))
    if len(goldens_dataset.goldens) < expected_test_cases:
        raise ValueError(
            f"Expected at least {expected_test_cases} goldens, "
            f"but found {len(goldens_dataset.goldens)} in {GOLDENS_PATH}."
        )
    evaluation_dataset = EvaluationDataset()

    # Generate only the number of cases configured for evaluation.
    for golden in goldens_dataset.goldens[:expected_test_cases]:
        # Use this golden's input as the RAG query, then allow a short pause.
        final_state = workflow.invoke({"query":golden.input})
        sleep(3)

        # Keep the query, generated answer, expected answer, and retrieved text.
        test_case = LLMTestCase(
            input=golden.input,
            actual_output=final_state.get("response"),
            expected_output = golden.expected_output,
            retrieval_context=[doc.page_content for doc in final_state.get("retrieved_docs")]
        )
        evaluation_dataset.add_test_case(test_case=test_case)

    # Save the collected evaluation test cases as a JSON file.
    evaluation_dataset.save_as(
        file_type="json",
        directory=EVALUATION_DATA_DIR,
        file_name=app_params.evaluation_dataset_filename,
        include_test_cases=True
    )

if __name__ == "__main__":
    generate_evaluation_dataset()
