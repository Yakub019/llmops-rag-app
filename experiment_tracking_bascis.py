import mlflow
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

# set the tracking server
mlflow.set_tracking_uri("http://127.0.0.1:5001")

#set the experinment name
mlflow.set_experiment("RAG-APP")

with mlflow.start_run(run_name="RAG-APP") as run:
    mlflow.log_param("chunk_size", 300)
    mlflow.log_param("chunk_overlap", 30)
    mlflow.log_param("output_dims", 1024)

    mlflow.log_metric("recall", 0.89)
    mlflow.log_metric("faithfulness", 0.91)
    mlflow.log_metric("answer_correctness", 0.7)

    mlflow.log_artifact(local_path=(ROOT_DIR / "src" / "app" / "rag_workflow.py"),artifact_path="code")

    mlflow.log_artifact(local_path=(ROOT_DIR / "data" / "evaluation" / "eval_dataset"/ "evaluation_dataset_final.json"),artifact_path="data")
