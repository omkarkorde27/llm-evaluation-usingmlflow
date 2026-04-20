import os
import openai
import mlflow
import pandas as pd
from mlflow.genai.scorers import Correctness, Completeness, Fluency
import dagshub
from dotenv import load_dotenv

load_dotenv()

dagshub.init(repo_owner='omkarkorde27', repo_name='my-first-repo', mlflow=True)
mlflow.set_tracking_uri("https://dagshub.com/omkarkorde27/my-first-repo.mlflow")

client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 1. Define ground truth
eval_data = [
    {
        "inputs": {"question": "What is MLflow?"},
        "expectations": {"expected_response": "MLflow is an open-source platform for managing the end-to-end machine learning (ML) "
            "lifecycle. It was developed by Databricks, a company that specializes in big data and "
            "machine learning solutions. MLflow is designed to address the challenges that data "
            "scientists and machine learning engineers face when developing, training, and deploying "
            "machine learning models."},
    },
    {
        "inputs": {"question": "What is Spark?"},
        "expectations": {"expected_response": "Apache Spark is an open-source, distributed computing system designed for big data "
            "processing and analytics. It was developed in response to limitations of the Hadoop "
            "MapReduce computing model, offering improvements in speed and ease of use. Spark "
            "provides libraries for various tasks such as data ingestion, processing, and analysis "
            "through its components like Spark SQL for structured data, Spark Streaming for "
            "real-time data processing, and MLlib for machine learning tasks"},
    },
]

system_prompt = "Answer the following question in 2 sentences"

# 2. Define predict function — mlflow.genai.evaluate calls this with the inputs dict from each row
def predict_fn(question):
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
    )
    return response.choices[0].message.content


mlflow.set_experiment("LLM Evaluation")
with mlflow.start_run() as run:
    # Log the model for tracking/reproducibility
    mlflow.openai.log_model(
        model="gpt-4",
        task=openai.chat.completions,
        artifact_path="model",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "{question}"},
        ]
    )

    # 3. Run the evaluation
    results = mlflow.genai.evaluate(
        data=eval_data,
        predict_fn=predict_fn,
        scorers=[
            Correctness(),
            Completeness(),
            Fluency(),
            # For custom criteria: Guidelines(name="is_english", guidelines="The answer must be in English")
        ],
    )
    print(f"See aggregated evaluation results below: \n{results.metrics}")

    # 4. Save per-row results to CSV
    if results.tables:
        eval_table = results.tables[next(iter(results.tables))]
        df = pd.DataFrame(eval_table)
        df.to_csv("eval.csv", index=False)
        print(f"See evaluation table below: \n{eval_table}")
    else:
        print(f"Available table keys: {list(results.tables.keys())}")
