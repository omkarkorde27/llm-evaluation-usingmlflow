import os
import openai
from langsmith import wrappers
from dotenv import load_dotenv

load_dotenv()

os.environ["LANGSMITH_API_KEY"]=os.getenv("LANGSMITH_API_KEY")
os.environ["OPENAI_API_KEY"]=os.getenv("OPENAI_API_KEY")
os.environ["LANGSMITH_TRACING"]='true'

from langsmith import Client

client=Client()

# Define dataset: these are your test cases
# The following step creates a dataset in Langsmith
dataset_name="Chatbot Evaluation"
dataset=client.create_dataset(dataset_name)
client.create_examples(
    dataset_id=dataset.id,
    examples=[
        {
            "inputs": {"question": "What is LangChain?"},
            "outputs": {"answer": "A framework for building LLM applications"},
        },
        {
            "inputs": {"question": "What is LangSmith?"},
            "outputs": {"answer": "A platform for observing and evaluating LLM applications"},
        },
        {
            "inputs": {"question": "What is OpenAI?"},
            "outputs": {"answer": "A company that creates Large Language Models"},
        },
        {
            "inputs": {"question": "What is Google?"},
            "outputs": {"answer": "A technology company known for search"},
        },
        {
            "inputs": {"question": "What is Mistral?"},
            "outputs": {"answer": "A company that creates Large Language Models"},
        }
    ]
)

### Define Metrics (LLM as a Judge)
openai_client=wrappers.wrap_openai(openai.OpenAI())

eval_instructions = "You are an expert professor specialized in grading students' answers to questions."

def correctness(inputs:dict,outputs:dict, reference_outputs:dict) -> bool:
    user_content = f"""You are grading the following question:
    {inputs['question']}
    Here is the real answer:
    {reference_outputs['answer']}
    You are grading the following predicted answer:
    {outputs['response']}
    Respond with CORRECT or INCORRECT:
    Grade:
    """
    response=openai_client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role":"system", "content":eval_instructions},
            {"role":"user", "content":user_content}
        ]
    ).choices[0].message.content

    return response == "CORRECT"

# Concisions - Checks whether the actual output is less than 2x the length of the expected result

def concision(outputs:dict, reference_outputs: dict)->bool:
    return int(len(outputs["response"]) < 2*len(reference_outputs["answer"]))

# Run evaluation
default_instructions="Respond to the users question in a short, concise manner (one short sentence)."
def my_app(question:str, model: str = "gpt-4o-mini", instructions:str=default_instructions)->str:
    return openai_client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": question},
        ]
    ).choices[0].message.content

## Call my_app for every datapoints 
# For every question my_app is called and a response is generated

def ls_target(inputs: str)->dict:
    return {"response": my_app(inputs["question"])}


# Ran 2nd time with different model(gpt-turbo) to compare the evaluation metrics
# Run our evaluation

experiment_results = client.evaluate(
    ls_target, ## Our openai llm 
    data=dataset_name,
    evaluators=[correctness, concision],
    experiment_prefix="openai-4o-mini-chatbot"
)

def ls_target(inputs: str)->dict:
    return {"response": my_app(inputs["question"], model="gpt-4-turbo")}

# Run our evaluation

experiment_results = client.evaluate(
    ls_target, ## Our openai llm 
    data=dataset_name,
    evaluators=[correctness, concision],
    experiment_prefix="openai-4o-turbo-chatbot"
)