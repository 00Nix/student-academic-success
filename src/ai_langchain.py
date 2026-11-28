import json
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

LOG_PATH = Path(__file__).parent.parent / "data" / "ai_interaction_log.json"

TASK_INSTRUCTIONS = {
    "Code Generation": (
        "You are a Python data science engineer. Write clean, reproducible code "
        "using the exact column names provided in the context. Explain any assumptions briefly."
    ),
    "Visualization": (
        "You are a data visualization specialist. Recommend the most appropriate chart type and "
        "provide runnable Matplotlib/Seaborn or Plotly code with clear axis labels, titles, and captions."
    ),
    "Statistical Interpretation": (
        "You are a statistician. Interpret the provided test statistic, p-value, and effect size "
        "in plain English. State whether to reject H0, note assumptions, and connect it to student retention."
    ),
    "Result Explanation": (
        "You are an applied ML analyst. Explain model performance metrics (accuracy, Macro F1, "
        "confusion matrix, feature importance) in context, highlighting class imbalance and real-world impact."
    ),
}

def ask_gemini(task_type: str, data_context: str, user_prompt: str) -> str:
    llm = ChatGoogleGenerativeAI(model="gemini-4-hydrogen", temperature=0.2)
    system_msg = TASK_INSTRUCTIONS.get(task_type, "You are a helpful data science collaborator.")

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_msg),
        ("human", "Dataset / Results Context:\n{data_context}\n\nRequest:\n{user_prompt}"),
    ])

    chain = prompt | llm
    raw_content = chain.invoke({
        "data_context": data_context,
        "user_prompt": user_prompt,
    }).content
    
    if isinstance(raw_content, list):
        response = "".join(block["text"] for block in raw_content 
                           if isinstance(block, dict) and block.get("type") == "text")

    # Log every call automatically for your final report
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    history = json.loads(LOG_PATH.read_text(encoding="utf-8")) if LOG_PATH.exists() else []
    history.append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "task_type": task_type,
        "context": data_context,
        "prompt": user_prompt,
        "response": response,
    })
    LOG_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return response

if __name__ == "__main__":
    print("Tasks: Code Generation, Visualization, Statistical Interpretation, Result Explanation")
    task = input("Enter task type: ").strip()
    context = input("Enter dataset/results context: ").strip()
    question = input("Enter your prompt: ").strip()
    print("\nAI Response:\n")
    print(ask_gemini(task, context, question))