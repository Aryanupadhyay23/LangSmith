import os
import operator
from typing import TypedDict, Annotated, List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langsmith import traceable
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

# Setup
load_dotenv()

os.environ['LANGCHAIN_PROJECT'] = 'LangGraph Essay Checker'

model = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

# Structured schema
class EvaluationSchema(BaseModel):
    feedback: str = Field(description="Detailed feedback for the essay")
    score: float = Field(description="Score out of 10", ge=0, le=10)

structured_model = model.with_structured_output(EvaluationSchema)

# Sample essay 
essay2 = """India and AI Time

Now world change very fast because new tech call Artificial Intel… something (AI). India also want become big in this AI thing. If work hard, India can go top. But if no careful, India go back.

India have many good. We have smart student, many engine-ear, and good IT peoples. Big company like TCS, Infosys, Wipro already use AI. Government also do program “AI for All”. It want AI in farm, doctor place, school and transport.

In farm, AI help farmer know when to put seed, when rain come, how stop bug. In health, AI help doctor see sick early. In school, AI help student learn good. Government office use AI to find bad people and work fast.

But problem come also. First is many villager no have phone or internet. So AI not help them. Second, many people lose job because AI and machine do work. Poor people get more bad.

One more big problem is privacy. AI need big big data. Who take care? India still make data rule. If no strong rule, AI do bad.

India must all people together – govern, school, company and normal people. We teach AI and make sure AI not bad. Also talk to other country and learn from them.

If India use AI good way, we become strong, help poor and make better life. But if only rich use AI, and poor no get, then big bad thing happen.

So, in short, AI time in India have many hope and many danger. We must go right road. AI must help all people, not only some. Then India grow big and world say "good job India".
"""

# LangGraph state 
class UPSCState(TypedDict, total=False):
    essay: str
    language_feedback: str
    analysis_feedback: str
    clarity_feedback: str
    overall_feedback: str
    individual_scores: Annotated[List[float], operator.add]
    avg_score: float

# Nodes 

@traceable(name="evaluate_language_fn")
def evaluate_language(state: UPSCState):
    prompt = (
        "Evaluate the language quality of the following essay and provide feedback "
        "and assign a score out of 10.\n\n" + state["essay"]
    )

    out = structured_model.invoke(prompt)

    return {
        "language_feedback": out.feedback,
        "individual_scores": [out.score]
    }


@traceable(name="evaluate_analysis_fn")
def evaluate_analysis(state: UPSCState):
    prompt = (
        "Evaluate the depth of analysis of the following essay and provide feedback "
        "and assign a score out of 10.\n\n" + state["essay"]
    )

    out = structured_model.invoke(prompt)

    return {
        "analysis_feedback": out.feedback,
        "individual_scores": [out.score]
    }


@traceable(name="evaluate_thought_fn")
def evaluate_thought(state: UPSCState):
    prompt = (
        "Evaluate the clarity of thought of the following essay and provide feedback "
        "and assign a score out of 10.\n\n" + state["essay"]
    )

    out = structured_model.invoke(prompt)

    return {
        "clarity_feedback": out.feedback,
        "individual_scores": [out.score]
    }


@traceable(name="final_evaluation_fn")
def final_evaluation(state: UPSCState):

    prompt = f"""
Based on the following feedback, create summarized overall feedback.

Language feedback:
{state.get('language_feedback','')}

Analysis feedback:
{state.get('analysis_feedback','')}

Clarity feedback:
{state.get('clarity_feedback','')}
"""

    overall = model.invoke(prompt).content

    scores = state.get("individual_scores", [])

    avg = sum(scores) / len(scores) if scores else 0.0

    return {
        "overall_feedback": overall,
        "avg_score": avg
    }

# Graph 

graph = StateGraph(UPSCState)

graph.add_node("evaluate_language", evaluate_language)
graph.add_node("evaluate_analysis", evaluate_analysis)
graph.add_node("evaluate_thought", evaluate_thought)
graph.add_node("final_evaluation", final_evaluation)

graph.add_edge(START, "evaluate_language")
graph.add_edge(START, "evaluate_analysis")
graph.add_edge(START, "evaluate_thought")

graph.add_edge("evaluate_language", "final_evaluation")
graph.add_edge("evaluate_analysis", "final_evaluation")
graph.add_edge("evaluate_thought", "final_evaluation")

graph.add_edge("final_evaluation", END)

workflow = graph.compile()

# Run

if __name__ == "__main__":

    result = workflow.invoke(
        {"essay": essay2},
        config={
            "run_name": "evaluate_upsc_essay",
            "tags": ["essay", "langgraph", "evaluation"],
            "metadata": {
                "essay_length": len(essay2),
                "model": "llama-3.1-8b-instant",
                "dimensions": [
                    "language",
                    "analysis",
                    "clarity"
                ],
            },
        },
    )

    print("\n=== Evaluation Results ===")

    print("\nLanguage Feedback:")
    print(result.get("language_feedback", ""))

    print("\nAnalysis Feedback:")
    print(result.get("analysis_feedback", ""))

    print("\nClarity Feedback:")
    print(result.get("clarity_feedback", ""))

    print("\nOverall Feedback:")
    print(result.get("overall_feedback", ""))

    print("\nIndividual Scores:")
    print(result.get("individual_scores", []))

    print("\nAverage Score:")
    print(result.get("avg_score", 0.0))