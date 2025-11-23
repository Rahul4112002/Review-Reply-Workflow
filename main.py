from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from typing import TypedDict, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables
load_dotenv()

# Initialize Groq model
model = ChatGroq(
    model='llama-3.3-70b-versatile',
    temperature=0.7
)

# Define structured output schemas
class SentimentSchema(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description='Sentiment of the review'
    )
    
class DiagnosisSchema(BaseModel):
    issue_type: Literal["UX", "Performance", "Bug", "Support", "Other"] = Field(
        description='The category of issue mentioned in the review'
    )
    tone: Literal["angry", "frustrated", "disappointed", "calm"] = Field(
        description='The emotional tone expressed by the user'
    )
    urgency: Literal["low", "medium", "high"] = Field(
        description='How urgent or critical the issue appears to be'
    )
    
# Create structured models
structured_model = model.with_structured_output(SentimentSchema)
structured_model2 = model.with_structured_output(DiagnosisSchema)

# State definition
class ReviewState(TypedDict):
    review: str
    sentiment: Literal["positive", "negative"]
    diagnosis: dict
    response: str
    
# Node functions
def find_sentiment(state: ReviewState):
    """Analyzes sentiment of the review"""
    prompt = f'For the following review find out the sentiment \n {state["review"]}'
    sentiment = structured_model.invoke(prompt).sentiment
    return {'sentiment': sentiment}

def check_sentiment(state: ReviewState) -> Literal["positive_response", "run_diagnosis"]:
    """Conditional routing based on sentiment"""
    if state['sentiment'] == 'positive':
        return 'positive_response'
    else:
        return 'run_diagnosis'
    

def positive_response(state: ReviewState):
    """Generates thank you message for positive reviews"""
    prompt = f"""Write a warm thank-you message in response to this review:
    \n\n\"{state['review']}\"\n
Also, kindly ask the user to leave feedback on our website."""
    response = model.invoke(prompt).content
    return {'response': response}

def run_diagnosis(state: ReviewState):
    """Diagnoses negative reviews for issue categorization"""
    prompt = f"""Diagnose this negative review:\n\n{state['review']}\n
Return issue_type, tone, and urgency."""
    response = structured_model2.invoke(prompt)
    return {'diagnosis': response.model_dump()}

def negative_response(state: ReviewState):
    """Generates empathetic resolution message based on diagnosis"""
    diagnosis = state['diagnosis']
    
    prompt = f"""You are a support assistant.
The user had a '{diagnosis['issue_type']}' issue, sounded '{diagnosis['tone']}', 
and marked urgency as '{diagnosis['urgency']}'.
Write an empathetic, helpful resolution message."""

    response = model.invoke(prompt).content
    return {'response': response}

# Build graph
graph = StateGraph(ReviewState)

graph.add_node('find_sentiment', find_sentiment)
graph.add_node('positive_response', positive_response)
graph.add_node('run_diagnosis', run_diagnosis)
graph.add_node('negative_response', negative_response)

# Routing
graph.add_edge(START, 'find_sentiment')

# Conditional branching
graph.add_conditional_edges('find_sentiment', check_sentiment)

# Positive path
graph.add_edge('positive_response', END)

# Negative path (2-stage)
graph.add_edge('run_diagnosis', 'negative_response')
graph.add_edge('negative_response', END)

workflow = graph.compile()

initial_state = {
    'review': "Amazing app! The interface is intuitive and everything works smoothly."
}

result = workflow.invoke(initial_state)

# Display formatted output
print("=" * 60)
print("REVIEW ANALYSIS RESULTS")
print("=" * 60)
print(f"\n📝 REVIEW:\n{result['review']}")
print(f"\n💭 SENTIMENT: {result['sentiment'].upper()}")

if result.get('diagnosis'):
    print(f"\n🔍 DIAGNOSIS:")
    print(f"  • Issue Type: {result['diagnosis']['issue_type']}")
    print(f"  • Tone: {result['diagnosis']['tone']}")
    print(f"  • Urgency: {result['diagnosis']['urgency']}")

print(f"\n✉️ RESPONSE:\n{result['response']}")
print("\n" + "=" * 60)
