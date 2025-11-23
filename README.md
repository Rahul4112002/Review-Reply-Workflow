# Review Reply Workflow

AI-powered customer review analysis and response system using LangGraph. Automatically classifies sentiment, diagnoses issues, and generates personalized responses for both positive and negative reviews.

## Features

- 🎯 **Sentiment Analysis**: Automatically classifies reviews as positive or negative
- 🔍 **Issue Diagnosis**: For negative reviews, identifies issue type, tone, and urgency
- ✉️ **Smart Responses**: Generates contextual, empathetic responses based on sentiment and diagnosis
- 🔄 **LangGraph Workflow**: Uses state graph for intelligent routing and multi-stage processing

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd Review-Reply-Workflow
```

2. Create a virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file and add your Groq API key:
```
GROQ_API_KEY=your_api_key_here
```

## Usage

Run the script:
```bash
python main.py
```

The workflow will analyze the review and generate an appropriate response.

## How It Works

1. **Sentiment Detection**: Analyzes the review to determine if it's positive or negative
2. **Conditional Routing**: 
   - Positive reviews → Generate thank you message
   - Negative reviews → Run diagnosis first
3. **Issue Diagnosis** (negative reviews only): Categorizes by issue type (UX, Performance, Bug, Support), tone (angry, frustrated, disappointed, calm), and urgency level
4. **Response Generation**: Creates personalized responses based on the analysis

## Technologies

- **LangGraph**: State graph orchestration
- **LangChain**: LLM integration
- **Groq**: Fast LLM inference with Llama 3.3 70B
- **Pydantic**: Structured output validation

## License

MIT