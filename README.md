***

# 💼 AI Mock Interviewer

An intelligent, interactive technical mock interview simulator built with Streamlit, LangChain, and Llama 3.1. 

This application uses a Retrieval-Augmented Generation (RAG) pipeline to conduct dynamic interviews for data and AI professionals. It evaluates candidate answers in real-time against a database of ideal responses, provides a score, and dynamically generates relevant follow-up questions to test the candidate's depth of knowledge.

## ✨ Features

* **Role-Specific Interviews:** Select from specialized roles including ML Engineer, Data Scientist, NLP Engineer, Computer Vision Engineer, and AI Engineer.
* **Dynamic RAG Pipeline:** Uses ChromaDB to retrieve standard industry questions and ideal answers based on the conversation context.
* **Dual-Agent AI Architecture:** * *Evaluator Agent:* Analyzes the user's answer against the reference material, provides constructive feedback, and assigns a score out of 10.
  * *Interviewer Agent:* Keeps the conversation flowing natively by acknowledging the answer and formulating the next technical question.
* **Customizable Sessions:** Users can set the desired number of questions per interview session.
* **Performance Tracking:** Calculates and displays a final average score at the end of the interview round.

## 🛠️ Tech Stack

* **Frontend UI:** [Streamlit](https://streamlit.io/)
* **LLM Orchestration:** [LangChain](https://www.langchain.com/)
* **Large Language Model (LLM):** Meta Llama 3.1 8B Instruct (via Hugging Face Inference API)
* **Embeddings:** Hugging Face `all-MiniLM-L6-v2`
* **Vector Database:** [ChromaDB](https://www.trychroma.com/)
* **Data Handling:** Pandas, Python `re` (Regex)

## 🚀 Getting Started

### Prerequisites
* Python 3.8+
* A Hugging Face account and API token.

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/HARSH-GOHIL-git/ai-mock-interviewer.git
   cd ai-mock-interviewer
   ```

2. **Create a virtual environment (Recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: Ensure your `requirements.txt` includes `streamlit`, `langchain-community`, `langchain-huggingface`, `chromadb`, `pandas`, `python-dotenv`, and `sentence-transformers`)*

4. **Set up Environment Variables:**
   Create a `.env` file in the root directory and add your Hugging Face API key:
   ```env
   HUGGINGFACEHUB_API_TOKEN=your_api_key_here
   ```

### Running the Application

1. **Ingest the Data:**
   First, process your interview questions CSV and populate the local Chroma vector database.
   ```bash
   python ingest.py
   ```
   *You should see a success message indicating the vector database was saved in the `chroma_db` folder.*

2. **Start the Streamlit App:**
   ```bash
   streamlit run app.py
   ```

3. **Interview Time!** Open the local URL provided by Streamlit in your browser, select your target role, choose how many questions you want to tackle, and start answering.

## 📁 Project Structure

```text
├── app.py                   # Main Streamlit application and chat UI logic
├── ingest.py                # Script to convert CSV data into vector embeddings
├── data/
│   └── interview_questions.csv  # Dataset of questions, roles, and ideal answers
├── chroma_db/               # Generated local vector database (created via ingest.py)
├── .env                     # Environment variables (API keys)
└── README.md                # Project documentation
```

## 🧠 How It Works (The Architecture)

1. **Initialization:** The app loads the open-source embedding model and connects to the local ChromaDB. It then initializes the Llama 3.1 model via the Hugging Face Endpoint.
2. **Retrieval:** When a user types an answer, the app combines it with the selected role and searches ChromaDB for the two most relevant Q&A pairs to use as context.
3. **Evaluation:** The `eval_chain` compares the user's input to the retrieved ideal answers, outputting a strict hidden format (Score/10 and Feedback). Python Regex extracts this score to update the session total.
4. **Generation:** The `chat_chain` acts as the interviewer, taking the same context and user input to formulate a natural, conversational follow-up question.

## 👨‍💻 Author
**Harsh Gohil** * [LinkedIn](https://www.linkedin.com/in/harsh-gohil-02723a22a) | [GitHub](https://github.com/HARSH-GOHIL-git)

***