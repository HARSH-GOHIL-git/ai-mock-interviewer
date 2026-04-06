import streamlit as st
import os
import re
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate

# Load API Key from .env
load_dotenv()

# --- 1. INITIALIZE MODELS & DATABASE ---
@st.cache_resource 
def load_rag_pipeline():
    # Load the same free local embeddings you used in ingest.py
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
    
    # Initialize Llama 3.1 via Hugging Face Inference API
    llm = HuggingFaceEndpoint(
        repo_id="meta-llama/Llama-3.1-8B-Instruct",
        task="conversational",
        max_new_tokens=512,
        temperature=0.7,
    )
    model = ChatHuggingFace(llm=llm)
    return vectordb, model

vectordb, model = load_rag_pipeline()

# --- 2. STREAMLIT UI SETUP ---
st.set_page_config(page_title="AI Mock Interviewer", page_icon="💼")
st.title("💼 AI Mock Interviewer")
st.markdown("Select a role and start your technical interview!")

# Sidebar for Settings
with st.sidebar:
    st.header("Interview Settings")
    role = st.selectbox("Select Role:", ["ML Engineer", "Data Scientist", "NLP Engineer", "Computer Vision Engineer", "AI Engineer"])
    max_questions = st.number_input("Number of Questions", min_value=1, max_value=10, value=3)
    max_questions += 1
    
    if st.button("Reset Interview"):
        # Hard clear all session state keys to force a true restart
        for key in st.session_state.keys():
            del st.session_state[key]
        st.rerun()

# --- 3. SESSION STATE (MEMORY) ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": f"Hello! I will be conducting your {role} interview today. We will go through {max_questions} questions. Are you ready?"}
    ]
    st.session_state.evaluations = []
    st.session_state.question_count = 0
    st.session_state.total_score = 0
    st.session_state.interview_over = False

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- 4. CHAT LOGIC & RAG ---
# Disable input if the interview is over
if user_input := st.chat_input("Type your answer here...", disabled=st.session_state.interview_over):
    
    # 1. Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. Retrieve relevant questions from ChromaDB
    retriever = vectordb.as_retriever(search_kwargs={"k": 2, "filter": {"role": role}})
    docs = retriever.invoke(user_input + " " + role)
    context = "\n".join([doc.page_content for doc in docs])

    # --- THE EVALUATOR CHAIN ---
    evaluator_template = """
    <|begin_of_text|><|start_header_id|>system<|end_header_id|>
    You are an expert Technical Recruiter evaluating a candidate's answer.
    
    Reference Material (Ideal Answers):
    {context}
    <|eot_id|><|start_header_id|>user<|end_header_id|>
    Candidate's Answer:
    "{user_input}"
    
    Compare the candidate's answer to the reference material.
    Provide a score out of 10 and a one-sentence piece of feedback on what was good or missing.
    
    You MUST output strictly in this exact format:
    SCORE: [Number]/10
    FEEDBACK: [Your feedback sentence]<|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """
    
    evaluator_prompt = PromptTemplate(
        input_variables=["context", "user_input"],
        template=evaluator_template
    )
    
    eval_chain = evaluator_prompt | model

    # --- THE INTERVIEWER CHAIN ---
    interviewer_template = """
    <|begin_of_text|><|start_header_id|>system<|end_header_id|>
    You are a strict but fair Senior Technical Interviewer hiring for a {role} position.
    
    Here are some standard interview questions and ideal answers from our company database to draw inspiration from:
    {context}
    <|eot_id|><|start_header_id|>user<|end_header_id|>
    The candidate just said: "{user_input}"
    
    Your task:
    1. Acknowledge their answer briefly.
    2. Ask ONE technical question relevant to the {role} role. You can use the provided database context or come up with your own.
    3. Do NOT provide the answer to the question.
    4. Keep your response conversational and professional, and ONLY output what the interviewer says next.<|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """
    
    interviewer_prompt = PromptTemplate(
        input_variables=["role", "context", "user_input"],
        template=interviewer_template
    )
    
    chat_chain = interviewer_prompt | model

    # --- EXECUTE BOTH CHAINS ---
    with st.chat_message("assistant"):
        with st.spinner("Evaluating answer and formulating next question..."):
            
            # 1. Get the evaluation
            eval_response = eval_chain.invoke({"context": context, "user_input": user_input})
            st.session_state.evaluations.append(eval_response.content)
            
            # Extract the score using Regex (looks for a number right after "SCORE:")
            match = re.search(r"SCORE:\s*(\d+)", eval_response.content, re.IGNORECASE)
            if match:
                st.session_state.total_score += int(match.group(1))

            # Increment the question counter
            st.session_state.question_count += 1

            # 2. Check if we've reached the end of the interview
            if st.session_state.question_count >= max_questions:
                st.session_state.interview_over = True
                
                # Calculate final score
                avg_score = st.session_state.total_score / max_questions
                
                final_message = (
                    f"**Interview Complete!** 🎉\n\n"
                    f"You answered {max_questions} questions.\n\n"
                    f"### **Final Average Score:** {avg_score:.1f} / 10\n\n"
                    f"*Click 'Reset Interview' in the sidebar to try again.*"
                )
                
                st.markdown(final_message)
                st.session_state.messages.append({"role": "assistant", "content": final_message})
                st.rerun() # Refresh to disable the chat input UI

            # 3. Otherwise, ask the next question
            else:
                chat_response = chat_chain.invoke({"role": role, "context": context, "user_input": user_input})
                bot_reply = chat_response.content
                
                st.markdown(bot_reply)
                st.session_state.messages.append({"role": "assistant", "content": bot_reply})