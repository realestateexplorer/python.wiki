[How to Build Reliable AI Agents in 2025](https://www.youtube.com/watch?v=T1Lowy1mnEg)

[Build an AI Chatbot with Python | Start-to-finish beginner friendly project walkthrough](https://www.youtube.com/watch?v=9REJ66cRlCM)

[Advanced AI Chatbot in Python - PyTorch Tutorial](https://www.youtube.com/watch?v=a040VmmO-AY&t=40s)

[Create AI Chatbots for Local Businesses (Even If You're a Beginner)](https://www.youtube.com/watch?v=OJPK81VmjiE)

[https://github.com/acstrahl/chatbot_demo/blob/main/README.md](https://github.com/acstrahl/chatbot_demo/blob/main/README.md)

[PostgreSQL on Render.com & pgAdmin tutorial](https://www.youtube.com/watch?v=-h7QSvQrafM)

[How to use GitHub Copilot (the complete beginner's guide)](https://www.youtube.com/watch?v=SJqGYwRq0uc&t=3834s)

[https://github.com/github-samples/planventure/?tab=readme-ov-file](https://github.com/github-samples/planventure/?tab=readme-ov-file)

[Can Copilot Learn My Coding Style?](https://www.youtube.com/watch?v=QLaF0Ry45fo)

***
create python code for AI chat bot
***
Of course! Creating an "AI" chatbot can mean many different things, from a simple rule-based bot to a powerful one connected to a Large Language Model (LLM) like GPT.

I'll provide you with three options, starting with the simplest and moving to the most advanced.

### Option 1: Simple Rule-Based Chatbot (Beginner Level)

This bot doesn't use any complex AI. It works by recognizing keywords in the user's input and providing a pre-programmed response. It's a great way to understand the basic logic of a chatbot.

**No external libraries needed, just plain Python!**

#### Code:
```python
def simple_chatbot():
    """
    A simple, rule-based chatbot that responds to specific keywords.
    """
    # A dictionary of predefined rules and responses
    responses = {
        "hello": "Hello there! How can I help you today?",
        "hi": "Hi! What can I do for you?",
        "how are you": "I'm just a bunch of code, but I'm doing great! Thanks for asking.",
        "what is your name": "You can call me SimpleBot.",
        "name": "You can call me SimpleBot.",
        "bye": "Goodbye! Have a great day.",
        "exit": "Goodbye! Have a great day.",
        "help": "You can ask me things like 'what is your name' or 'how are you'. Type 'bye' to exit.",
        "default": "I'm not sure how to answer that. Could you try asking something else? Type 'help' for options."
    }

    print("SimpleBot: Hello! I'm a simple chatbot. Type 'bye' to exit.")

    while True:
        # Get user input
        user_input = input("You: ").lower().strip()

        # Check for an exit command
        if user_input in ["bye", "exit", "quit"]:
            print(f"SimpleBot: {responses['bye']}")
            break

        # Find a response
        found_response = False
        for keyword in responses:
            if keyword in user_input:
                print(f"SimpleBot: {responses[keyword]}")
                found_response = True
                break
        
        # If no keyword is found, use the default response
        if not found_response:
            print(f"SimpleBot: {responses['default']}")

# Run the chatbot
if __name__ == "__main__":
    simple_chatbot()
```

#### How it Works:
1.  **`responses` Dictionary**: We store pairs of keywords (or phrases) and the bot's answers.
2.  **`while True` Loop**: This keeps the conversation going until the user decides to exit.
3.  **`input().lower().strip()`**: We get input from the user, convert it to lowercase (`lower()`) to make matching easier, and remove any extra whitespace (`strip()`).
4.  **Keyword Matching**: The code loops through the `responses` dictionary. If a known keyword is found anywhere `in` the user's input, it prints the corresponding response and stops looking.
5.  **Default Response**: If the loop finishes without finding any known keywords, it gives a default answer.

---

### Option 2: NLP Chatbot with Cosine Similarity (Intermediate Level)

This bot is more intelligent. Instead of looking for exact keywords, it uses Natural Language Processing (NLP) to find the most *similar* question in its knowledge base to what the user asked.

**Prerequisites**: You need to install the `scikit-learn` library.
```bash
pip install scikit-learn
```

#### Code:
```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class NLPBot:
    """
    A more advanced chatbot using TF-IDF and Cosine Similarity to find the best response.
    """
    def __init__(self, knowledge_base, threshold=0.5):
        self.knowledge_base = knowledge_base
        self.threshold = threshold
        
        # Unzip the knowledge base into questions and answers
        self.questions, self.answers = zip(*self.knowledge_base)
        
        # Initialize and fit the TF-IDF Vectorizer
        self.vectorizer = TfidfVectorizer()
        self.question_vectors = self.vectorizer.fit_transform(self.questions)

    def get_response(self, user_input):
        # Vectorize the user's input
        user_vector = self.vectorizer.transform([user_input])

        # Calculate cosine similarities between user input and all questions
        similarities = cosine_similarity(user_vector, self.question_vectors)

        # Find the index of the most similar question
        most_similar_idx = np.argmax(similarities)
        max_similarity = np.max(similarities)
        
        # Check if the highest similarity is above the threshold
        if max_similarity > self.threshold:
            return self.answers[most_similar_idx]
        else:
            return "I'm not sure how to answer that. Can you rephrase?"

# --- Main execution ---
if __name__ == "__main__":
    # Define the knowledge base (a list of question-answer tuples)
    kb = [
        ("What is your name?", "I am an NLP-powered bot. You can call me NLPBot."),
        ("How are you?", "I am functioning optimally, thank you!"),
        ("Who created you?", "I was created by a developer using Python and scikit-learn."),
        ("What can you do?", "I can answer questions based on my knowledge base. Try asking me who created me."),
        ("Hello", "Hello! How can I assist you today?"),
        ("Goodbye", "Goodbye! It was nice chatting with you.")
    ]

    # Create an instance of the bot
    nlp_bot = NLPBot(knowledge_base=kb, threshold=0.4) # Lowered threshold for broader matching

    print("NLPBot: Hello! I'm an NLP chatbot. Type 'exit' or 'quit' to end the conversation.")
    
    while True:
        user_query = input("You: ").strip()
        if user_query.lower() in ["exit", "quit", "bye"]:
            print("NLPBot: Goodbye!")
            break
        
        response = nlp_bot.get_response(user_query)
        print(f"NLPBot: {response}")

```
#### How it Works:
1.  **Knowledge Base**: We have a list of `(question, answer)` pairs.
2.  **TF-IDF Vectorizer**: This tool from `scikit-learn` converts text into numerical vectors. It gives more importance to words that are significant in a document (question) but not too common across all documents.
3.  **Cosine Similarity**: This measures the similarity between two vectors. A value of 1 means they are identical, and 0 means they are completely different.
4.  **Finding the Best Match**: When you ask a question, the bot:
    *   Converts your question into a vector.
    *   Compares your vector to all the question vectors in its knowledge base using cosine similarity.
    *   Finds the question with the highest similarity score.
    *   If that score is above a `threshold` (e.g., 40% similar), it returns the corresponding answer. Otherwise, it says it doesn't know.

---

### Option 3: Modern LLM Chatbot via API (Advanced Level)

This is the most powerful option. It connects to a state-of-the-art Large Language Model (like OpenAI's GPT series) through an API. This allows for natural, context-aware, and creative conversations.

**Prerequisites**:
1.  **Install the OpenAI library**:
    ```bash
    pip install openai
    ```
2.  **Get an OpenAI API Key**:
    *   Go to [platform.openai.com](https://platform.openai.com/).
    *   Sign up or log in.
    *   Go to the "API Keys" section and create a new secret key. **(Note: Using the API costs money, but they offer a free trial credit for new accounts.)**
3.  **Set your API Key securely**: Do **not** paste your key directly into the code. Instead, set it as an environment variable.
    *   **Windows (Command Prompt)**: `set OPENAI_API_KEY="your-key-here"`
    *   **macOS/Linux (Terminal)**: `export OPENAI_API_KEY="your-key-here"`

#### Code:
```python
import os
import openai

class LLMChatbot:
    """
    A chatbot powered by OpenAI's GPT model.
    """
    def __init__(self, api_key, model="gpt-3.5-turbo"):
        # It's recommended to set the API key as an environment variable
        # but you can also pass it directly.
        openai.api_key = api_key
        self.model = model
        # The conversation history is key to making the bot context-aware
        self.conversation_history = [
            {
                "role": "system",
                "content": "You are a helpful and friendly assistant. Keep your answers concise."
            }
        ]

    def chat(self, user_message):
        # Add the user's message to the history
        self.conversation_history.append({"role": "user", "content": user_message})

        try:
            # Make the API call
            response = openai.chat.completions.create(
                model=self.model,
                messages=self.conversation_history
            )
            
            # Extract the assistant's reply
            bot_message = response.choices[0].message.content
            
            # Add the bot's reply to the history
            self.conversation_history.append({"role": "assistant", "content": bot_message})
            
            return bot_message

        except Exception as e:
            return f"An error occurred: {e}"

# --- Main execution ---
if __name__ == "__main__":
    # Load the API key from environment variables for security
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable not set.")
        print("Please set the key and restart the script.")
    else:
        # Create an instance of the chatbot
        llm_bot = LLMChatbot(api_key=api_key)
        
        print("LLM Bot: Hello! I'm powered by a large language model. Type 'exit' or 'quit' to end.")
        
        while True:
            user_input = input("You: ").strip()
            if user_input.lower() in ["exit", "quit", "bye"]:
                print("LLM Bot: Goodbye!")
                break
            
            # Get the response from the chatbot
            response = llm_bot.chat(user_input)
            print(f"LLM Bot: {response}")

```
#### How it Works:
1.  **System Prompt**: We initialize the conversation with a "system" message. This sets the persona and behavior of the bot (e.g., "You are a helpful assistant").
2.  **Conversation History**: We store the entire conversation in the `conversation_history` list. This is crucial because we send the *entire history* back to the API with each new message. This gives the model the context it needs to have a coherent conversation.
3.  **API Call**: `openai.chat.completions.create` sends our message history to the OpenAI servers.
4.  **Response**: The API returns a complex object, and we extract the text from the assistant's reply.
5.  **Update History**: We add the bot's own reply to the history so it can remember what it said in future turns.
***
how to ground chatbot responses in company-related data
***
Excellent question. This is one of the most critical challenges in creating a truly useful AI chatbot for a business: making it speak with the authority and knowledge of your company, not just as a generic model.

The process of connecting a chatbot to your specific data is called **Grounding**. The goal is to prevent the model from "hallucinating" (making up answers) and ensure its responses are factual and based on your provided documents.

The leading and most effective technique for this is **Retrieval-Augmented Generation (RAG)**.

Let's break down what RAG is, why it's better than other methods, and then create a complete Python code example.

### The Core Idea: The "Open-Book Exam" Analogy

Imagine you're asking an expert a question.
*   **A standard LLM (like ChatGPT out of the box)** is like a brilliant student taking a test from memory. They know a lot, but they might misremember specific details or not know niche facts.
*   **A RAG-powered chatbot** is like that same brilliant student taking an *open-book* test. Before answering your question, they first search through the official textbook (your company data) to find the most relevant pages. Then, they use their intelligence to synthesize an answer based *only* on the information from those pages.

This approach dramatically increases accuracy and reduces hallucinations.

### Other Methods (And Why RAG is Often Better)

1.  **Prompt Stuffing:** Simply pasting company info into the initial prompt.
    *   **Problem:** Very limited by the model's context window (the amount of text it can process at once). You can't fit your entire company knowledge base into a single prompt.
2.  **Fine-Tuning:** Retraining the base model on your company data. This teaches the model the *style and vocabulary* of your data.
    *   **Problem:** It's expensive, time-consuming, and doesn't guarantee factual accuracy. The model "absorbs" the knowledge but can still hallucinate. It's also very difficult to update; if a document changes, you have to fine-tune all over again.

**RAG is the modern standard because it's cost-effective, easily updatable (you just update the "book"), and highly factual.**

---

### How RAG Works: A Step-by-Step Guide

The process is split into two phases:

**Phase 1: Indexing (The "Offline" Preparation)**
This is what you do once to prepare your data.

1.  **Load Data:** Read your documents (PDFs, text files, website pages, Notion, etc.).
2.  **Chunk Data:** Split the large documents into smaller, manageable chunks. This is crucial because it's more effective to find a small, specific paragraph than a whole 50-page document.
3.  **Embed Chunks:** Convert each chunk of text into a numerical representation called an **embedding**. Embeddings capture the semantic meaning of the text. Text chunks with similar meanings will have similar numerical vectors.
4.  **Store in a Vector Database:** Store these embeddings (and the original text chunks) in a special database that is optimized for finding the most similar vectors very quickly.

**Phase 2: Retrieval & Generation (The "Online" Chat Process)**
This happens in real-time every time a user asks a question.

1.  **User Query:** The user asks a question (e.g., "What is our company's refund policy?").
2.  **Embed Query:** The user's question is also converted into an embedding using the same model.
3.  **Search:** The vector database is searched to find the text chunks whose embeddings are most similar to the user's query embedding. These are the most relevant pieces of information from your documents.
4.  **Augment Prompt:** The original question and the retrieved text chunks are combined into a new, detailed prompt for the LLM. It looks something like this:
    > **System:** You are a helpful assistant. Use the following context to answer the user's question. If the answer is not in the context, say you don't know.
    >
    > **Context:**
    > *[Retrieved chunk 1: "Our policy states customers can request a full refund within 30 days..."]*
    > *[Retrieved chunk 2: "To initiate a refund, contact support@ourcompany.com..."]*
    >
    > **User Question:** What is our company's refund policy?
5.  **Generate Response:** The LLM receives this augmented prompt and generates a final answer based *only* on the provided context.

---

### Python Code Example: Building a RAG Chatbot

We'll use the **LangChain** library, which simplifies this entire process beautifully. We will also use **OpenAI** for embeddings and the chat model, and **FAISS** as a simple, in-memory vector store.

#### Step 1: Install Prerequisites

```bash
pip install langchain openai faiss-cpu pypdf tiktoken
```
*   `langchain`: The core framework for building LLM applications.
*   `openai`: To interact with the OpenAI API for embeddings and chat.
*   `faiss-cpu`: A library from Facebook AI for efficient similarity search (our vector store).
*   `pypdf`: To load PDF documents.
*   `tiktoken`: A tokenizer used by OpenAI.

#### Step 2: Set up your API Key and Sample Data

1.  **Get your OpenAI API Key** and set it as an environment variable (as we did in the previous example).
2.  **Create a sample PDF file.** Create a file named `company_policy.pdf` with some text. For this example, I'll just give you the text to save in a text file, and we'll pretend it's a PDF.

Create a file named `company_policy.txt` and paste this inside:
```
Innovate Inc. Company Policies
Last Updated: October 26, 2023

## Expense Policy ##
All work-related expenses must be pre-approved by a direct manager if they exceed $200. Employees can submit expense reports through the company portal, 'InnovateHub'. Receipts are mandatory for all submissions. Reimbursement takes 5-7 business days.

## Remote Work Policy ##
Innovate Inc. offers a hybrid work model. Employees are expected to be in the office on Tuesdays and Wednesdays. Requests for fully remote work arrangements must be submitted to HR and are reviewed on a case-by-case basis. The company provides a one-time stipend of $500 for setting up a home office.

## Vacation Policy ##
Full-time employees receive 20 days of paid time off (PTO) per year. PTO accrues monthly. Unused PTO, up to a maximum of 5 days, can be rolled over to the next year. Employees must request time off at least two weeks in advance.
```

#### Step 3: The Python Code

This code will load the document, index it, and build a conversational chain that you can query.

```python
import os
from langchain_community.document_loaders import TextLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain

# --- 1. SET UP YOUR ENVIRONMENT ---
# Make sure to set your OPENAI_API_KEY as an environment variable
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY environment variable not set.")

# --- 2. INDEXING: Load and Process Your Data ---

# Load the document
print("Loading document...")
loader = TextLoader("company_policy.txt")
docs = loader.load()

# Split the document into chunks
print("Splitting document into chunks...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
split_docs = text_splitter.split_documents(docs)

# Create embeddings
print("Creating embeddings...")
embeddings = OpenAIEmbeddings(api_key=api_key)

# Create a FAISS vector store (our "open book") from the documents
print("Creating FAISS vector store...")
vector_store = FAISS.from_documents(split_docs, embeddings)

# --- 3. RETRIEVAL AND GENERATION: Build the RAG Chain ---

# Initialize the LLM
llm = ChatOpenAI(api_key=api_key, model="gpt-3.5-turbo")

# Create a prompt template that will be "stuffed" with the retrieved documents
prompt = ChatPromptTemplate.from_template("""
Answer the user's question based only on the following context:

<context>
{context}
</context>

Question: {input}
""")

# Create a chain for passing the retrieved documents to the LLM
document_chain = create_stuff_documents_chain(llm, prompt)

# Create the retriever, which fetches the documents from the vector store
retriever = vector_store.as_retriever(search_kwargs={"k": 2}) # Retrieve top 2 most relevant chunks

# Create the final retrieval chain that combines retrieval and generation
retrieval_chain = create_retrieval_chain(retriever, document_chain)

# --- 4. CHAT: Ask Questions! ---
print("\nChatbot is ready! Ask questions about the company policy. Type 'exit' to quit.")
while True:
    user_input = input("You: ")
    if user_input.lower() == 'exit':
        break
    
    # Invoke the chain with the user's question
    response = retrieval_chain.invoke({"input": user_input})
    
    # Print the answer
    print(f"Bot: {response['answer']}")

```

### How to Run and Test It

1.  Save the code as `rag_chatbot.py`.
2.  Make sure `company_policy.txt` is in the same directory.
3.  Run from your terminal: `python rag_chatbot.py`

**Now, try asking questions:**

*   **You:** `How many vacation days do I get?`
    *   **Expected Bot Answer:** `Full-time employees receive 20 days of paid time off (PTO) per year.` (Directly from the document).
*   **You:** `How do I get paid back for expenses?`
    *   **Expected Bot Answer:** `To get paid back for expenses, you must submit an expense report through the company portal, 'InnovateHub'. Receipts are mandatory, and reimbursement takes 5-7 business days.` (Synthesized from the context).
*   **You:** `What is the company's policy on sick leave?`
    *   **Expected Bot Answer:** `I'm sorry, but the provided context does not contain information about the company's sick leave policy.` (Correctly identifies that the information is not in the "book").
*   **You:** `Can I work from home all the time?`
    *   **Expected Bot Answer:** `The company offers a hybrid work model where employees are expected in the office on Tuesdays and Wednesdays. Requests for fully remote work are reviewed on a case-by-case basis after being submitted to HR.` (Accurate and nuanced).
***
how to ground LLM responses in data stored in local files
***
Of course. Grounding a Large Language Model (LLM) in your local files is the most common and powerful way to create a bespoke, knowledgeable AI assistant. The technique for this is called **Retrieval-Augmented Generation (RAG)**.

I'll provide a comprehensive guide and a complete Python script that can read from a directory of local files (like `.txt`, `.pdf`, and `.csv`), index them, and then answer your questions based on their content.

### The Strategy: Retrieval-Augmented Generation (RAG)

As we discussed before, RAG works like an "open-book exam" for the LLM.

1.  **Indexing (One-time setup):**
    *   **Load:** Your script will scan a local directory for supported files (`.txt`, `.pdf`, etc.).
    *   **Chunk:** It will break down the content of these files into small, digestible pieces.
    *   **Embed & Store:** It will convert these pieces into numerical vectors (embeddings) and store them in a local, searchable vector database. This is your "index" or "knowledge base."

2.  **Retrieval & Generation (Real-time chat):**
    *   **Query:** You ask a question like, "What was the Q3 revenue mentioned in the report?"
    *   **Retrieve:** The system finds the most relevant chunks of text from your local files by searching the vector database.
    *   **Augment & Generate:** It feeds your question *and* the retrieved text chunks to the LLM, instructing it to formulate an answer based *only* on the provided information.

### Technology Stack We'll Use

*   **LangChain:** A powerful framework to orchestrate the entire RAG pipeline.
*   **OpenAI:** For generating the embeddings and the final chat response. You'll need an API key.
*   **FAISS (by Facebook AI):** A super-fast, local library for similarity search. It will act as our vector store, living right on your computer. No external database needed.
*   **Document Loaders:** Libraries like `pypdf` and `csv` to read different file formats.

---

### Step-by-Step Guide with Code

#### Step 1: Install Required Libraries

Open your terminal or command prompt and install everything you need:

```bash
pip install langchain openai faiss-cpu pypdf python-docx tiktoken
```
*   `faiss-cpu`: Use `faiss-gpu` if you have a compatible NVIDIA GPU and CUDA installed for even faster performance.
*   `pypdf`: For reading PDF files.
*   `python-docx`: For reading Microsoft Word `.docx` files.

#### Step 2: Prepare Your Local Files and API Key

1.  **Set Your OpenAI API Key:** As always, set your API key as an environment variable for security.
    *   **Windows:** `set OPENAI_API_KEY="your-key-here"`
    *   **macOS/Linux:** `export OPENAI_API_KEY="your-key-here"`

2.  **Create a Data Directory:** In the same folder where you'll save your Python script, create a directory named `data`.

3.  **Add Your Files:** Place your local files inside the `data` directory. For this example, let's create three sample files.

    *   **`data/project_alpha_report.txt`**:
        ```txt
        Project Alpha - Q3 Summary
        Lead: Dr. Evelyn Reed
        Status: On Track
        Key Finding: The new titanium alloy has shown a 25% increase in tensile strength.
        Budget: 75% of budget utilized. Remaining funds are allocated for final phase stress testing.
        Next Steps: Begin final phase stress testing on November 1st.
        ```

    *   **`data/employee_handbook.docx`**: (You'll need to create this in MS Word or a compatible editor)
        > **Company Vacation Policy**
        >
        > Full-time employees are entitled to 20 days of paid time off (PTO) annually. New hires receive a pro-rated amount. Time off requests should be submitted via the HR portal at least two weeks in advance.
        >
        > **Hardware Policy**
        >
        > The standard issue laptop for engineers is the new M3-Pro laptop. Requests for alternative hardware require manager approval.

    *   **`data/q3_sales_figures.csv`**:
        ```csv
        Product,Region,Revenue,UnitsSold
        Quantum Widget,North America,550000,1500
        Omega Device,Europe,890000,1200
        Quantum Widget,Asia,320000,950
        ```

#### Step 3: The Python Script

Save the following code as `local_chatbot.py`. This script is designed to be robust and handle multiple file types automatically.

```python
import os
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
    CSVLoader,
)
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- 1. SET UP ENVIRONMENT ---
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY environment variable not set.")

DATA_PATH = "data"
VECTORSTORE_PATH = "vectorstore"

# --- 2. DOCUMENT LOADING FUNCTION ---
def load_documents_from_directory(path):
    """Loads documents from a directory, supporting .txt, .pdf, .docx, and .csv."""
    documents = []
    for filename in os.listdir(path):
        file_path = os.path.join(path, filename)
        try:
            if filename.endswith(".txt"):
                loader = TextLoader(file_path, encoding='utf-8')
                documents.extend(loader.load())
            elif filename.endswith(".pdf"):
                loader = PyPDFLoader(file_path)
                documents.extend(loader.load())
            elif filename.endswith(".docx"):
                loader = Docx2txtLoader(file_path)
                documents.extend(loader.load())
            elif filename.endswith(".csv"):
                loader = CSVLoader(file_path)
                documents.extend(loader.load())
            print(f"Loaded {filename} successfully.")
        except Exception as e:
            print(f"Failed to load {filename}: {e}")
    return documents

# --- 3. CORE RAG LOGIC ---

# Load documents
print("Loading documents from the 'data' directory...")
documents = load_documents_from_directory(DATA_PATH)
if not documents:
    raise ValueError("No documents were loaded. Check the 'data' directory and file formats.")

# Split documents into chunks
print("Splitting documents into chunks...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = text_splitter.split_documents(documents)

# Create embeddings and vector store
print("Creating embeddings and FAISS vector store...")
embeddings = OpenAIEmbeddings(api_key=api_key)

# ---- Persistence: Check if vector store already exists ----
if os.path.exists(VECTORSTORE_PATH):
    print("Loading existing vector store...")
    vector_store = FAISS.load_local(VECTORSTORE_PATH, embeddings, allow_dangerous_deserialization=True)
else:
    print("Creating new vector store and saving it...")
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(VECTORSTORE_PATH)

# Initialize LLM
llm = ChatOpenAI(api_key=api_key, model="gpt-4o")

# Create a prompt template
prompt_template = """
You are an expert assistant for answering questions about company documents.
Use the following retrieved context to answer the question.
If you don't know the answer, just say "I don't have information on that." Don't try to make up an answer.
Be concise and answer in a helpful, professional tone.

<context>
{context}
</context>

Question: {input}
Answer:
"""
prompt = ChatPromptTemplate.from_template(prompt_template)

# Create the RAG chain
# This chain takes a question, retrieves relevant documents, and passes them to the LLM
retriever = vector_store.as_retriever()
document_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(retriever, document_chain)


# --- 4. INTERACTIVE CHAT ---
print("\nChatbot is ready. Ask me anything about your documents!")
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Bot: Goodbye!")
        break
    
    # Invoke the chain to get a response
    response = retrieval_chain.invoke({"input": user_input})
    
    # Print the answer from the LLM
    print(f"Bot: {response['answer']}")

```

### How to Run and Test

1.  Make sure your `data` directory is set up with the sample files.
2.  Run the script from your terminal: `python local_chatbot.py`

**First Run:**
You will see messages about loading files, splitting them, and then creating and saving a new vector store. The `vectorstore` folder will be created.

**Subsequent Runs:**
The script will detect the `vectorstore` folder and load the index directly, which is much faster. You only need to delete this folder and re-run if you add, remove, or significantly change your source documents.

#### Example Questions to Ask Your Chatbot:

*   `Who is the lead on Project Alpha?`
*   `What is the standard laptop for engineers?`
*   `What was the revenue for the Omega Device?`
*   `Summarize the project alpha report.`
*   `How do I request vacation?`
*   `What is the company's policy on pets in the office?` (This should trigger the "I don't know" response, proving it's grounded).
***
list different ways to ground LLM in data stored in local files
***
Of course! Grounding a Large Language Model (LLM) in your local data is a critical task for creating accurate, context-aware, and private AI applications. It means connecting the LLM's general knowledge to your specific set of documents, ensuring its responses are based on facts you provide, not just its pre-trained data.

Here are the primary ways to ground an LLM in data stored in local files, ordered from simplest to most complex.

---

### 1. Prompt Stuffing (or In-Context Learning)

This is the most basic method. You simply copy the content of your local file(s) and paste it directly into the prompt along with your question.

*   **How it works:** You create a single, large prompt that includes both the reference data (the "context") and the question. The LLM uses its attention mechanism to find the answer within the provided text.

*   **Example:**
    ```
    Context from "internal_report.txt":
    "Project Alpha's Q3 2023 revenue was $450,000, an increase of 15% from Q2. The primary driver was the successful launch of the new 'Photon' feature, which accounted for 60% of new subscriptions. The project's main challenge remains user retention, with a churn rate of 5%."

    ---
    Based on the context above, what was the main challenge for Project Alpha?
    ```

*   **Pros:**
    *   **Extremely Simple:** No special tools or setup required.
    *   **No Training Needed:** Works with any off-the-shelf LLM.

*   **Cons:**
    *   **Context Window Limitation:** Most LLMs have a finite context window (e.g., 4k to 200k tokens). You can't "stuff" more data than the window allows. This method is impossible for large documents or multiple files.
    *   **Inefficient and Expensive:** You are sending the same data over and over again with every query, which costs more in API calls and is slower.
    *   **Reduced Performance:** Overloading the context window can sometimes confuse the model and degrade the quality of its reasoning.

**Best for:** Quick, one-off questions about a very small text file or a small section of a document.

---

### 2. Retrieval-Augmented Generation (RAG)

This is the most popular, scalable, and effective method for grounding LLMs in custom data. Instead of stuffing everything into the prompt, you intelligently *retrieve* only the most relevant pieces of information and provide those as context.

The RAG process is split into two phases:

**Phase 1: Indexing (Done once, or whenever data changes)**

1.  **Load Data:** Use a document loader to read your local files (`.pdf`, `.txt`, `.md`, `.docx`, `.csv`, etc.).
2.  **Chunk Data:** Split the loaded documents into smaller, manageable chunks (e.g., paragraphs or sections of 100-500 words). This is crucial because it allows for more precise retrieval.
3.  **Create Embeddings:** Use an embedding model to convert each text chunk into a numerical vector (a list of numbers). This vector represents the semantic meaning of the text. Chunks with similar meanings will have similar vectors.
4.  **Store in a Vector Database:** Store these embeddings (and their corresponding text chunks) in a specialized database that can perform incredibly fast "similarity searches."

**Phase 2: Retrieval and Generation (Done at query time)**

1.  **User Query:** The user asks a question (e.g., "What's Project Alpha's churn rate?").
2.  **Embed Query:** The same embedding model is used to convert the user's query into a vector.
3.  **Search:** The system searches the vector database to find the text chunk embeddings that are most "similar" (closest in vector space) to the query's embedding.
4.  **Augment Prompt:** The most relevant retrieved text chunks are combined with the original user query into a new, context-rich prompt.
5.  **Generate Response:** This augmented prompt is sent to the LLM, which then generates an answer based on the highly relevant, factual context provided.

*   **Pros:**
    *   **Highly Scalable:** Works with millions of documents. The LLM's context window is not a bottleneck.
    *   **Accurate and Auditable:** Responses are based on specific retrieved text. You can even cite the sources (which chunk the answer came from).
    *   **Cost-Effective:** You only send small, relevant chunks to the LLM API, not entire documents.
    *   **Fresh Data:** You can easily update the vector database by adding, removing, or re-indexing files without retraining the LLM.

*   **Cons:**
    *   **More Complex Setup:** Requires an architecture with loaders, chunkers, embedding models, and a vector database.

**Tools for Local RAG:**
*   **Frameworks:** **LangChain** and **LlamaIndex** are the go-to frameworks for building RAG pipelines. They provide all the necessary components.
*   **Local Vector Databases:** **ChromaDB**, **FAISS** (from Meta), **LanceDB**. These run directly on your machine.
*   **Local Embedding Models:** Models from **Hugging Face** (e.g., `all-MiniLM-L6-v2`) can be run locally using the `Sentence-Transformers` library.
*   **Local LLMs:** Use **Ollama** or **LM Studio** to easily run models like Llama 3, Mistral, or Phi-3 on your machine for a fully private RAG system.

---

### 3. Fine-Tuning

Fine-tuning is a more advanced technique where you actually update the internal weights of the LLM itself to teach it new knowledge, style, or skills.

*   **How it works:**
    1.  **Create a Dataset:** You must convert your local files into a structured dataset of high-quality "prompt" -> "ideal completion" pairs. For example, you might create hundreds or thousands of question-answer pairs based on your documents.
    2.  **Training:** You run a training process (which is computationally intensive) where the model learns from your dataset, adjusting its parameters to get better at producing your desired outputs.

*   **Pros:**
    *   **Teaches Style and Behavior:** It's the best way to make a model adopt a specific tone, format (e.g., always respond in JSON), or learn a new, complex skill that can't be explained in a prompt.
    *   **Knowledge is "Baked-In":** You don't need to provide context in the prompt, which can lead to shorter prompts and faster inference.

*   **Cons:**
    *   **Does NOT Memorize Facts Well:** Fine-tuning is poor at memorizing specific, granular facts. It's better at learning patterns. An LLM fine-tuned on a report is more likely to learn the *style* of the report than to perfectly recall a specific number from it. This is a common misconception.
    *   **Very High Effort and Cost:** Creating a high-quality dataset is time-consuming. The training process requires significant GPU resources.
    *   **"Catastrophic Forgetting":** A poorly executed fine-tuning can make the model "forget" its original general abilities.
    *   **Static Knowledge:** If your data changes, you must go through the entire process of creating a dataset and retraining the model.

---

### 4. Hybrid Approach: Fine-Tuning + RAG

This is the state-of-the-art for complex, domain-specific applications. You combine the strengths of both methods.

*   **How it works:**
    1.  **Fine-Tune** the LLM on a dataset to teach it the specific jargon, language structure, and response style of your domain (e.g., legal language, medical terminology).
    2.  **Use RAG** at query time to inject the specific, up-to-date factual details from your local files.

*   **Why it's powerful:** The fine-tuned model already "understands" the context of your domain, so it can make much better use of the documents retrieved by the RAG system. It knows what a "plaintiff" is, so when RAG provides a document about a specific case, the model can reason about it more effectively.

### Summary Table

| Method | Ease of Implementation | Best For | Key Limitation | When to Use |
| :--- | :--- | :--- | :--- | :--- |
| **Prompt Stuffing** | Very Easy | Quick Q&A on tiny texts | Context Window Size | For a one-off question about a paragraph you have open. |
| **RAG** | Moderate | Scalable, factual Q&A | Requires a pipeline | **This is the default, best-practice for almost all use cases.** |
| **Fine-Tuning** | Hard | Teaching style, format, or new skills | Poor at fact memorization; high cost | When you need the model to *behave* differently (e.g., act as a specialized chatbot). |
| **Hybrid (FT+RAG)**| Very Hard | Complex, domain-specific reasoning | Highest complexity and cost | For enterprise-grade systems requiring deep domain expertise and factual accuracy. |

**Recommendation for most users:** **Start with RAG.** It offers the best balance of performance, scalability, and accuracy for grounding an LLM in your local files. Frameworks like LangChain and LlamaIndex, combined with local tools like Ollama and ChromaDB, make it more accessible than ever.
***
provide list of available AI agent SDKs
***
Of course. Here is a comprehensive list of available AI agent SDKs and frameworks, categorized to help you find the right tool for your needs.

First, it's important to understand what an "AI Agent SDK" does. At its core, an agent is a system that uses a Large Language Model (LLM) to **reason**, **plan**, and **execute actions** to achieve a goal. An SDK (Software Development Kit) provides the tools, libraries, and abstractions to build these agents efficiently.

Key concepts you'll see are:
*   **RAG (Retrieval-Augmented Generation):** Giving an agent access to external knowledge bases.
*   **Tool Use / Function Calling:** Allowing an agent to use external tools like APIs, databases, or calculators.
*   **Multi-Agent Systems:** Frameworks where multiple specialized agents collaborate to solve a complex problem.

---

### Tier 1: General-Purpose & Most Popular Frameworks
These are the dominant, all-in-one frameworks that provide extensive tooling for building a wide variety of agents.

#### 1. LangChain
The most well-known and mature framework in the space. It provides a vast collection of modular components ("Chains") that can be composed to build complex applications.

*   **Key Features:**
    *   Huge library of integrations with LLMs, vector stores, and APIs.
    *   Abstracts concepts like Prompts, Models, Output Parsers, and Memory.
    *   Pre-built chains for common tasks (e.g., conversational RAG).
    *   **LangSmith** for observability, debugging, and testing.
*   **Primary Language(s):** Python, JavaScript/TypeScript
*   **Best For:**
    *   Rapid prototyping and building complex, custom agent logic.
    *   Developers who need access to the widest possible range of integrations.

#### 2. LlamaIndex
While it can be used as a general-purpose framework, LlamaIndex excels at connecting LLMs to your private data. It is primarily a **data framework for RAG**.

*   **Key Features:**
    *   Advanced data ingestion and indexing pipelines (from PDFs, APIs, SQL, etc.).
    *   Sophisticated retrieval and query strategies (e.g., sentence-window retrieval, fusion-retrieval).
    *   High-level APIs for easily building chat engines and data agents.
    *   Often used alongside LangChain.
*   **Primary Language(s):** Python, TypeScript
*   **Best For:**
    *   Building powerful and accurate RAG applications.
    *   Projects where the quality of data interaction is the top priority.

#### 3. Microsoft Semantic Kernel
An open-source SDK from Microsoft that aims to bring LLM capabilities to enterprise applications in a more structured way. It feels more like a traditional software engineering framework.

*   **Key Features:**
    *   Strong separation of "kernel," "plugins," and "prompts."
    *   Automatic "planning" capabilities to orchestrate multiple functions to fulfill a user's request.
    *   First-class support for C# and Java, making it ideal for enterprise environments.
    *   Excellent integration with the Azure ecosystem.
*   **Primary Language(s):** C#, Python, Java
*   **Best For:**
    *   Enterprise developers building applications in .NET or Java.
    *   Creating robust, maintainable, and production-grade AI agents.

---

### Tier 2: Multi-Agent Collaboration Frameworks
These frameworks are specifically designed to orchestrate multiple agents that work together, each with its own role and tools.

#### 1. Microsoft Autogen
A powerful framework for creating conversational agents that can solve complex tasks through collaboration. You define the agents, their capabilities, and how they are allowed to interact.

*   **Key Features:**
    *   Simplifies the creation of complex multi-agent workflows (e.g., a "writer" agent and a "critic" agent).
    *   Supports diverse agent conversation patterns.
    *   Human-in-the-loop capabilities for oversight and control.
*   **Primary Language(s):** Python
*   **Best For:**
    *   Automating complex workflows requiring different skills (e.g., coding, testing, and writing documentation).
    *   Research and experimentation with multi-agent systems.

#### 2. CrewAI
A newer, popular framework focused on making multi-agent collaboration more accessible and goal-oriented. It uses a "crew" concept with defined roles and tasks.

*   **Key Features:**
    *   Role-based agent design (e.g., `Researcher`, `SeniorWriter`).
    *   Focus on process-driven orchestration (e.g., sequential or hierarchical task execution).
    *   Designed to be intuitive and easy to set up.
*   **Primary Language(s):** Python
*   **Best For:**
    *   Developers who want a simpler, high-level abstraction for multi-agent systems.
    *   Automating business processes like market analysis or content creation.

---

### Tier 3: Specialized & Other Noteworthy Frameworks

#### 1. Haystack (by deepset)
An open-source framework for building applications with LLMs, with a strong focus on enterprise-grade RAG and search.

*   **Key Features:**
    *   Uses a "pipeline" concept to compose components.
    *   Strong support for custom evaluation of RAG systems.
    *   Integrates with a wide array of databases and file converters.
*   **Primary Language(s):** Python
*   **Best For:**
    *   Building custom search and question-answering systems.
    *   Enterprise use cases requiring fine-grained control over the RAG pipeline.

#### 2. SuperAGI
More of a full-fledged open-source platform than just an SDK, SuperAGI provides a GUI and infrastructure for provisioning, running, and managing autonomous agents.

*   **Key Features:**
    *   Graphical user interface for agent management.
    *   Tools for performance monitoring, looping control, and resource management.
    *   Marketplace for agent templates and tools.
*   **Primary Language(s):** Python
*   **Best For:**
    *   Users who want an out-of-the-box platform to run agents without deep coding.
    *   Managing multiple autonomous agents in a persistent environment.

---

### Foundational SDKs (The Building Blocks)
These are not "agent frameworks" themselves, but they are the SDKs that all the frameworks above use to communicate with the core LLMs. You will almost always use one of these in your project.

*   **OpenAI SDK:** For interacting with GPT models (GPT-4, GPT-3.5-Turbo).
*   **Anthropic SDK:** For interacting with Claude models (Claude 3 family).
*   **Google AI SDK:** For interacting with Gemini models.
*   **Hugging Face Transformers & Agents:** While Transformers is a library for running models, the `huggingface_hub` library now includes basic agent concepts, allowing models to use a curated set of tools.

### How to Choose the Right SDK

| If you want to...                                           | Consider Using...                            |
| ----------------------------------------------------------- | -------------------------------------------- |
| **Quickly build a prototype** with lots of integrations     | **LangChain**                                |
| Build a **powerful RAG system** on your own data            | **LlamaIndex**, **Haystack**                   |
| Create a **multi-agent system** to automate a workflow      | **Autogen** (power/flexibility), **CrewAI** (simplicity) |
| Build an agent in an **enterprise .NET or Java environment** | **Microsoft Semantic Kernel**                  |
| Just **call an LLM** without complex agent logic            | A foundational SDK (OpenAI, Anthropic, Google) |

The field is evolving rapidly, but this list covers the most stable and widely-adopted options available today. Many developers mix and match, for example, using LlamaIndex for its data-handling capabilities within a broader LangChain application.
***