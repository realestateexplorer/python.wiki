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