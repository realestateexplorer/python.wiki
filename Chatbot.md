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