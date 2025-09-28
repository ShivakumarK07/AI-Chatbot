# ---------------------- Importing Required Libraries ----------------------

import os                              # Provides functions to interact with the operating system (used for environment variables)
import gradio as gr                   # Gradio is used to create interactive web-based UIs for ML/AI models
from dotenv import load_dotenv        # Loads environment variables from a .env file into the system environment
from langchain_core.messages import HumanMessage, AIMessage   # Message formats for conversation history in LangChain
from langchain_core.output_parsers import StrOutputParser     # Parses model output into plain text
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # Handles prompt templates and history placeholders
from langchain_google_genai import ChatGoogleGenerativeAI     # LangChain wrapper for Google’s Gemini API


# ---------------------- Load Environment Variables ----------------------

load_dotenv()                         # Loads environment variables from the .env file into the Python environment
gemini_key = os.getenv("GEMINI_API_KEY")   # Fetches the Gemini API key stored in the environment variables


# ---------------------- System Prompt (AI’s Personality & Behavior) ----------------------

system_prompt = """You are an highly intelligent AI assistant named Jarvis
                    answer my questions, queries answer in a comprehensive 
                     way. and in a simplest manner
                     every time you need not mention your name and role"""

# Explanation:
# - Defines the AI’s role and tone of response.
# - Instructs the AI to give comprehensive but simple answers.
# - Tells the AI not to repeatedly mention its name/role.


# ---------------------- Initialize the LLM (Google Gemini via LangChain) ----------------------

llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash",        # Google Gemini model to be used
    google_api_key = gemini_key,       # API key for authentication
    temperature = 0.2                  # Controls randomness (lower = more focused and deterministic)
)


# ---------------------- Create the Chat Prompt Template ----------------------

# This defines how the prompt is structured:
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),                  # Sets system-level behavior
    (MessagesPlaceholder(variable_name ="history")),  # Adds conversation history dynamically
    ("user","{input}")                          # Latest user input will be inserted here
])

# Create a processing chain:
# Prompt -> Model (LLM) -> Output Parser (extract text)
chain = prompt | llm | StrOutputParser()


# ---------------------- Initial Greeting ----------------------

print("Hi I am Jarvis, How can I assist you?")  # Console message when script starts


# ---------------------- Chat Function ----------------------

def chat(user_message, history):
    """
    Handles user input, maintains history,
    and generates responses using LangChain + Gemini.
    """
    langchain_history = []   # Convert Gradio's history format to LangChain's format

    # Iterate over past conversation history
    for item in history:
        if item["role"] == "user":
            langchain_history.append(HumanMessage(content = item["content"]))  # Store user messages
        elif item["role"] == "assistant":
            langchain_history.append(AIMessage(content = item["content"]))     # Store AI responses

    # Get response from the model
    response = chain.invoke({
        "input": user_message,          # Current user input
        "history": langchain_history    # Past conversation history
    })

    # Return empty input box + updated history with new messages
    return "" , history + [
        {"role":"user","content":user_message},
        {"role":"assistant","content":response}
    ]


# ---------------------- Clear Chat Function ----------------------

def clear_chat():
    """
    Clears the conversation and resets the UI.
    """
    return "", []   # Returns empty input box and clears chat history


# ---------------------- Gradio UI Layout ----------------------

# Create a Gradio Blocks page
page = gr.Blocks(
    title = "Jarvis AI",                # Title of the web app
    theme = gr.themes.Soft()            # Soft theme for a cleaner look
)

# Define the interface components
with page:
    gr.Markdown(
        """
        # Chat with Jarvis 🤖
        Jarvis is an intelligent AI assistant that helps you with queries.
        """
    )

    chatbot = gr.Chatbot(type = "messages")   # Chat window that maintains conversation history
    msg = gr.Textbox()                        # Input box for user queries

    # When user presses "Enter", send input to chat function
    msg.submit(chat, [msg, chatbot], [msg, chatbot])

    # Button to clear chat
    clear = gr.Button("Clear")
    clear.click(clear_chat, outputs=[msg, chatbot])


# ---------------------- Launch the Gradio App ----------------------

page.launch(share=True)   # Starts the app, share=True generates a public link
