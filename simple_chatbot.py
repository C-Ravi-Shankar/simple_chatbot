import nltk
import numpy as np
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- One-time NLTK downloads ---
# This block checks if the necessary NLTK data is present.
# If not, it downloads it.
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/wordnet')
except LookupError:
    print("Downloading NLTK data for the first time... Please wait.")
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
    print("Finished downloading.")

# --- Chatbot Q&A Knowledge Base ---
# Restructured the data into a list of (question, answer) pairs for accuracy.
qa_pairs = [
    ("Hello", "Hello there! How can I help you today?"),
    ("Hi", "Hi! What can I do for you?"),
    ("How are you", "I'm just a program, but I'm running perfectly! Thanks for asking."),
    ("Who are you", "I am Snow, a helpful chatbot designed to answer your questions."),
    ("What is your name", "My name is Snow."),
    ("How were you made", "I was built using Python with the NLTK and Scikit-learn libraries."),
    ("What can you do", "I can answer questions based on my knowledge base. Try asking me my name or to tell you a joke!"),
    ("What are your capabilities", "I can find the most relevant answer from my dataset to your question."),
    ("Tell me a joke", "I asked my dog what's two minus two. He said nothing."),
    ("What is Python", "Python is a versatile and popular high-level programming language known for its readability."),
    ("Goodbye", "Goodbye! Have a great day."),
    ("Bye", "Talk to you later!"),
]

# Separate questions and answers for processing
questions = [pair[0] for pair in qa_pairs]
answers = [pair[1] for pair in qa_pairs]

# --- Text Preprocessing ---
lemmatizer = nltk.stem.WordNetLemmatizer()

# A function to process raw text into lemmatized tokens
def LemmatizeTokens(tokens):
    """
    Takes a list of tokens and returns a list of lemmatized tokens.
    Removes punctuation and converts to lowercase.
    """
    return [lemmatizer.lemmatize(token.lower()) for token in tokens if token not in string.punctuation]

# --- Core Response Function ---

def get_response(user_input):
    """
    Calculates the most similar known question to the user_input and returns its answer.
    """
    # Create a list containing all known questions plus the user's input
    all_questions = questions + [user_input]
    
    # Create a TF-IDF Vectorizer
    tfidf_vectorizer = TfidfVectorizer(tokenizer=LemmatizeTokens, stop_words='english')
    
    # Create the TF-IDF matrix for all questions
    tfidf_matrix = tfidf_vectorizer.fit_transform(all_questions)
    
    # Calculate cosine similarity between the user's input (last vector) and all known questions
    similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
    
    # Find the index of the most similar question in the original list
    most_similar_question_index = similarity_scores.argmax()
    
    # Get the highest similarity score
    best_score = similarity_scores[0, most_similar_question_index]
    
    # --- Response Logic ---
    # Respond only if the similarity score is above a certain confidence threshold
    if best_score > 0.2:
        response = answers[most_similar_question_index]
    else:
        response = "I'm sorry, I don't understand you. Could you please rephrase?"
        
    return response

# --- Main Chat Loop ---

if __name__ == "__main__":
    print("ChatBot: My name is Gemini. Ask me anything! Type 'bye' to exit.")
    
    while True:
        try:
            user_input = input("You: ")
            
            # Check for exit condition
            if user_input.lower() in ['bye', 'quit', 'exit', 'goodbye']:
                print("ChatBot: Goodbye! Have a great day.")
                break
            
            # If input is not empty, get and print response
            if user_input:
                response = get_response(user_input)
                print("ChatBot:", response)
            else:
                # Handle empty input
                print("ChatBot: Please say something!")

        except (KeyboardInterrupt, EOFError):
            # Handle Ctrl+C or Ctrl+D to exit gracefully
            print("\nChatBot: Goodbye!")
            break