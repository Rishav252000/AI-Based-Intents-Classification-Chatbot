import os
import json
import random
import re
import nltk
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from nltk.stem import WordNetLemmatizer

# -----------------------------
# NLTK setup
# -----------------------------
nltk.download("punkt", quiet=True)
nltk.download("wordnet", quiet=True)
lemmatizer = WordNetLemmatizer()

MODEL_FILE = "chatbot_model.pth"
DIM_FILE = "dimensions.json"
INTENTS_FILE = "intents.json"

# -----------------------------
# Model
# -----------------------------
class ChatbotModel(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)

# -----------------------------
# Chatbot Assistant
# -----------------------------
class ChatbotAssistant:
    CONFIDENCE_THRESHOLD = 0.6

    def __init__(self, intents_path):
        self.intents_path = intents_path
        self.vocabulary = []
        self.intents = []
        self.responses = {}
        self.documents = []
        self.model = None

    # SAME preprocessing everywhere
    @staticmethod
    def preprocess(text):
        text = re.sub(r"[^\w\s]", "", text)
        tokens = nltk.word_tokenize(text)
        return [lemmatizer.lemmatize(w.lower()) for w in tokens]

    def bag_of_words(self, tokens):
        return [1 if word in tokens else 0 for word in self.vocabulary]

    # -----------------------------
    # Parse intents.json
    # -----------------------------
    def parse_intents(self):
        with open(self.intents_path) as f:
            data = json.load(f)

        for intent in data["intents"]:
            tag = intent["tag"]
            self.intents.append(tag)
            self.responses[tag] = intent["responses"]

            for pattern in intent["patterns"]:
                tokens = self.preprocess(pattern)
                self.vocabulary.extend(tokens)
                self.documents.append((tokens, tag))

        self.vocabulary = sorted(set(self.vocabulary))

    # -----------------------------
    # Prepare training data
    # -----------------------------
    def prepare_data(self):
        X, y = [], []
        for tokens, tag in self.documents:
            X.append(self.bag_of_words(tokens))
            y.append(self.intents.index(tag))

        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    # -----------------------------
    # Train
    # -----------------------------
    def train(self, epochs=150, batch_size=8, lr=0.001):
        dataset = TensorDataset(self.X, self.y)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model = ChatbotModel(len(self.vocabulary), len(self.intents))
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            total_loss = 0
            for bx, by in loader:
                optimizer.zero_grad()
                output = self.model(bx)
                loss = criterion(output, by)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if epoch % 10 == 0:
                print(f"Epoch {epoch}, Loss: {total_loss:.4f}")

    # -----------------------------
    # Save model (NEW FORMAT)
    # -----------------------------
    def save(self):
        torch.save(self.model.state_dict(), MODEL_FILE)
        with open(DIM_FILE, "w") as f:
            json.dump({
                "vocabulary": self.vocabulary,
                "intents": self.intents
            }, f, indent=4)

    # -----------------------------
    # Load model (AUTO-RETRAIN SAFE)
    # -----------------------------
    def load(self):
        if not os.path.exists(MODEL_FILE) or not os.path.exists(DIM_FILE):
            print("⚠️ Model files not found. Training from scratch...")
            self.prepare_data()
            self.train()
            self.save()
            return

        with open(DIM_FILE) as f:
            dims = json.load(f)

        # OLD FORMAT DETECTED
        if "vocabulary" not in dims or "intents" not in dims:
            print("⚠️ Old model format detected. Retraining...")
            self.prepare_data()
            self.train()
            self.save()
            return

        self.vocabulary = dims["vocabulary"]
        self.intents = dims["intents"]

        self.model = ChatbotModel(len(self.vocabulary), len(self.intents))
        self.model.load_state_dict(torch.load(MODEL_FILE))
        self.model.eval()

        print("✅ Model loaded successfully")

    # -----------------------------
    # Inference
    # -----------------------------
    def reply(self, message):
        tokens = self.preprocess(message)
        bow = torch.tensor([self.bag_of_words(tokens)], dtype=torch.float32)

        with torch.no_grad():
            logits = self.model(bow)
            probs = F.softmax(logits, dim=1)

        confidence, index = torch.max(probs, dim=1)
        confidence = confidence.item()
        index = index.item()

        if confidence < self.CONFIDENCE_THRESHOLD:
            return "I'm not sure I understood that. Can you rephrase?"

        intent = self.intents[index]
        return random.choice(self.responses[intent])

# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    print("Running from:", os.getcwd())

    bot = ChatbotAssistant(INTENTS_FILE)
    bot.parse_intents()
    bot.load()

    print("\n🤖 Chatbot ready! Type /quit to exit\n")

    while True:
        msg = input("You: ")
        if msg.lower() == "/quit":
            break
        print("Bot:", bot.reply(msg))
