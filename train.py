import json
import random
import nltk
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from nltk.stem import WordNetLemmatizer
import os
import re

# NLTK downloads
nltk.download('punkt')
nltk.download('wordnet')
lemmatizer = WordNetLemmatizer()

# File paths
INTENTS_FILE = "intents.json"
MODEL_FILE = "chatbot_model.pth"
DIMENSIONS_FILE = "dimensions.json"

if not os.path.exists(INTENTS_FILE):
    raise FileNotFoundError(f"{INTENTS_FILE} not found.")

with open(INTENTS_FILE, "r") as f:
    intents = json.load(f)

# -------------------
# Preprocessing
# -------------------
words = []
classes = []
documents = []

for intent in intents["intents"]:
    for pattern in intent["patterns"]:
        # Remove punctuation and special characters
        pattern_clean = re.sub(r'[^\w\s]', '', pattern)
        # Tokenize
        token_list = nltk.word_tokenize(pattern_clean)
        # Lowercase + lemmatize + remove empty
        token_list = [lemmatizer.lemmatize(w.lower()) for w in token_list if w.strip() != ""]

        words.extend(token_list)
        documents.append((token_list, intent["tag"]))

        if intent["tag"] not in classes:
            classes.append(intent["tag"])

# Remove duplicates & sort
words = sorted(set(words))
classes = sorted(set(classes))

print(f"✅ Total unique words for training: {len(words)}")
print(words)  # Debug

# -------------------
# Create training data
# -------------------
training = []
output_empty = [0] * len(classes)

for doc in documents:
    bag = [1 if word in doc[0] else 0 for word in words]
    output_row = list(output_empty)
    output_row[classes.index(doc[1])] = 1
    training.append((bag, output_row))

random.shuffle(training)
training = np.array(training, dtype=object)

X_train = torch.tensor(list(training[:, 0]), dtype=torch.float32)
y_train = torch.tensor(list(training[:, 1]), dtype=torch.float32)


# -------------------
# Neural Network
# -------------------
class ChatbotModel(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


model = ChatbotModel(len(words), len(classes))
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -------------------
# Training Loop
# -------------------
epochs = 200
for epoch in range(epochs):
    outputs = model(X_train)
    loss = criterion(outputs, torch.argmax(y_train, dim=1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 20 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# -------------------
# Save model + dimensions
# -------------------
torch.save(model.state_dict(), MODEL_FILE)
dimensions = {
    "input_size": len(words),
    "output_size": len(classes),
    "words": words,
    "classes": classes
}

with open(DIMENSIONS_FILE, "w") as f:
    json.dump(dimensions, f, indent=4)

print("✅ Training completed")
print(f"✅ {MODEL_FILE} created")
print(f"✅ {DIMENSIONS_FILE} created")
