import re
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv("dummy_tickets.csv", encoding="utf-8")

print("=" * 60)
print("AUTO EMAIL / TICKET CATEGORIZER")
print("=" * 60)

print("\nTotal tickets:", len(df))

print("\nCategory counts:")
print(df["department"].value_counts())


# ============================================================
# 2. TEXT PREPROCESSING
# ============================================================

stop_words = set(ENGLISH_STOP_WORDS)


def clean_text(text):
    text = str(text).lower()

    # Remove numbers, punctuation and special characters
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Remove stopwords
    words = [
        word
        for word in text.split()
        if word not in stop_words
    ]

    return " ".join(words)


df["clean_ticket"] = df["ticket"].apply(clean_text)


# ============================================================
# 3. INPUT AND TARGET
# ============================================================

X = df["clean_ticket"]
y = df["department"]


# ============================================================
# 4. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining tickets:", len(X_train))
print("Testing tickets :", len(X_test))


# ============================================================
# 5. TF-IDF + LOGISTIC REGRESSION
# ============================================================

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2)
        )
    ),

    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )
])


# ============================================================
# 6. TRAIN MODEL
# ============================================================

model.fit(X_train, y_train)

print("\nModel training completed!")


# ============================================================
# 7. MODEL EVALUATION
# ============================================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ============================================================
# 8. CONFUSION MATRIX
# ============================================================

labels = [
    "BILLING",
    "GENERAL",
    "HR",
    "TECHNICAL"
]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

disp.plot()

plt.title("Ticket Categorizer - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=150
)

plt.show()


# ============================================================
# 9. PRIORITY FUNCTION
# ============================================================

def get_priority(ticket):

    urgent_words = [
        "urgent",
        "critical",
        "down",
        "not working",
        "failed",
        "failure",
        "crash",
        "crashed"
    ]

    ticket_lower = ticket.lower()

    for word in urgent_words:

        if word in ticket_lower:
            return "URGENT"

    return "NORMAL"


# ============================================================
# 10. FIVE NEW UNSEEN TICKETS
# ============================================================

new_tickets = [

    "My card was charged but I did not receive the invoice",

    "The login API is returning an internal server error",

    "How many vacation days do I have left this year?",

    "Where can I read the product documentation?",

    "The payment page is not working when I subscribe"

]


# Clean new tickets

new_clean_tickets = [
    clean_text(ticket)
    for ticket in new_tickets
]


# Predict categories

predictions = model.predict(
    new_clean_tickets
)


# Get probabilities

probabilities = model.predict_proba(
    new_clean_tickets
)


# ============================================================
# 11. LIVE ROUTING PREVIEW
# ============================================================

print("\n" + "=" * 60)
print("LIVE ROUTING PREVIEW")
print("=" * 60)


for ticket, prediction, probability in zip(
    new_tickets,
    predictions,
    probabilities
):

    confidence = max(probability) * 100

    priority = get_priority(ticket)


    # Human review if confidence < 60%

    if confidence < 60:

        route = "NEEDS HUMAN REVIEW"

    else:

        route = prediction


    print("\nTicket     :", ticket)

    print("Category   :", prediction)

    print(f"Confidence : {confidence:.2f}%")

    print("Priority   :", priority)

    print("Route      :", route)


# ============================================================
# 12. INTERACTIVE LIVE TICKET ROUTER
# ============================================================

print("\n" + "=" * 60)
print("INTERACTIVE LIVE ROUTER")
print("=" * 60)

print("Type a new ticket and press Enter.")

print("Type 'exit' to stop.")


while True:

    ticket = input("\nIncoming ticket: ").strip()


    if ticket.lower() == "exit":

        print("Program ended.")

        break


    if not ticket:

        print("Please enter a ticket.")

        continue


    cleaned_ticket = clean_text(ticket)


    if not cleaned_ticket:

        print("No usable text found.")

        print("Route: NEEDS HUMAN REVIEW")

        continue


    prediction = model.predict(
        [cleaned_ticket]
    )[0]


    probability = model.predict_proba(
        [cleaned_ticket]
    )[0]


    confidence = max(probability) * 100


    priority = get_priority(ticket)


    if confidence < 60:

        route = "NEEDS HUMAN REVIEW"

    else:

        route = prediction


    print("\nCategory   :", prediction)

    print(f"Confidence : {confidence:.2f}%")

    print("Priority   :", priority)

    print("Route      :", route)