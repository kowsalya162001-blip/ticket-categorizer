# Auto Email / Ticket Categorizer

## Files
- `ticket_categorizer.py` - complete NLP classification application
- `dummy_tickets.csv` - 60-row labeled dummy dataset
- `requirements.txt` - required Python packages

## Categories
BILLING, TECHNICAL, HR, GENERAL

## Run
```bash
pip install -r requirements.txt
python ticket_categorizer.py
```

The program performs text cleaning, TF-IDF feature extraction, Logistic Regression classification,
accuracy/precision/recall/F1 evaluation, confusion matrix generation, confidence scoring,
a 60% human-review threshold, priority tagging, five unseen-ticket predictions, and an
interactive live routing preview.

## Model choice
TF-IDF converts ticket text into numerical features. Logistic Regression is a fast and
effective baseline for small multi-class text-classification datasets.

## Edge-case handling
If prediction confidence is below 60%, the ticket is routed to `NEEDS HUMAN REVIEW`
instead of being automatically assigned.
