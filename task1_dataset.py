import pandas as pd
import random
from itertools import product
from sklearn.model_selection import train_test_split
random.seed(42)
categories = {
    "billing": [
        "incorrect invoice", "refund request", "duplicate payment",
        "payment failed", "unexpected charge", "tax issue",
        "subscription fee", "payment confirmation", "invoice missing",
        "billing error"
    ],
    "technical": [
        "login error", "website not loading", "application crashing",
        "password reset issue", "slow performance", "server error",
        "software bug", "email not working", "page not responding",
        "system failure"
    ],
    "account": [
        "account locked", "update profile", "change email address",
        "delete account", "account verification", "profile information",
        "two factor authentication", "username issue",
        "account access", "registration problem"
    ],
    "delivery": [
        "package delayed", "wrong delivery address", "missing package",
        "delivery status", "damaged package", "late shipment",
        "tracking not updated", "delivery confirmation",
        "courier problem", "package not received"
    ],
    "order": [
        "cancel order", "modify order", "wrong product",
        "order confirmation", "missing item", "return product",
        "exchange request", "order status", "product unavailable",
        "order processing"
    ]
}
priority_messages = {
    "low": [
        "I have a small question about this issue",
        "Please help me when possible",
        "There is no immediate rush",
        "I would appreciate your assistance"
    ],
    "medium": [
        "I need help resolving this issue soon",
        "Please look into this problem",
        "This issue is affecting my work",
        "I am waiting for a solution"
    ],
    "high": [
        "This is extremely urgent",
        "I need an immediate solution",
        "Please resolve this as soon as possible",
        "This problem is causing serious trouble"
    ]
}
contexts = [
    "I contacted customer support",
    "I noticed this while using the service",
    "I need assistance with my request",
    "I am facing this problem today"
]
rows = []
for category, issues in categories.items():
    for priority, messages in priority_messages.items():
        combinations = list(product(issues, messages, contexts))
        selected = random.sample(combinations, 40)

        for issue, message, context in selected:
            text = f"{context}. {issue}. {message}."
            rows.append({
                "text": text,
                "category": category,
                "priority": priority
            })
df = pd.DataFrame(rows)
df["text"] = df["text"].str.lower().str.strip()
df["text"] = df["text"].str.replace(r"\s+", " ", regex=True)
df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
print("Dataset Shape:", df.shape)
print("\nCategory Distribution:")
print(df["category"].value_counts())
print("\nPriority Distribution:")
print(df["priority"].value_counts())
print("\nCategory and Priority Distribution:")
print(pd.crosstab(df["category"], df["priority"]))
df["stratify_label"] = df["category"] + "_" + df["priority"]
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["stratify_label"]
)
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["stratify_label"]
)
train_df = train_df.drop(columns=["stratify_label"])
val_df = val_df.drop(columns=["stratify_label"])
test_df = test_df.drop(columns=["stratify_label"])
df.to_csv("data/tickets.csv", index=False)
train_df.to_csv("data/train.csv", index=False)
val_df.to_csv("data/validation.csv", index=False)
test_df.to_csv("data/test.csv", index=False)
print("\nDataset Split:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))