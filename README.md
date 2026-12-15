## Task 1 – Dataset Preparation

### Dataset Description
Created a synthetic customer support ticket dataset containing **600 tickets**.

Each ticket contains three columns:
- `text` – Customer support issue description.
- `category` – Ticket category.
- `priority` – Ticket priority.

### Dataset Source
The dataset was generated using manually created customer support ticket templates for educational purposes. It does not contain real customer information.

### Categories
- Billing: 120 tickets
- Technical: 120 tickets
- Account: 120 tickets
- Delivery: 120 tickets
- Order: 120 tickets

### Priority Distribution
- Low: 200 tickets
- Medium: 200 tickets
- High: 200 tickets

### Data Preprocessing
- Converted text into lowercase.
- Removed leading and trailing spaces.
- Removed duplicate tickets.
- Checked category and priority class distributions.

### Dataset Splitting
Used stratified splitting to maintain balanced category and priority combinations.

- Training: 420 rows (70%)
- Validation: 90 rows (15%)
- Testing: 90 rows (15%)

### Generated Files
- `data/tickets.csv`
- `data/train.csv`
- `data/validation.csv`
- `data/test.csv`
- `task1_dataset.py`
- `requirements.txt`