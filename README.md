# 🛡️ Phishing Website Detection System

**Detect Threats. Protect Your Digital World.**

PhishingGuard is a machine learning-based phishing website detection system designed to identify potentially harmful URLs and distinguish between legitimate, suspicious, and phishing websites.

With an intelligent detection approach, the system helps users evaluate URL security and gain insights into potential online threats.

---

## ✨ Features

- 🔍 **URL Detection** — Analyze URLs and identify potential phishing threats.
- 🤖 **Machine Learning** — Classify URLs using a trained machine learning model.
- 🟢 **Legitimate Detection** — Identify potentially safe and legitimate URLs.
- 🟡 **Suspicious Detection** — Flag URLs that require additional attention.
- 🔴 **Phishing Detection** — Identify potentially malicious and fraudulent URLs.
- 📂 **Dataset Training** — Train the detection model using custom CSV datasets.
- 📊 **Probability Analysis** — Display phishing probability and classification results.

## 🚀 Installation & Usage

**Requirements:** Windows Command Prompt and Python 3.10+

1. Clone or download the project.
2. Open the project folder in Command Prompt.
3. Create and activate a virtual environment.
4. Install the required dependencies.
5. Launch the application.

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python phishingguard.py
```

## 📊 Dataset & Model Training

The system supports CSV datasets containing the following columns:

| Column | Description |
|---|---|
| `url` | Website URL to analyze |
| `label` or `type` | URL classification label |

**Accepted Labels:**

- 🟢 `legitimate`, `benign`, `good`
- 🔴 `phishing`, `bad`
- 🟡 `suspicious`

Unsupported labels and rows are ignored.

The dataset includes `url` and `type` columns and can be imported directly through the application.

**To train the model:**

1. Open the **Model** section.
2. Click **Train with Dataset CSV**.
3. Select your dataset file.
4. Start the training process.

**Note:** Numeric labels are not accepted because different datasets may assign different meanings to `0` and `1`.

## 🎯 Classification Logic

If the training dataset does not contain any `suspicious` samples, the system uses the following probability range to identify suspicious URLs:

| Phishing Probability | Classification |
|---|---|
| Below 35% | Legitimate |
| 35% – 70% | Suspicious |
| Above 70% | Phishing |

## ⚠️ Limitations & Security Considerations

- **Prediction Accuracy:** Machine learning predictions are estimates, not security guarantees.
- **No URL Visiting:** URLs are never visited during detection.
- **Dataset Quality:** Model performance depends heavily on the quality and diversity of the training dataset.
- **Source Bias:** Check your dataset for formatting bias. For example, if only one class contains `http://` or `www.`, the model may learn URL formatting patterns instead of actual phishing characteristics.
- **Real-World Reliability:** High test accuracy does not necessarily indicate reliable performance against previously unseen phishing URLs.

---

## 👨‍💻 Developer

<p align="center">
  <b>Zabir Hasan</b>
  <br />
  Python Developer | Machine Learning Enthusiast
  <br />
  🌐 <a href="https://www.zabirhasan.com">www.zabirhasan.com</a>
</p>
