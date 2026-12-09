# College FAQ Chatbot

An NLP-based FAQ chatbot that answers common college questions (admissions, fees, exams, BCA guidelines and more) by matching the user's question with the most similar FAQ using **TF-IDF** and **cosine similarity**.

> **CodeAlpha AI Internship – Task 02: Chatbot for FAQs**

> ⚠️ **All FAQ answers in this project are *sample information*.** They are not real college data. Always verify details with your college's official website, notice board or office. See the [Disclaimer](#-disclaimer).

---

## 📌 Project Overview

The College FAQ Chatbot lets a student type a question in plain English, such as *"I want to join BCA. What should I do?"*, and returns the best-matching answer from a collection of FAQs. It works from the command line and also has a simple Tkinter chat window.

It is a **classic NLP project**: it does **not** use a trained AI model, a large language model, or a real college database. Matching is done with TF-IDF vectors and cosine similarity from scikit-learn, after the text is cleaned with NLTK.

## ❓ Problem Statement

Students ask the same questions again and again: how to apply, which documents are needed, how to pay fees, how to check results, what the attendance rules are. College staff spend time answering them, and students wait for replies or search through notices. An FAQ chatbot can give instant answers to these repeated questions at any time.

## 🎯 Project Objectives

- Collect FAQs (questions and answers) for a topic. Here the topic is a college.
- Preprocess text using NLP techniques (tokenization, stopword removal, lemmatization).
- Match a user's question to the most similar FAQ using TF-IDF and cosine similarity.
- Return the best answer, and a polite fallback message when no FAQ is relevant.
- Provide a simple user interface (command line and Tkinter chat window).

## ✨ Key Features

- **50 sample FAQs** across 12 categories: Admissions, Eligibility, Courses, Fees, Examinations, Results, Scholarships, Attendance, Library, Hostel, Facilities and **BCA**.
- **BCA-specific FAQs:** joining BCA, guidelines, syllabus, internal assessments, assignment submission, practical exams, attendance and projects.
- **Alternative question phrasings:** each FAQ can list other ways to ask the same thing.
- **NLTK preprocessing:** lowercase, tokenization, stopword removal and lemmatization, plus a small synonym list (for example, *join / enrol / register → admission*).
- **Spelling tolerance:** simple correction for common typos such as *"scholership"* or *"hostle"*.
- **Reliable confidence checks:** a similarity threshold plus extra checks so unrelated questions (such as *"Write a Python program"*) get the fallback response instead of a wrong answer.
- **BCA context handling:** BCA answers are only returned when the question is clearly about BCA, either by wording or because the user asked about BCA a moment ago.
- **Similarity scores are capped at 1.0.**
- **Two interfaces:** command-line chat and a Tkinter window with quick topic buttons, Send and Clear.
- **Built-in self-test** (`--test`) that shows expected and actual results.
- **Clear sample-information labels** on every answer.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| **Python 3** | Programming language |
| **NLTK** | Tokenization, stopword removal, lemmatization |
| **Scikit-learn** | TF-IDF vectorizer and cosine similarity |
| **TF-IDF** | Turns text into weighted word vectors |
| **Cosine Similarity** | Measures how close the question is to each FAQ |
| **Tkinter** | Optional graphical chat window (included with Python on Windows) |

NumPy is also used, and it is installed automatically with scikit-learn.

## ⚙️ How the Chatbot Works

```mermaid
flowchart TD
    A[User types a question] --> B[Preprocess with NLTK<br/>lowercase, tokenize, remove stopwords, lemmatize, synonyms]
    B --> C[Correct simple spelling mistakes]
    C --> D[Convert to a TF-IDF vector]
    D --> E[Compare with every FAQ question and alternative phrasing<br/>using cosine similarity]
    E --> F{Confidence checks passed?}
    F -- Yes --> G[Show the best FAQ answer<br/>labelled as sample information]
    F -- No --> H[Show the fallback message]
```

In simple steps:

1. **Collect FAQs:** each FAQ has a category, a question, a sample answer and optional alternative questions.
2. **Preprocess:** text is lowercased, split into words, stopwords (such as *the, is, a*) are removed, and words are reduced to their base form (*examinations → exam*).
3. **Vectorize:** TF-IDF gives higher weight to words that are important and rare, such as *scholarship*, and lower weight to common ones.
4. **Match:** cosine similarity compares the user's question with every FAQ question and alternative phrasing. The **question similarity is the main factor**. The answer text only has a small influence.
5. **Check confidence:** the best FAQ is shown only if the score passes the threshold and a few extra checks (see below). Otherwise the fallback message is shown.

### Confidence checks (to avoid wrong answers)

| Check | What it prevents |
|---|---|
| Off-topic check (too many unknown words) | "Write a Python program", "Tell me a joke" |
| Very general words only | A single word like "guidelines" |
| Similarity threshold (`0.30`) | Weak matches |
| Minimum question match (`0.20`) | FAQs that win only because of words in their *answer* |
| Word coverage | FAQs that contain only one word of a longer question |
| BCA context rule | "How do I submit my assignments?" returning a BCA answer without any BCA context |

## 📁 Project Folder Structure

```
CodeAlpha_FAQChatbot/
├── faq_chatbot.py      # Chatbot: FAQs, NLP, matching, CLI, GUI, self-test
├── requirements.txt    # Python packages (nltk, scikit-learn)
├── README.md           # Project documentation
└── screenshots/        # (optional) add your own screenshots here
```

## 📦 Installation Requirements

- **Python 3.9 or newer** (check with `python --version`)
- **Internet connection on the first run**, so NLTK can download its small language data files automatically
- Python packages listed in `requirements.txt`:

```
nltk
scikit-learn
```

## 🪟 Step-by-Step Setup on Windows

**1. Install Python**
Download Python from [python.org/downloads](https://www.python.org/downloads/). During installation, tick **"Add Python to PATH"**. Tkinter is installed along with it.

**2. Check Python**
Open **Command Prompt** and run:
```
python --version
```
You should see a version such as `Python 3.12.x`. If `python` is not found, try `py --version`.

**3. Get the project**
Download the project folder (or clone the repository) and put it somewhere easy, for example your Desktop:
```
git clone https://github.com/<your-username>/CodeAlpha_FAQChatbot.git
```

**4. Open the project folder in Command Prompt**
```
cd Desktop\CodeAlpha_FAQChatbot
```

**5. (Optional but recommended) Create a virtual environment**
```
python -m venv venv
venv\Scripts\activate
```
*(Use Command Prompt for this. In PowerShell, activation may be blocked by the execution policy.)*

**6. Install the requirements**
```
pip install -r requirements.txt
```

**7. Run the chatbot** (see the next section).

## ▶️ Running the Chatbot

**Command-line chatbot**
```
python faq_chatbot.py
```
Type a question and press Enter. Type `help` for example questions and `quit` to exit.

**Graphical chat window (Tkinter)**
```
python faq_chatbot.py --gui
```
Type a question and press **Enter** or click **Send**. Click a **quick topic button** (Admissions, Fees, Exams, Results, Scholarships, Attendance, Library, Hostel, BCA) to ask a sample question. Click **Clear** to empty the chat.

**Self-test** (shows expected vs. actual matches for 34 test questions)
```
python faq_chatbot.py --test
```

## 💬 Sample Questions and Example Responses

| You ask | Matched FAQ | Result |
|---|---|---|
| How can I pay my college fees? | Fees: How can I pay my college fees? | ✅ Answer |
| What are the library timings? | Library: What are the library timings? | ✅ Answer |
| I was absent for an exam. What should I do? | Examinations: What happens if I miss an exam? | ✅ Answer |
| Where can I get my marksheet? | Results: How can I get my marksheet or degree certificate? | ✅ Answer |
| I want to join BCA. What should I do? | BCA: How can I join BCA? | ✅ Answer |
| What is the BCA syllabus? | BCA: What is the BCA syllabus? | ✅ Answer |
| What scholership are availible? *(typos)* | Scholarships: What scholarships are available for students? | ✅ Answer |
| How do I submit my assignments? | – | ❌ Fallback (no course given) |
| Write a Python program | – | ❌ Fallback |
| What is the weather today? | – | ❌ Fallback |

**Example conversation**

```
You: What are the library timings?
Bot: [Sample information] Library timings differ by college and may change during exams.
     They are displayed at the library entrance. Please check the official college website,
     notice board or office for the actual details.
     (matched FAQ -> Library: What are the library timings? | similarity: 1.00)

You: What is the BCA syllabus?
Bot: [Sample information] The BCA syllabus is usually issued semester-wise by the university
     or department and lists theory papers, practical papers and the project. It is available
     on the official website or from the department office. Please check the official college
     website, notice board or office for the actual details.
     (matched FAQ -> BCA: What is the BCA syllabus? | similarity: 1.00)

You: How do I submit my assignments?        <- follows a BCA question, so BCA is understood
Bot: [Sample information] BCA assignments are usually submitted to the subject teacher, in hard
     copy or online, by the deadline announced in class. ...
     (matched FAQ -> BCA: How do I submit assignments in BCA? | similarity: 0.73)

You: Write a Python program
Bot: Sorry, I couldn't find a matching answer for that. Try rephrasing, or ask about admissions,
     fees, exams, results, scholarships, attendance, library, hostel or facilities. For anything
     else, please contact the college office.
```

## 🖼️ Screenshots

> 📷 **Placeholders:** replace these with your own screenshots. Save the images in a `screenshots/` folder and keep the file names below, or update the paths.

| Command-line chatbot | Tkinter chat window |
|---|---|
| ![CLI screenshot placeholder](screenshots/cli_chatbot.png) | ![GUI screenshot placeholder](screenshots/gui_chatbot.png) |
| *Add a screenshot of `python faq_chatbot.py`* | *Add a screenshot of `python faq_chatbot.py --gui`* |

| Self-test output |
|---|
| ![Self-test screenshot placeholder](screenshots/self_test.png) |
| *Add a screenshot of `python faq_chatbot.py --test`* |

## ⚠️ Limitations

- **Not an AI language model.** It only matches questions to a fixed FAQ list. It cannot reason, hold a real conversation or answer questions that are not in the FAQs.
- **Sample data only.** The FAQs are generic examples, not a real college's rules, fees, dates or contact details.
- **Keyword-based understanding.** TF-IDF compares words, not meaning. Unusual wording can still fail. The fix is to add more alternative phrasings to the FAQ list.
- **Simple spelling correction.** It fixes small typos for words that appear in the FAQs, but not every mistake.
- **English only.**
- **Short memory.** The bot only remembers that you were talking about BCA for the next few questions.
- **One answer per question.** It does not combine information from several FAQs.
- The Tkinter window was designed to be simple, so it has no message history saving or advanced styling.

## 🚀 Future Improvements

- Replace the sample FAQs with a college's verified FAQ data (for example from a CSV or JSON file).
- Add more programmes (BBA, B.Com, MCA, etc.) using the same programme-specific mechanism as BCA.
- Use word embeddings or sentence-transformer models for better understanding of meaning.
- Show "Did you mean…?" suggestions when confidence is low.
- Add a web interface (Flask or Streamlit) and deploy it online.
- Add multilingual support (for example Hindi).
- Let admins add or edit FAQs without changing the code.
- Save chat history and collect feedback on answers.

## 📜 Disclaimer

All college information in this project is **sample information** created only for learning and demonstration. It does **not** represent any real college's admission process, fees, dates, attendance percentages, exam rules, scholarships, contact details or other policies. Users must **verify all official details** on the college's official website, notice board or office. The author is not responsible for decisions made using this sample data.

## 🎓 Internship Information

This project was developed for the **CodeAlpha AI Internship – Task 02: Chatbot for FAQs**.

Task requirements covered:

- ✅ Collect FAQs related to a topic (college)
- ✅ Preprocess the text using NLP libraries (NLTK: tokenize, clean, lemmatize)
- ✅ Match user questions with the most similar FAQ using cosine similarity
- ✅ Display the best matching answer as a chatbot response
- ✅ Optional: simple chat UI (Tkinter)

---

**Author**:Darshan Basavant Kavale

- GitHub: [Darshan-Kavale](https://github.com/Darshan-Kavale)
- LinkedIn: [Darshan Kavale](https://linkedin.com/in/darshan-kavale-1524ab375)

**Internship:** CodeAlpha AI Internship
**Task:** Task 02 – Chatbot for FAQs
