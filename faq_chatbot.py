"""
College FAQ Chatbot
-------------------
CodeAlpha AI Internship - Task 02: Chatbot for FAQs

A beginner-friendly FAQ chatbot built with classic NLP (no trained AI model).
It matches the user's question with the most similar FAQ using
TF-IDF vectors and cosine similarity.

IMPORTANT: All FAQ answers in this file are SAMPLE information only.
They do NOT contain real fees, dates, attendance percentages, contact details
or policies of any college. Replace the FAQS list with your own college's
official details before real use.

Pipeline
1. Collect FAQs (category, question, answer, optional alternative phrasings)
2. Preprocess text with NLTK (lowercase, tokenize, remove stopwords, lemmatize,
   plus a small synonym list and spelling correction)
3. Match the user's question with the most similar FAQ
   (TF-IDF + cosine similarity, plus confidence checks - see FAQChatbot)
4. Display the best answer (or a fallback if the match is not reliable)
5. Optional: chat window with Tkinter

Install:    pip install nltk scikit-learn
Run CLI:    python faq_chatbot.py
Run GUI:    python faq_chatbot.py --gui
Self-test:  python faq_chatbot.py --test
"""

import difflib
import re
import sys

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BOT_NAME = "College FAQ Chatbot"

SAMPLE_LABEL = "[Sample information]"
SAMPLE_NOTE = ("Please check the official college website, notice board or "
               "office for the actual details.")

# --------------------------------------------------------------------------
# 1. Collect FAQs
#    Each entry is:  (category, question, sample answer, [alternative questions])
#    The 4th item (alternative phrasings) is OPTIONAL. Adding different ways
#    people might ask the same thing makes matching much more accurate.
#    All answers are GENERIC SAMPLES. No real fees, dates, percentages or contacts.
# --------------------------------------------------------------------------
FAQS = [
    # ---------------- Admissions ----------------
    ("Admissions", "How can I apply for admission?",
     "Admission is usually applied for through the college's official application form, "
     "either online or at the admission office.",
     ["How do I get admission?", "What is the admission process?"]),
    ("Admissions", "What documents are required or needed for admission?",
     "Colleges commonly ask for previous marksheets, an ID proof, passport-size photographs, "
     "a transfer certificate and a category certificate if applicable.",
     ["Which documents do I need to submit for admission?"]),
    ("Admissions", "What is the last date to apply for admission?",
     "Admission dates change every year and are not listed in this sample. "
     "The college announces them in its admission notice.",
     ["When does admission close?", "What is the admission deadline?"]),
    ("Admissions", "Is there an entrance exam or merit list for admission?",
     "Some courses admit students on merit lists and others use entrance exams. "
     "The method depends on the course and the college's rules."),
    ("Admissions", "How can I check my admission application status?",
     "Application status is usually shown on the college admission portal or "
     "confirmed by the admission office."),

    # ---------------- Eligibility ----------------
    ("Eligibility", "What is the eligibility criteria for undergraduate courses?",
     "Undergraduate courses usually require completion of higher secondary (12th) education "
     "with the minimum marks set by the college or university.",
     ["Who can join B.A., B.Sc., B.Com. or B.Tech?",
      "What marks are needed to join a degree course?"]),
    ("Eligibility", "What is the eligibility criteria for postgraduate courses?",
     "Postgraduate courses usually require a relevant bachelor's degree with the minimum "
     "marks set by the college or university.",
     ["Who can join M.A., M.Sc., M.Com. or MBA?",
      "Which degree is needed for a master's course?"]),
    ("Eligibility", "Can students from other boards or states apply?",
     "Many colleges accept students from other boards and states, subject to "
     "equivalence rules and the admission guidelines.",
     ["Do you accept students from other states?", "Can outside state students apply?"]),
    ("Eligibility", "Is there any reservation or quota in admission?",
     "Colleges generally follow government and university rules on reserved categories "
     "and quotas. The exact seats are published in the admission notice."),

    # ---------------- Courses ----------------
    ("Courses", "What courses does the college offer?",
     "Colleges typically offer undergraduate and postgraduate programmes in streams such as "
     "arts, science, commerce or engineering. See the college prospectus for the real list.",
     ["Which programmes are available?", "List of courses available"]),
    ("Courses", "What is the duration of the undergraduate programme?",
     "The duration depends on the course and university rules. "
     "It is mentioned in the course details of the prospectus.",
     ["How many years is a degree course?"]),
    ("Courses", "Can I change my course or branch after admission?",
     "Course changes are usually allowed only within a limited period and subject to "
     "seat availability and college approval."),
    ("Courses", "Does the college offer certificate or add-on courses?",
     "Many colleges offer short certificate or skill-based add-on courses "
     "alongside regular degree programmes."),

    # ---------------- Fees ----------------
    ("Fees", "What is the fee structure of the college?",
     "The fee structure differs by course and category. Actual amounts are not given in this "
     "sample. They are published by the college accounts office.",
     ["How much are the fees?", "What are the course fees?"]),
    ("Fees", "How can I pay my college fees?",
     "Fees are usually paid online through the college portal or at the accounts office, "
     "and a receipt is issued after payment.",
     ["How do I pay fees online?", "What is the fee payment process?"]),
    ("Fees", "Is there a late fee penalty for delayed payment?",
     "Many colleges charge a late fee if payment is made after the due date. "
     "Check the fee notice for the actual rule."),
    ("Fees", "Is the fee refundable if I withdraw my admission?",
     "Refund rules depend on the college policy and the withdrawal date. "
     "Contact the accounts office before withdrawing.",
     ["Can I get my money back if I leave the college?", "What is the fee refund policy?"]),

    # ---------------- Examinations ----------------
    ("Examinations", "When are the semester exams held?",
     "Exam schedules are released in the academic calendar or exam timetable. "
     "Dates are not provided in this sample.",
     ["What is the exam timetable?", "When do the exams start?"]),
    ("Examinations", "How do I get my hall ticket or admit card?",
     "Hall tickets are usually available on the student portal or from the examination "
     "section before the exams begin.",
     ["Where can I download my hall ticket?"]),
    ("Examinations", "What is the exam pattern and marking scheme?",
     "Exam patterns usually include internal assessment and end-semester exams. "
     "The exact marking scheme is given in the course syllabus."),
    ("Examinations", "What happens if I miss an exam?",
     "Missing an exam may require a written application with a valid reason. "
     "Colleges decide on makeup exams case by case.",
     ["Can I take a makeup exam if I was absent?",
      "I was absent for an exam. What should I do?",
      "What if I missed my exam?"]),

    # ---------------- Results ----------------
    ("Results", "How can I check my exam results?",
     "Results are normally published on the college or university website "
     "and on the student portal.",
     ["Where can I see my results?", "When will results be declared?"]),
    ("Results", "How do I apply for re-evaluation or revaluation of my paper?",
     "Students can usually apply for re-evaluation within a short window after results are "
     "declared by submitting a form and fee at the examination section.",
     ["How can I recheck my answer sheet?", "Can I challenge my marks?"]),
    ("Results", "How can I get my marksheet or degree certificate?",
     "Marksheets and degree certificates are issued by the examination section or the "
     "university. Collection rules are given in the official notice.",
     ["Where can I get my marksheet?", "How do I collect my degree certificate?"]),

    # ---------------- Scholarships ----------------
    ("Scholarships", "What scholarships are available for students?",
     "Colleges may support merit-based, need-based and government scholarships. "
     "Available schemes are announced by the scholarship cell.",
     ["Are there any scholarships?"]),
    ("Scholarships", "How do I apply for a scholarship?",
     "Scholarship applications are usually submitted through an online portal or the "
     "scholarship office before the announced deadline."),
    ("Scholarships", "What documents are needed for a scholarship application?",
     "Common documents include marksheets, an income certificate, a category certificate, "
     "an ID proof and bank account details."),

    # ---------------- Attendance ----------------
    ("Attendance", "What is the minimum attendance required?",
     "Colleges and universities set a minimum attendance percentage to appear in exams. "
     "The exact figure is in the college rules.",
     ["How much attendance is needed?", "What is the attendance rule?"]),
    ("Attendance", "What if my attendance is short?",
     "Students with short attendance may need to apply with a valid reason, such as "
     "illness, and the college decides whether to allow condonation.",
     ["What happens if I have low attendance?"]),
    ("Attendance", "How can I check my attendance record?",
     "Attendance is usually shown on the student portal or can be checked "
     "with the class teacher or department office."),

    # ---------------- Library ----------------
    ("Library", "What are the library timings?",
     "Library timings differ by college and may change during exams. "
     "They are displayed at the library entrance.",
     ["When is the library open?"]),
    ("Library", "How many books can I borrow from the library?",
     "Borrowing limits depend on the library rules and the student's course level. "
     "Ask the librarian for the actual limit.",
     ["What is the book borrowing limit?", "Can I borrow books from the library?"]),
    ("Library", "Can I access the digital library and e-resources?",
     "Many college libraries provide e-books, journals and online databases to "
     "students using their login credentials."),
    ("Library", "Is there a fine for returning library books late?",
     "Libraries commonly charge a small fine for late returns. "
     "The fine amount is set by the library rules."),

    # ---------------- Hostel ----------------
    ("Hostel", "Does the college provide hostel accommodation?",
     "Some colleges provide separate hostels for boys and girls, subject to seat availability. "
     "Check with the hostel office.",
     ["Is there a hostel facility?", "Can I stay in the college hostel?",
      "Does the college provide hostel facilities?"]),
    ("Hostel", "How do I apply for a hostel room?",
     "Hostel applications are usually made on a form from the hostel office or college "
     "portal after admission is confirmed."),
    ("Hostel", "What are the hostel rules and timings?",
     "Hostels have rules on entry and exit timings, visitors and conduct. "
     "The rule book is given to residents at joining."),

    # ---------------- College facilities ----------------
    ("Facilities", "What facilities are available on campus?",
     "Typical campus facilities include classrooms, laboratories, a library, a canteen, "
     "sports grounds and Wi-Fi. See the prospectus for the real list.",
     ["Does the college have wifi and a canteen?", "Are there labs and sports grounds?"]),
    ("Facilities", "Does the college have a placement cell?",
     "Many colleges have a placement cell that organises training sessions and "
     "recruitment drives. Ask the cell for details.",
     ["How are placements and jobs handled?"]),
    ("Facilities", "Is there a transport or bus facility for students?",
     "Some colleges run buses on fixed routes for a fee. Routes and availability "
     "are announced by the college.",
     ["Is there a bus service for students?", "Does the college have transport?"]),
    ("Facilities", "Does the college have sports and extracurricular activities?",
     "Colleges commonly offer sports teams, cultural clubs, NSS or NCC units and student "
     "societies. Details are available from the student affairs office."),
    ("Facilities", "How can I contact the college office?",
     "Contact details are not included in this sample. "
     "Please use the official college website or notice board.",
     ["What is the phone number or email of the college?",
      "Where is the college office located?"]),

    # ---------------- BCA (sample programme-specific FAQs) ----------------
    ("BCA", "How can I join BCA?",
     "To join BCA, students usually check the eligibility criteria, fill in the admission "
     "application form, submit the required documents and pay the fees once selected. "
     "The exact steps, eligibility and dates are given in the official admission notice "
     "and are not specified in this sample.",
     ["I want to join BCA. What should I do?", "How do I take admission in BCA?",
      "BCA admission process", "What is the eligibility for BCA?",
      "How do I enroll in the BCA course?"]),
    ("BCA", "What are the guidelines for BCA students?",
     "BCA (Bachelor of Computer Applications) students are usually expected to follow the "
     "course regulations on attendance, internal assessments, assignment submission, "
     "practical examinations and projects. The detailed guidelines are given in the "
     "department handbook or syllabus booklet.",
     ["BCA course guidelines", "What rules should BCA students follow?",
      "BCA student rules and guidelines", "Tell me about the BCA course rules",
      "What are the rules for BCA?"]),
    ("BCA", "What is the BCA syllabus?",
     "The BCA syllabus is usually issued semester-wise by the university or department and "
     "lists theory papers, practical papers and the project. It is available on the "
     "official website or from the department office.",
     ["Where can I get the BCA syllabus?", "Which subjects are taught in BCA?",
      "BCA subjects list", "BCA course curriculum",
      "What subjects will I study in BCA?"]),
    ("BCA", "How are internal assessments conducted for BCA?",
     "Internal marks are usually based on items such as class tests, assignments, seminars "
     "and attendance. The exact components and weightage are set in the BCA regulations "
     "and are not specified in this sample.",
     ["What is the BCA internal assessment pattern?", "How are BCA internal marks calculated?",
      "BCA internal exams and class tests", "How are internal marks given in BCA?"]),
    ("BCA", "How do I submit assignments in BCA?",
     "BCA assignments are usually submitted to the subject teacher, in hard copy or online, "
     "by the deadline announced in class. Late submission rules are decided by the "
     "department and are not specified in this sample.",
     ["BCA assignment submission guidelines", "Where do I submit my BCA assignment?",
      "What is the deadline for BCA assignments?", "What if I submit a BCA assignment late?"]),
    ("BCA", "How are BCA practical examinations conducted?",
     "BCA practical exams are usually held in the computer lab and may include programs to "
     "be written and run, a lab record or journal, and a viva voce. The schedule and pattern "
     "are announced by the department.",
     ["BCA practical examination guidelines", "BCA lab exam pattern",
      "What should I carry for the BCA practical exam?", "How is the BCA lab viva conducted?",
      "How is the lab viva conducted?"]),
    ("BCA", "What are the attendance requirements for BCA students?",
     "BCA students usually need to meet a minimum attendance in theory and practical classes "
     "to be allowed to appear in exams. The exact percentage is not given in this sample "
     "and is stated in the college rules.",
     ["BCA minimum attendance", "How much attendance is required in BCA?",
      "BCA attendance shortage rules"]),
    ("BCA", "What are the BCA project guidelines?",
     "The BCA project is usually done in the final year under a faculty guide and includes a "
     "project report and a presentation or viva. Topic selection, report format and "
     "submission dates are given by the department.",
     ["How do I submit my BCA final year project?", "BCA project report format",
      "How do I choose a BCA project topic?", "BCA mini project rules",
      "What is the final year project report format?"]),
]

# --------------------------------------------------------------------------
# Matching settings (all explained so you can tune them)
# --------------------------------------------------------------------------
# Final score must be at least this much, otherwise the fallback is shown.
SIMILARITY_THRESHOLD = 0.30

# The question text itself must match at least this much. This stops an FAQ
# from winning only because its ANSWER shares a few common words with the user.
MIN_QUESTION_MATCH = 0.20

# Question similarity is the main factor; answer similarity is only a small help.
QUESTION_WEIGHT = 0.90
ANSWER_WEIGHT = 0.10

# Small bonus when the user mentions a topic keyword (e.g. "hostel").
# It is only added to FAQs that already match the question reasonably well,
# and the final score is always capped at 1.0.
CATEGORY_BOOST = 0.10
CATEGORY_KEYWORDS = {
    "BCA": {"bca"},
    "Admissions": {"admission"},
    "Eligibility": {"eligibility", "eligible"},
    "Courses": {"course", "program"},
    "Fees": {"fee"},
    "Examinations": {"exam", "hall", "ticket"},
    "Results": {"result", "marksheet", "revaluation"},
    "Scholarships": {"scholarship"},
    "Attendance": {"attendance"},
    "Library": {"library", "librarian", "book"},
    "Hostel": {"hostel"},
    "Facilities": {"canteen", "wifi", "bus", "placement", "transport", "sport"},
}

# If at least this share of the user's words is unknown to the FAQ vocabulary
# (e.g. "Write a Python program"), the question is treated as off-topic.
MAX_UNKNOWN_RATIO = 0.5

# The matched FAQ must contain at least this share of the user's words.
MIN_COVERAGE = 0.6

# Very general words that cannot choose an FAQ on their own
# (e.g. the single word "guidelines" is mapped to "rule").
GENERIC_WORDS = {"rule", "process", "detail", "information", "help"}

# Spelling correction: only words this similar to a known word are corrected.
SPELLING_CUTOFF = 0.8

# Programme-specific FAQs (like BCA) are only used when the programme is clear:
#   - the user mentions it ("words"), or uses a typical phrase ("phrases"), or
#   - the user mentioned it in one of the last few questions (chat context).
# So "How do I submit my assignments?" alone does NOT return a BCA answer,
# but it does right after the user asked about BCA.
PROGRAMME_CATEGORIES = {
    "BCA": {
        "words": {"bca"},
        "phrases": ["lab viva", "practical viva", "lab record", "mini project",
                    "final year project", "project report", "project topic"],
    },
}
CONTEXT_TURNS = 3  # how many follow-up questions keep the programme context
# Mentioning one of these clears the BCA context (different programme).
OTHER_PROGRAMME_WORDS = {"bba", "mba", "mca", "bcom", "mcom", "bsc", "msc",
                         "btech", "mtech", "llb", "bed"}

WELCOME_MESSAGE = (
    f"Hello! I'm the {BOT_NAME}.\n"
    "Ask me about admissions, eligibility, courses, BCA guidelines, fees, examinations, "
    "results, scholarships, attendance, library, hostel or college facilities.\n"
    f"Note: all answers are SAMPLE information, not real college data."
)

FALLBACK_MESSAGE = (
    "Sorry, I couldn't find a matching answer for that. "
    "Try rephrasing, or ask about admissions, fees, exams, results, scholarships, "
    "attendance, library, hostel or facilities. For anything else, please contact "
    "the college office."
)

# Quick-start questions used by the chat window buttons and the CLI 'help' command.
EXAMPLE_QUESTIONS = {
    "Admissions": "How can I apply for admission?",
    "Fees": "How can I pay my college fees?",
    "Exams": "How do I get my hall ticket or admit card?",
    "Results": "How can I check my exam results?",
    "Scholarships": "How do I apply for a scholarship?",
    "Attendance": "What is the minimum attendance required?",
    "Library": "What are the library timings?",
    "Hostel": "How do I apply for a hostel room?",
    "BCA": "What are the guidelines for BCA students?",
}


# --------------------------------------------------------------------------
# 2. Preprocess text  (NLTK: tokenize, stopwords, lemmatize + synonyms)
# --------------------------------------------------------------------------
def _setup_nltk():
    for pkg in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
        nltk.download(pkg, quiet=True)


_setup_nltk()
_lemmatizer = WordNetLemmatizer()

# NLTK English stopwords (keeping "not"/"no") plus a few words that appear in
# almost every college question and don't help tell FAQs apart.
_stop_words = set(stopwords.words("english")) - {"not", "no"}
_stop_words |= {"student", "students", "college", "please", "tell", "know",
                "want", "write"}

# Written-out forms are rewritten to ONE standard form BEFORE tokenizing.
_PHRASE_FIXES = [
    (r"\bb\.?\s?c\.?\s?a\b", " bca "),
    (r"(bachelor of )?computer applications?", " bca "),
    (r"mark\s*sheets?|grade\s*cards?", " marksheet "),
    (r"wi[\s-]?fi", " wifi "),
    (r"\bre[\s-]?(evaluation|valuation|check)\b|\brevaluation\b", " revaluation "),
    (r"time\s*tables?", " timetable "),
]

# Different words with the same meaning are mapped to one standard word AFTER
# lemmatizing. This is applied to the FAQs and to the user's question alike.
_SYNONYMS = {
    "examination": "exam",
    "join": "admission", "enroll": "admission", "enrol": "admission",
    "enrollment": "admission", "enrolment": "admission",
    "register": "admission", "registration": "admission",
    "application": "apply",
    "payment": "pay",
    "refundable": "refund",
    "schedule": "timetable",
    "curriculum": "syllabus",
    "laboratory": "lab",
    "guideline": "rule", "regulation": "rule", "policy": "rule",
    "submission": "submit",
    "requirement": "require",
    "absent": "miss", "absence": "miss",
    "tuition": "fee", "charge": "fee", "cost": "fee", "price": "fee",
    "programme": "program",
    "accommodation": "hostel",
}


def _normalize_word(token: str) -> str:
    """Lemmatize as a noun, then as a verb, then map synonyms."""
    word = _lemmatizer.lemmatize(token)
    word = _lemmatizer.lemmatize(word, pos="v")
    return _SYNONYMS.get(word, word)


def preprocess(text: str) -> str:
    """Lowercase -> fix phrases -> remove punctuation -> tokenize ->
    drop stopwords -> lemmatize -> map synonyms."""
    text = text.lower()
    for pattern, replacement in _PHRASE_FIXES:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in _stop_words and len(t) > 1]
    return " ".join(_normalize_word(t) for t in tokens)


# --------------------------------------------------------------------------
# 3. Match user question with most similar FAQ  (TF-IDF + cosine similarity)
# --------------------------------------------------------------------------
class FAQChatbot:
    """
    How matching works (beginner overview):
      a) Every question AND every alternative phrasing becomes a TF-IDF vector.
         Each FAQ's answer text (plus its category) also gets a vector.
      b) Spelling mistakes in the user's question are corrected using the
         words that appear in the FAQ questions.
      c) The corrected question is compared with all vectors (cosine similarity).
         For each FAQ:  score = 0.90 * (best matching question phrasing)
                              + 0.10 * (answer text similarity)
                              + small topic-keyword bonus   (capped at 1.0)
                              then scaled by how many of the user's words the FAQ contains
      d) Programme-specific FAQs (BCA) are only considered when the programme is
         clear from the question or from the last few questions.
      e) The best FAQ is returned only if ALL these confidence checks pass,
         otherwise the fallback message is shown:
            - fewer than 50% of the user's words are unknown (off-topic check)
            - the question is not made only of very general words (GENERIC_WORDS)
            - combined score >= SIMILARITY_THRESHOLD
            - question match >= MIN_QUESTION_MATCH
            - the FAQ contains >= MIN_COVERAGE of the user's words
    """

    def __init__(self, faqs=FAQS, threshold=SIMILARITY_THRESHOLD):
        self.threshold = threshold
        self.context = {}  # programme category -> follow-up questions left

        # Normalise every entry to (category, question, answer, alternatives)
        self.faqs = []
        for entry in faqs:
            category, question, answer = entry[0], entry[1], entry[2]
            alternatives = list(entry[3]) if len(entry) > 3 else []
            self.faqs.append((category, question, answer, alternatives))

        # One row per question phrasing (original + alternatives)
        phrasing_texts, self.phrasing_owner = [], []
        self.faq_vocab = [set() for _ in self.faqs]  # words used by each FAQ
        for index, (category, question, answer, alternatives) in enumerate(self.faqs):
            for phrasing in [question] + alternatives:
                text = preprocess(phrasing)
                phrasing_texts.append(text)
                self.phrasing_owner.append(index)
                self.faq_vocab[index].update(text.split())

        # Every word that appears in any FAQ question (used for spell-check)
        self.vocab = set().union(*self.faq_vocab)
        self.vocab_list = sorted(self.vocab)

        # One row per FAQ answer (with its category word)
        answer_texts = [preprocess(f"{c} {a}") for c, q, a, alts in self.faqs]

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.vectorizer.fit(phrasing_texts + answer_texts)
        self.phrasing_matrix = self.vectorizer.transform(phrasing_texts)
        self.answer_matrix = self.vectorizer.transform(answer_texts)

    def reset_context(self):
        """Forget which programme (e.g. BCA) the user was talking about."""
        self.context = {}

    def _fix_spelling(self, tokens):
        """Replace unknown words by a very similar known word (e.g. scholership)."""
        fixed = []
        for word in tokens:
            if word not in self.vocab and len(word) >= 4:
                # also try the singular form, e.g. "fecilities" -> "fecility"
                candidates = [word]
                if word.endswith("ies"):
                    candidates.append(word[:-3] + "y")
                if word.endswith("s"):
                    candidates.append(word[:-1])
                for candidate in candidates:
                    close = difflib.get_close_matches(candidate, self.vocab_list,
                                                      n=1, cutoff=SPELLING_CUTOFF)
                    if candidate in self.vocab or close:
                        word = candidate if candidate in self.vocab else close[0]
                        break
            fixed.append(word)
        return fixed

    def _unlocked_programmes(self, user_words, cleaned):
        """Which programme-specific categories may be answered right now?"""
        if user_words & OTHER_PROGRAMME_WORDS:
            self.context.clear()  # user switched to another programme
        unlocked = set()
        for category, info in PROGRAMME_CATEGORIES.items():
            mentioned = bool(user_words & info["words"]) or \
                any(phrase in cleaned for phrase in info["phrases"])
            if mentioned:
                unlocked.add(category)
                self.context[category] = CONTEXT_TURNS
            elif self.context.get(category, 0) > 0:
                unlocked.add(category)  # follow-up question in the same chat
                self.context[category] -= 1
        return unlocked

    def get_answer(self, user_question: str):
        """Return (answer, matched_question, score)."""
        cleaned = preprocess(user_question)
        if not cleaned:
            return "Please type a question.", None, 0.0

        # Spelling correction, then rebuild the cleaned question
        tokens = self._fix_spelling(cleaned.split())
        cleaned = " ".join(tokens)
        user_words = set(tokens)

        # Off-topic check: mostly unknown words (e.g. "Write a Python program")
        unknown = [w for w in tokens if w not in self.vocab]
        if len(unknown) / len(tokens) >= MAX_UNKNOWN_RATIO:
            return FALLBACK_MESSAGE, None, 0.0

        # A question made only of very general words cannot pick an FAQ
        if not (user_words - GENERIC_WORDS):
            return FALLBACK_MESSAGE, None, 0.0

        unlocked = self._unlocked_programmes(user_words, cleaned)
        user_vec = self.vectorizer.transform([cleaned])

        # Similarity with every question phrasing -> keep the best one per FAQ
        phrasing_scores = cosine_similarity(user_vec, self.phrasing_matrix)[0]
        question_scores = np.zeros(len(self.faqs))
        for row, owner in enumerate(self.phrasing_owner):
            question_scores[owner] = max(question_scores[owner], phrasing_scores[row])

        # Similarity with the answer text
        answer_scores = cosine_similarity(user_vec, self.answer_matrix)[0]

        # Combined score (question similarity is the main factor)
        final_scores = QUESTION_WEIGHT * question_scores + ANSWER_WEIGHT * answer_scores

        for index, (category, *_rest) in enumerate(self.faqs):
            # Programme-specific FAQs need a clear programme context
            if category in PROGRAMME_CATEGORIES and category not in unlocked:
                final_scores[index] = 0.0
                question_scores[index] = 0.0
                continue
            # Small topic bonus, only for FAQs that already match reasonably
            keywords = CATEGORY_KEYWORDS.get(category, set())
            if question_scores[index] >= MIN_QUESTION_MATCH and user_words & keywords:
                final_scores[index] += CATEGORY_BOOST

        final_scores = np.minimum(final_scores, 1.0)  # never above 1.0

        # An FAQ that does not contain the user's words is less likely correct:
        # scale each score by the share of the user's words that FAQ contains.
        coverages = np.array([len(user_words & vocab) / len(user_words)
                              for vocab in self.faq_vocab])
        final_scores = final_scores * coverages

        best = int(final_scores.argmax())
        score = float(final_scores[best])

        # ---- confidence checks: any failure -> fallback ----
        if (score < self.threshold
                or question_scores[best] < MIN_QUESTION_MATCH
                or coverages[best] < MIN_COVERAGE):
            return FALLBACK_MESSAGE, None, score

        category, question, answer, _alts = self.faqs[best]
        reply = f"{SAMPLE_LABEL} {answer} {SAMPLE_NOTE}"
        return reply, f"{category}: {question}", score


# --------------------------------------------------------------------------
# 4. Display the answer (command-line chat)
# --------------------------------------------------------------------------
def run_cli():
    bot = FAQChatbot()
    print("=" * 60)
    print(f"  {BOT_NAME}")
    print("=" * 60)
    print(WELCOME_MESSAGE)
    print("\nType 'help' for example questions, 'quit' to exit.")
    print("-" * 60)
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.lower() in {"quit", "exit", "bye"}:
            print("Bot: Goodbye! Best wishes for your studies.")
            break
        if user.lower() == "help":
            print("Bot: Try asking, for example:")
            for question in EXAMPLE_QUESTIONS.values():
                print(f"   - {question}")
            continue
        answer, matched, score = bot.get_answer(user)
        print(f"Bot: {answer}")
        if matched:
            print(f"     (matched FAQ -> {matched} | similarity: {score:.2f})")
        print()


# --------------------------------------------------------------------------
# 5. Optional: chat window (Tkinter)
# --------------------------------------------------------------------------
def run_gui():
    import tkinter as tk
    from tkinter import scrolledtext

    bot = FAQChatbot()
    root = tk.Tk()
    root.title(BOT_NAME)
    root.geometry("560x700")
    root.minsize(420, 520)

    # ---- header ----
    header = tk.Frame(root, bg="#1f4e79")
    header.pack(fill=tk.X)
    tk.Label(header, text=BOT_NAME, bg="#1f4e79", fg="white",
             font=("Arial", 15, "bold")).pack(pady=(10, 0))
    tk.Label(header, text="Sample information only - not real college data",
             bg="#1f4e79", fg="#cfe2f3", font=("Arial", 9)).pack(pady=(0, 10))

    # ---- chat area ----
    chat = scrolledtext.ScrolledText(root, wrap=tk.WORD, state="disabled",
                                     font=("Arial", 11), bg="white", padx=8, pady=8)
    chat.pack(padx=10, pady=(10, 4), fill=tk.BOTH, expand=True)
    chat.tag_config("name_user", foreground="#2e7d32", font=("Arial", 9, "bold"),
                    justify="right", rmargin=8, spacing1=8)
    chat.tag_config("name_bot", foreground="#1f4e79", font=("Arial", 9, "bold"),
                    justify="left", lmargin1=8, lmargin2=8, spacing1=8)
    chat.tag_config("user", background="#dcf8c6", justify="right",
                    lmargin1=90, lmargin2=90, rmargin=8, spacing1=2, spacing3=6)
    chat.tag_config("bot", background="#eef2f7", justify="left",
                    lmargin1=8, lmargin2=8, rmargin=90, spacing1=2, spacing3=6)
    chat.tag_config("info", foreground="#777777", font=("Arial", 8, "italic"),
                    lmargin1=8, lmargin2=8, spacing3=4)

    def add(sender, text, tag, info=None):
        chat.config(state="normal")
        chat.insert(tk.END, ("You" if sender == "user" else "Bot") + "\n",
                    "name_" + sender)
        chat.insert(tk.END, text + "\n", tag)
        if info:
            chat.insert(tk.END, info + "\n", "info")
        chat.config(state="disabled")
        chat.see(tk.END)

    def send_text(text):
        text = text.strip()
        if not text:
            return
        add("user", text, "user")
        answer, matched, score = bot.get_answer(text)
        info = f"Matched: {matched}  (similarity {score:.2f})" if matched else None
        add("bot", answer, "bot", info)

    # ---- quick topic buttons ----
    quick = tk.Frame(root)
    quick.pack(fill=tk.X, padx=10)
    tk.Label(quick, text="Quick questions:", font=("Arial", 9)).grid(
        row=0, column=0, sticky="w", columnspan=4)
    for i, (topic, question) in enumerate(EXAMPLE_QUESTIONS.items()):
        tk.Button(quick, text=topic, width=12,
                  command=lambda q=question: send_text(q)).grid(
            row=1 + i // 4, column=i % 4, padx=2, pady=2)

    # ---- input row ----
    bottom = tk.Frame(root)
    bottom.pack(fill=tk.X, padx=10, pady=10)
    entry = tk.Entry(bottom, font=("Arial", 11))
    entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5)

    def on_send(event=None):
        text = entry.get()
        entry.delete(0, tk.END)
        send_text(text)

    def on_clear():
        chat.config(state="normal")
        chat.delete("1.0", tk.END)
        chat.config(state="disabled")
        bot.reset_context()  # also forget the BCA context
        add("bot", WELCOME_MESSAGE, "bot")

    tk.Button(bottom, text="Send", width=8, command=on_send).pack(side=tk.LEFT, padx=(8, 0))
    tk.Button(bottom, text="Clear", width=8, command=on_clear).pack(side=tk.LEFT, padx=(4, 0))
    entry.bind("<Return>", on_send)

    add("bot", WELCOME_MESSAGE, "bot")
    entry.focus()
    root.mainloop()


# --------------------------------------------------------------------------
# 6. Self-test:  python faq_chatbot.py --test
#    Each case: (question asked first for context or None, question,
#                expected FAQ question or None when the fallback is expected)
# --------------------------------------------------------------------------
TEST_CASES = [
    # ---- expected relevant FAQ matches ----
    (None, "What are the guidelines for BCA students?", "What are the guidelines for BCA students?"),
    (None, "What is the BCA syllabus?", "What is the BCA syllabus?"),
    (None, "How are internal assessments conducted for BCA?", "How are internal assessments conducted for BCA?"),
    (None, "How do I submit my BCA assignments?", "How do I submit assignments in BCA?"),
    (None, "How are BCA practical examinations conducted?", "How are BCA practical examinations conducted?"),
    (None, "What are the attendance requirements for BCA students?", "What are the attendance requirements for BCA students?"),
    (None, "What are the BCA project guidelines?", "What are the BCA project guidelines?"),
    (None, "How can I apply for admission?", "How can I apply for admission?"),
    (None, "What documents are required for admission?", "What documents are required or needed for admission?"),
    (None, "How can I pay my college fees?", "How can I pay my college fees?"),
    (None, "How can I check my exam results?", "How can I check my exam results?"),
    (None, "What scholarships are available?", "What scholarships are available for students?"),
    (None, "What are the library timings?", "What are the library timings?"),
    (None, "Does the college provide hostel facilities?", "Does the college provide hostel accommodation?"),
    (None, "I want to join BCA. What should I do?", "How can I join BCA?"),
    (None, "Where can I get my marksheet?", "How can I get my marksheet or degree certificate?"),
    (None, "I was absent for an exam. What should I do?", "What happens if I miss an exam?"),
    (None, "Can I borrow books from the library?", "How many books can I borrow from the library?"),
    # ---- expected fallback responses ----
    (None, "How do I submit my assignments?", None),
    (None, "What is the weather today?", None),
    (None, "Who is the Prime Minister of India?", None),
    (None, "Write a Python program.", None),
    (None, "Tell me a joke.", None),
    # ---- extra checks: BCA context, spelling, synonyms, false positives ----
    ("What is the BCA syllabus?", "How do I submit my assignments?", "How do I submit assignments in BCA?"),
    ("What is the BCA syllabus?", "How is the lab viva conducted?", "How are BCA practical examinations conducted?"),
    (None, "How is the lab viva conducted?", "How are BCA practical examinations conducted?"),
    (None, "What scholership are availible?", "What scholarships are available for students?"),
    (None, "hostle fecilities", "Does the college provide hostel accommodation?"),
    (None, "What is the minimum attendance required?", "What is the minimum attendance required?"),
    (None, "What is the syllabus for class 10?", None),
    (None, "What are the guidelines for BBA students?", None),
    ("What is the BCA syllabus?", "What are the guidelines for BBA students?", None),
    (None, "guidelines", None),
    (None, "hi", None),
]


def run_self_test():
    """Run TEST_CASES and print expected vs actual results."""
    bot = FAQChatbot()
    passed = 0
    max_score = 0.0
    print(f"{'#':>2}  {'RESULT':6}  QUESTION")
    print("-" * 78)
    for number, (setup, question, expected) in enumerate(TEST_CASES, start=1):
        bot.reset_context()  # every test starts with no chat history
        if setup:
            bot.get_answer(setup)
        _answer, matched, score = bot.get_answer(question)
        max_score = max(max_score, score)
        actual = matched.split(": ", 1)[1] if matched else None
        ok = (actual == expected)
        passed += ok
        print(f"{number:>2}  {'PASS' if ok else 'FAIL':6}  {question}"
              + (f"   [after: {setup}]" if setup else ""))
        print(f"            expected: {expected or 'FALLBACK'}")
        print(f"            actual  : {actual or 'FALLBACK'}  (score {score:.2f})")
    print("-" * 78)
    print(f"{passed}/{len(TEST_CASES)} tests passed | highest score seen: {max_score:.2f} "
          f"({'OK, never above 1.0' if max_score <= 1.0 else 'ERROR: above 1.0'})")
    return len(TEST_CASES) - passed


if __name__ == "__main__":
    if "--test" in sys.argv:
        sys.exit(1 if run_self_test() else 0)
    elif "--gui" in sys.argv:
        run_gui()
    else:
        run_cli()
