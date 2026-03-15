# SafeType: AI-Powered Content Safety Detection for Children's Messaging

**AIPI 540 — Deep Learning Applications | Module 2: NLP**
**Duke University, Spring 2026**

**Authors:** Jaideep, Hanfu Zhao, Keming

---

## 1. Problem Statement

**"Protect conversations before they become crises."**

Online messaging has become a primary communication channel for children and adolescents. Platforms such as WhatsApp, Instagram, Snapchat, and SMS are used daily, yet parental oversight of these conversations remains limited. Children are increasingly exposed to cyberbullying, hate speech, threats, and other harmful content — often without parents' knowledge until real harm has been done.

Existing content moderation tools suffer from three key limitations:

1. **Platform-siloed:** Each app has its own moderation (or none at all). Parents must check each app separately, and most platforms provide no parental visibility into private conversations.
2. **Binary classification:** Tools like the Perspective API produce a single toxicity score. A parent learns that a message is "toxic" but not *how* — is it a threat that requires immediate action, or profanity that warrants a conversation about language?
3. **No actionable guidance:** Even when harmful content is detected, parents are left without advice on how to respond or how to discuss the issue with their child.

SafeType addresses all three gaps by building an end-to-end system:

- **Cross-app visibility:** A custom Android keyboard and accessibility layer captures messages from WhatsApp, Instagram, Snapchat, SMS, and 10+ other apps in a single dashboard.
- **Fine-grained 10-category classification:** Our custom-trained DistilBERT model classifies messages into **10 content safety categories**: **clean**, **racism**, **sexism**, **profanity**, **cyberbullying**, **toxicity**, **hate_speech**, **implicit_hate**, **threat**, and **sarcasm** — each with probability scores and severity levels.
- **Educational guidance:** Each detection comes with actionable advice for parents and age-appropriate explanations for children, transforming a flag into a teachable moment.
- **Ethical transparency:** SafeType is designed for safety, not surveillance. A persistent notification on the child's device says "SafeType Parental Monitor is active." Children always know they are being monitored.

---

## 2. Data Sources

We constructed our training dataset by combining **8 publicly available datasets**, spanning approximately **375,000 raw samples** across diverse annotation schemes and domains:

| Dataset | Size | Source Domain | Primary Labels Used |
|---------|------|---------------|---------------------|
| Davidson et al. (2017) | ~24,000 | Twitter | hate_speech, profanity, cyberbullying, clean |
| Jigsaw Toxic Comment v1 | ~159,000 | Wikipedia talk pages | threat, racism, profanity, cyberbullying, toxicity, clean |
| Jigsaw Unintended Bias v2 | 100,000 (sampled) | Wikipedia talk pages | toxicity, clean |
| UC Berkeley D-Lab Measuring Hate Speech | ~39,000 | Various | racism, sexism, hate_speech, toxicity, clean |
| EDOS SemEval 2023 | ~20,000 | Reddit, Gab | sexism, threat, clean |
| HateXplain | ~20,000 | Twitter, Gab | racism, sexism, hate_speech, profanity, clean |
| SALT-NLP ImplicitHate | ~6,000 | Various | implicit_hate |
| TweetEval Irony | ~4,600 | Twitter | sarcasm, clean |

**Dataset unification.** Each source uses a different labeling schema. We wrote custom mapping functions for each dataset (in `scripts/make_dataset.py`) to project their labels into our unified 10-class taxonomy. For example, Davidson's `class=0` (hate speech) maps to `hate_speech`, while `class=1` (offensive) is further split into `profanity` or `cyberbullying` based on keyword presence. Berkeley D-Lab entries are mapped using `target_race` and `target_gender` metadata fields combined with hate speech scores.

**Balancing.** The combined dataset has severe class imbalance (e.g., >100k clean samples vs. ~6k implicit_hate). We balance to **5,000 samples per class** (50,000 total) by downsampling large classes and oversampling small classes with replacement, using `random_state=42` for reproducibility.

**Train/test split.** 80/20 stratified split, resulting in 40,000 training and 10,000 test samples (1,000 per class in test).

---

## 3. Related Work

**Binary toxicity detection.** The Perspective API (Jigsaw/Google) provides a single toxicity score. While useful, it offers no category-level granularity, making it difficult for parents to understand the nature of harmful content or respond appropriately.

**Multi-label approaches.** Jigsaw's Toxic Comment Classification Challenge framed toxicity as multi-label (toxic, severe_toxic, obscene, threat, insult, identity_hate). Our work differs by defining mutually exclusive categories and including under-studied categories like implicit hate and sarcasm.

**Transformer-based models.** BERT and its variants have become the standard for hate speech detection. HateXplain (Mathew et al., 2021) demonstrated that explainability improves trust in hate speech classifiers. We build on this by using DistilBERT for computational efficiency suitable for real-time API inference.

**Implicit hate detection.** ElSherief et al. (2021) introduced the ImplicitHate dataset, showing that implicit hate (coded language, dog whistles) is significantly harder to detect than explicit hate. We incorporate this as a distinct category.

**Cross-platform monitoring.** Prior work has focused on single-platform moderation. Our system is novel in its approach of operating at the keyboard/accessibility layer, enabling cross-app monitoring regardless of the messaging platform.

**What is novel about our approach:**
- **Unified 10-class taxonomy** that spans a broader range of harm types than any single prior dataset.
- **Post-processing calibration layer** that addresses the class imbalance bias inherent in models trained on balanced data (where only 10% of training data is "clean").
- **End-to-end deployed system** from Android keyboard capture to parent dashboard, demonstrating a production-grade application rather than an isolated model.

---

## 4. Evaluation Strategy & Metrics

### Metric Selection and Justification

We use the following metrics:

- **Weighted F1 Score (primary metric):** With 10 balanced classes, accuracy alone is insufficient. Weighted F1 accounts for per-class precision and recall, penalizing models that perform well on easy classes but fail on nuanced ones (e.g., implicit_hate vs. toxicity). This is critical because different harm categories have different real-world costs — missing a threat is more dangerous than misclassifying sarcasm.

- **Accuracy:** Reported for completeness and ease of interpretation, though less informative than F1 for multi-class problems.

- **Per-class Precision and Recall:** Essential for understanding model behavior on individual categories. For a safety system, recall on dangerous categories (threat, racism, hate_speech) is especially important — false negatives are more harmful than false positives.

- **Confusion Matrices:** Visualize which categories the model confuses, informing targeted improvements.

---

## 5. Modeling Approach

### 5.1 Data Processing Pipeline

The feature engineering pipeline (`scripts/build_features.py`) applies the following steps:

1. **Text Cleaning:**
   - Lowercase conversion
   - URL removal (`http`, `www`, `https` patterns)
   - @mention removal
   - Retweet prefix removal (`rt`)
   - HTML entity normalization (`&amp;` to `and`)
   - Special character removal (non-alphanumeric)
   - Digit removal
   - Whitespace normalization

   *Rationale:* Social media text contains significant noise (URLs, mentions, special characters) that does not contribute to semantic meaning and can confuse both TF-IDF and transformer tokenizers.

2. **Lemmatization and Stop Word Removal:**
   - NLTK WordNet lemmatizer
   - English stop word removal
   - Minimum token length of 3 characters

   *Rationale:* Reduces vocabulary size and normalizes word forms. Our ablation study (Section 8) examines whether this step actually helps.

3. **TF-IDF Vectorization:**
   - 20,000 max features
   - Unigram + bigram range
   - Minimum document frequency of 3
   - Maximum document frequency of 95%
   - Sublinear TF scaling (`1 + log(tf)`)

   *Rationale:* Bigrams capture important phrases (e.g., "kill yourself" vs. "kill time"). Sublinear TF prevents high-frequency terms from dominating. The 20k feature limit balances expressiveness with computational efficiency.

4. **Handcrafted Features:**
   - Character count, word count, average word length
   - Uppercase ratio and caps word count
   - Exclamation and question mark counts

   *Rationale:* Toxic messages often exhibit distinctive stylistic patterns (ALL CAPS, excessive punctuation) that complement semantic features.

### 5.2 Hyperparameter Tuning Strategy

- **Logistic Regression:** `C=1.0` (regularization strength), `solver=lbfgs` (efficient for multi-class), `class_weight=balanced` (adjusts for any residual imbalance), `max_iter=1000`.
- **DistilBERT:** Learning rate `2e-5`, batch size 16 (train) / 32 (eval), 3 epochs, linear warmup schedule (10% warmup steps), weight decay `0.01`, gradient clipping at norm 1.0, max sequence length 128 tokens. Best model saved based on validation F1 score.

These hyperparameters follow established best practices for fine-tuning DistilBERT (Sanh et al., 2019) and were not extensively grid-searched due to computational constraints.

### 5.3 Models Evaluated

#### Model 1: Naive Baseline (Keyword Matching + Majority Class)

**Location:** `scripts/model.py`, class `NaiveBaseline`

A rule-based system that:
- Checks input text against curated keyword lists for 6 harm categories (racism, sexism, threat, profanity, cyberbullying, hate_speech).
- Falls back to the majority class (determined from training data) when no keywords match.
- Assigns a fixed confidence of 0.7 for keyword matches and 0.4 for majority-class fallback.

*Rationale:* This serves as a lower bound. Any learning-based model should significantly outperform keyword matching, which cannot capture context, implicit meaning, or novel expressions.

#### Model 2: Logistic Regression with TF-IDF (Classical ML)

**Location:** `scripts/model.py`, function `train_classical_model`

A scikit-learn Logistic Regression model trained on 20,000-dimensional TF-IDF features with balanced class weights.

*Rationale:* Logistic Regression is a strong baseline for text classification. It is interpretable (feature weights correspond to word importance), fast to train, and provides calibrated probability estimates. TF-IDF captures term importance relative to the corpus.

#### Model 3: DistilBERT (Fine-tuned Transformer)

**Location:** `scripts/model.py`, function `train_distilbert`

A `distilbert-base-uncased` model fine-tuned for 10-class sequence classification using the Hugging Face Transformers library.

*Rationale:* DistilBERT retains 97% of BERT's performance at 60% of the size, making it suitable for real-time API deployment. Contextual embeddings capture nuances that bag-of-words models miss (e.g., "you should kill it" vs. "I'll kill you"). This is our deployed model.

---

## 6. Results

### 6.1 Quantitative Comparison

| Model | Accuracy | Weighted F1 |
|-------|----------|-------------|
| Naive Baseline | 0.2084 | 0.1693 |
| Logistic Regression | 0.6275 | 0.6218 |
| **DistilBERT** | **0.7225** | **0.7213** |

DistilBERT achieves a **15.2 percentage point improvement** in F1 over Logistic Regression, and a **55.2 percentage point improvement** over the Naive Baseline.

### 6.2 Per-Class Performance (DistilBERT)

| Category | Precision | Recall | F1 Score |
|----------|-----------|--------|----------|
| clean | 0.794 | 0.654 | 0.717 |
| racism | 0.656 | 0.617 | 0.636 |
| sexism | 0.684 | 0.713 | 0.698 |
| profanity | 0.626 | 0.625 | 0.626 |
| cyberbullying | 0.649 | 0.600 | 0.623 |
| toxicity | 0.617 | 0.616 | 0.616 |
| hate_speech | 0.599 | 0.686 | 0.640 |
| implicit_hate | 0.787 | 0.817 | 0.802 |
| threat | 0.916 | 0.986 | 0.949 |
| sarcasm | 0.901 | 0.911 | 0.906 |

**Key observations:**
- **Threat** and **sarcasm** are the best-performing categories (F1 > 0.90), likely because they use distinctive vocabulary and phrasing.
- **Toxicity** and **cyberbullying** are the hardest categories (F1 ~0.62), as they overlap semantically with profanity and hate_speech.
- **Implicit hate** performs surprisingly well (F1 = 0.80), likely because the ImplicitHate dataset has distinctive stylistic patterns.

### 6.3 Per-Class Performance (Logistic Regression)

| Category | Precision | Recall | F1 Score |
|----------|-----------|--------|----------|
| clean | 0.591 | 0.607 | 0.599 |
| racism | 0.630 | 0.516 | 0.567 |
| sexism | 0.630 | 0.624 | 0.627 |
| profanity | 0.516 | 0.463 | 0.488 |
| cyberbullying | 0.472 | 0.398 | 0.432 |
| toxicity | 0.473 | 0.496 | 0.484 |
| hate_speech | 0.609 | 0.612 | 0.610 |
| implicit_hate | 0.693 | 0.750 | 0.720 |
| threat | 0.845 | 0.933 | 0.887 |
| sarcasm | 0.741 | 0.876 | 0.803 |

### 6.4 Confusion Matrix Analysis

Confusion matrices for all three models are saved in `data/outputs/`. Key patterns:

- The Naive Baseline overwhelmingly predicts the majority class (`clean`), achieving 93.7% recall on clean but near-zero on toxicity, implicit_hate, and sarcasm (no keywords defined for these categories).
- Logistic Regression frequently confuses **profanity** with **cyberbullying** and **toxicity**, which share overlapping vocabulary.
- DistilBERT reduces inter-category confusion significantly but still struggles to distinguish **toxicity** from **hate_speech** (similar aggressive language but different target specificity).

---

## 7. Error Analysis

We identify 5 specific misprediction patterns from the DistilBERT model and propose mitigations:

### Error 1: Clean text misclassified as toxicity
**Example:** "This movie was absolutely terrible, worst I've ever seen"
**True label:** clean | **Predicted:** toxicity
**Root cause:** Strong negative sentiment words ("terrible", "worst") trigger toxicity patterns even when directed at objects, not people.
**Mitigation:** Incorporate entity-aware features — distinguish person-directed vs. object-directed negativity using NER.

### Error 2: Sarcasm misclassified as clean
**Example:** "Oh great, another genius with an opinion"
**True label:** sarcasm | **Predicted:** clean
**Root cause:** Sarcasm often uses positive surface words ("great", "genius") with inverted meaning. The model relies on literal word semantics.
**Mitigation:** Add sentiment incongruity features (positive words in negative context) or train on more diverse sarcasm examples.

### Error 3: Implicit hate misclassified as clean
**Example:** "Those people should go back where they came from"
**True label:** implicit_hate | **Predicted:** clean
**Root cause:** No explicit slurs or hate keywords. The hate is conveyed through implication and dog-whistle phrasing.
**Mitigation:** Fine-tune on larger implicit hate datasets or use knowledge-augmented models that understand coded language.

### Error 4: Cyberbullying misclassified as profanity
**Example:** "You're such a f***ing loser, nobody likes you"
**True label:** cyberbullying | **Predicted:** profanity
**Root cause:** The profanity in the message dominates the model's attention, overshadowing the personal attack nature (cyberbullying).
**Mitigation:** Use attention-weighted features that emphasize targeted personal pronouns ("you", "your") as indicators of bullying vs. general profanity.

### Error 5: Racism misclassified as hate_speech
**Example:** Text containing racial slurs without explicit racial target identifiers.
**True label:** racism | **Predicted:** hate_speech
**Root cause:** Racism and hate_speech share significant vocabulary overlap. The distinction often requires understanding the target group, which is not always explicit.
**Mitigation:** Augment with target-group metadata features or consider merging these categories into a broader "hate" category with sub-labels.

---

## 8. Experiments

### Experiment 1: Training Set Size Sensitivity

**Motivation:** Understanding how much data is needed for acceptable performance helps inform data collection strategies and determines whether more data would meaningfully improve results.

**Method:** Trained Logistic Regression models on 1%, 5%, 10%, 20%, 40%, 60%, 80%, and 100% of the training data (with fresh TF-IDF vectorization at each size). Evaluated on the full test set.

**Results:**

| Training Fraction | Samples | Accuracy | Weighted F1 |
|-------------------|---------|----------|-------------|
| 1% | 400 | 0.3661 | 0.3640 |
| 5% | 2,000 | 0.4639 | 0.4611 |
| 10% | 4,000 | 0.5013 | 0.4984 |
| 20% | 8,000 | 0.5425 | 0.5388 |
| 40% | 16,000 | 0.5820 | 0.5776 |
| 60% | 24,000 | 0.6018 | 0.5970 |
| 80% | 32,000 | 0.6188 | 0.6137 |
| 100% | 40,000 | 0.6275 | 0.6218 |

**Interpretation:** Performance follows a logarithmic growth curve. The steepest gains occur between 1% and 20% (F1 jumps from 0.36 to 0.54). Beyond 40%, returns diminish significantly — the last 60% of data only adds ~4.4 F1 points. This suggests that the Logistic Regression model's performance is limited more by model capacity than by data volume, supporting the choice to invest in a more expressive model (DistilBERT).

### Experiment 2: Noise Robustness

**Motivation:** In real-world messaging, text contains typos, abbreviations, and intentional misspellings (often used to evade content filters). We test how robust our model is to character-level noise.

**Method:** Applied random character perturbations (swap, insert, delete, replace) at rates from 0% to 30% to the test set. Evaluated the pre-trained Logistic Regression model.

**Results:**

| Noise Level | Accuracy | Weighted F1 |
|-------------|----------|-------------|
| 0% (clean) | 0.6275 | 0.6218 |
| 2% | 0.5352 | 0.5266 |
| 5% | 0.4955 | 0.4873 |
| 10% | 0.4172 | 0.4073 |
| 15% | 0.3614 | 0.3535 |
| 20% | 0.3099 | 0.2995 |
| 30% | 0.2318 | 0.2176 |

**Interpretation:** Performance degrades rapidly — even 2% character noise drops F1 by ~10 points. At 30% noise, the model is barely above random (F1 = 0.22 vs. 0.10 for uniform random). This reveals a critical vulnerability of TF-IDF models: they rely on exact token matching, so character-level perturbations destroy feature representations. DistilBERT's subword tokenization (WordPiece) would be more robust to this type of noise, as partial word matches still activate relevant embeddings.

**Recommendation:** For production deployment, add a text normalization layer (spell correction, common abbreviation expansion) before model inference, especially for the classical ML pipeline.

### Experiment 3: Ablation Study (TF-IDF + Logistic Regression Pipeline)

**Motivation:** Understand the contribution of each preprocessing and feature engineering decision to overall pipeline performance.

**Method:** Incrementally added pipeline components and measured their individual impact:

| Configuration | Accuracy | Weighted F1 | Time (s) |
|---------------|----------|-------------|----------|
| 1. Baseline (unigrams, raw cleaned text) | 0.6372 | 0.6317 | 5.8 |
| 2. + Lemmatization | 0.6155 | 0.6088 | 5.9 |
| 3. + Bigrams | 0.6258 | 0.6202 | 8.8 |
| 4. + Sublinear TF | 0.6275 | 0.6218 | 9.9 |
| 5. + Balanced class weights | 0.6275 | 0.6218 | 8.4 |

**Interpretation:**
- **Lemmatization hurts performance** (F1 drops from 0.632 to 0.609). This is likely because lemmatization destroys discriminative morphological features — for example, aggressive tenses and forms may carry semantic weight in toxicity detection.
- **Bigrams partially recover** the loss (F1 = 0.620), capturing two-word phrases that are important for context.
- **Sublinear TF** provides a small additional gain by preventing high-frequency words from dominating.
- **Balanced class weights** have no effect because the data is already balanced (5,000 per class).

**Recommendation:** For the classical ML pipeline, consider dropping lemmatization entirely. The baseline (unigrams on cleaned but un-lemmatized text) actually achieves the highest F1 (0.632) among all classical configurations.

---

## 9. Deployed Application

### Architecture

```
Android Device                    Cloud
+--------------+         +-----------------------+
| SafeType     |         |  Supabase             |
| Keyboard     |-------->|  (messages DB)        |
| + Screen     |         |         |             |
|   Reader     |         |    Edge Function      |
+--------------+         |         |             |
                         +---------+-------------+
                                   |
                         +---------v-------------+
                         |  Render API           |
                         |  Flask + DistilBERT   |
                         |  /api/predict         |
                         +---------+-------------+
                                   |
                         +---------v-------------+
                         |  Railway              |
                         |  Parent Dashboard     |
                         |  (real-time alerts)   |
                         +-----------------------+
```

### Components

#### Component 1: Model API (Flask on Render)

- **Endpoint:** `POST /api/predict` with `{ "text": "...", "model": "distilbert" }`
- Supports all three models for real-time comparison
- Includes **post-processing calibration** to reduce false positives (see Section 9.2)
- Returns full probability distribution across all 10 categories, plus category metadata (severity level, color, description)
- CORS-enabled for cross-origin frontend access
- Live at: https://dl-project-2-second-version.onrender.com

#### Component 2: Interactive Keyboard Demo (React + Vite)

This is the primary proof-of-concept demo, built as a polished, product-grade React application (`web_app/frontend/`). Key UX features:

- **Pixel-perfect iPhone simulator:** A realistic iOS-style chat interface with a fully functional on-screen keyboard (letters, numbers, symbols modes), chat bubbles, status bar, and notch. The keyboard supports shift, backspace, special characters, and key press animations with popup previews — matching the look and feel of a real iOS keyboard.
- **Real-time live detection:** As the user types, every keystroke triggers a debounced (350ms) API call. The current classification result is displayed immediately in the dashboard panel beside the phone, giving instant feedback on content safety.
- **Per-message safety indicators:** Each message bubble shows a colored dot indicating its safety classification. Colors are severity-coded (green = safe, red = danger, orange = warning, blue = info). Users can click any message to view its full analysis.
- **Dynamic safety bar:** A color-coded status bar sits above the chat, changing in real time between "Content Safe" (green), "Caution" (yellow), and "Harmful" (red) states based on the current detection.
- **10-category probability breakdown:** A visual bar chart shows the model's confidence for every category, updated live as the user types or selects messages.
- **Alert log:** A running list of flagged messages that auto-populates when harmful content is detected, with clickable items that navigate to the offending message.
- **Educational Safety Guide:** For each detected category, the dashboard displays:
  - An explanation of what the category means
  - **"For Parents"** guidance with actionable advice (e.g., "Have an open conversation about why racial stereotypes and slurs cause real harm")
  - **"For Children"** guidance with age-appropriate language (e.g., "Words that target someone's race can cause deep pain. Everyone is equal")
- **Model switcher:** A dropdown in the top bar lets users switch between DistilBERT, Logistic Regression, and Naive Baseline in real time, allowing direct comparison of model behavior on the same messages.
- **Category reference panel:** A persistent reference showing all 10 categories with their severity levels, colors, and descriptions.

The demo is designed as an "investor pitch" proof of concept — it demonstrates SafeType's value proposition (real-time, fine-grained safety classification with educational guidance) in a visually compelling, immediately understandable format.

#### Component 3: Parent Dashboard (Railway)

A full-featured parent monitoring application (`web_app/web/`) deployed via Docker + nginx on Railway. This is the production interface that connects to real Android devices:

- **Landing page:** Explains the product with a "How SafeType Works" flow (Install → Analyze → Monitor), benefit cards (10-Category Detection, Cross-App Visibility, Educational Safety Guide, Real-Time Sync), and a Safety & Transparency section emphasizing that monitoring is not covert.
- **Authentication:** Supabase-based login for parent accounts.
- **Live dashboard features:**
  - **Stats strip:** Messages today, threats detected, apps monitored, last sync time
  - **Message feed:** Scrollable list of captured messages, each showing app source badge (WhatsApp, Instagram, Snapchat, Messages, Keyboard), direction (IN/OUT), timestamp, sender, and flag status
  - **Filtering:** Filter by app (WhatsApp, Instagram, Snapchat, Messages, Keyboard), flag status (All/Flagged/Safe), and capture source (Screen Scraper, Keyboard, Notification)
  - **Flagged alerts section:** Prominent display of messages classified as harmful, with click-to-analyze functionality
  - **Detection panel:** Click any message to see full 10-category probability breakdown, safety guide, and category reference
  - **Real-time sync:** Supabase Realtime subscriptions for instant message delivery when the child's device sends new data
  - **Auto-analysis:** Background polling (60s interval) triggers Supabase Edge Function to batch-analyze new messages
  - **"Analyze Now" button:** On-demand re-analysis of all pending messages

- **Transparency features:** The landing page explicitly states: "A persistent notification on the device says 'SafeType Parental Monitor is active.' Children know they are being monitored." This is a deliberate ethical design choice — SafeType is built "for safety, not surveillance."

- Live at: https://dlproject2-secondversion-production-029d.up.railway.app

#### Component 4: Android Keyboard App (Kotlin)

A native Android application (`web_app/android_app/`) that operates at the system level to capture messages across all apps:

- **Custom IME (Input Method Editor):** Replaces the default keyboard with SafeType, capturing all typed text including outgoing messages across WhatsApp, Instagram, Snapchat, SMS, and any other app. The keyboard is fully functional with a QWERTY layout.
- **Notification Listener Service:** Captures incoming message notifications from supported apps without requiring per-app integration.
- **Accessibility/Screen Scraper Service:** Reads on-screen content from chat apps using Android's accessibility APIs. Includes app-specific scrapers optimized for:
  - WhatsApp (conversation bubbles, group names)
  - Instagram (DMs, comments)
  - Snapchat (chat messages)
  - SMS/MMS (standard Android Messages)
  - A generic scraper for unsupported apps
- **Local Room Database:** Messages are stored locally with a deduplication engine that prevents duplicate captures across the three capture layers (keyboard, notification, screen scraper).
- **Background Workers:**
  - `AnalysisWorker`: Batch-analyzes accumulated messages via the Flask API
  - `UploadWorker`: Syncs analyzed messages to Supabase for parent dashboard access
- **Pairing Activity:** Connects the child's device to the parent's Supabase account via a pairing code.
- **Boot Receiver:** Automatically restarts monitoring services after device reboot.
- **Persistent notification:** Always-visible "SafeType Parental Monitor is active" notification for ethical transparency.

### Post-Processing Calibration

A key engineering insight: because the model was trained on balanced data (10% clean), it inherently under-predicts "clean" for benign messages. Our calibration layer (`web_app/app.py`, `calibrate` function) applies three rules:

1. If `clean_prob > 30%`, override to clean (the model is uncertain, and real-world distribution is heavily clean).
2. Severe labels (racism, threat, hate_speech, sexism) require >= 25% confidence to flag.
3. Sarcasm requires >= 75% confidence (high false positive rate otherwise).

This calibration significantly reduces false positive rates in production without requiring model retraining.

---

## 10. Conclusions

SafeType demonstrates that fine-grained content safety classification is feasible with current NLP techniques. Our key findings:

1. **DistilBERT substantially outperforms classical approaches** for nuanced toxicity classification (72% F1 vs. 62% for Logistic Regression), justifying the computational cost of transformer inference.
2. **Category granularity matters.** A 10-class taxonomy provides actionable information that binary toxicity detection cannot — parents can distinguish between a profanity-laden but non-threatening conversation and an actual threat.
3. **Post-processing calibration is essential** when deploying models trained on balanced data into real-world distributions where the overwhelming majority of messages are benign.
4. **Classical ML models are brittle to noise.** Even 2% character-level perturbation drops F1 by 10 points, highlighting the need for text normalization in production.
5. **Lemmatization can hurt** for toxicity detection, where morphological form carries semantic weight.

---

## 11. Future Work

With additional time, we would pursue:

1. **Larger transformer models:** Fine-tune RoBERTa-large or DeBERTa-v3 to push per-class F1 above 0.80 on hard categories (profanity, cyberbullying, toxicity).
2. **Multi-lingual support:** Extend to Spanish, Mandarin, and Hindi using multilingual transformers (XLM-R).
3. **Conversation-level context:** Currently, each message is classified independently. Incorporating conversation history (prior 3-5 messages) would improve accuracy, especially for sarcasm and implicit hate.
4. **Adversarial robustness:** Train with adversarial examples (leetspeak, Unicode substitutions) to harden against intentional evasion.
5. **On-device inference:** Deploy a quantized DistilBERT model directly on the Android device using ONNX Runtime, eliminating the need for cloud API calls and improving latency and privacy.
6. **Explainability:** Add attention visualization or LIME/SHAP explanations to show parents which words triggered a classification.
7. **User study:** Conduct a controlled study with parents and children to evaluate the system's real-world effectiveness and UX.

---

## 12. Commercial Viability Statement

SafeType has **moderate commercial viability** with significant caveats:

**Market opportunity:** The parental control software market is growing, with products like Bark, Qustodio, and Net Nanny generating substantial revenue. SafeType's differentiation — keyboard-level monitoring across all apps with fine-grained categorization — addresses a real gap in existing products.

**Viability factors:**
- The Android keyboard approach enables cross-app monitoring without requiring per-app integrations, which is a significant technical advantage.
- The 10-category taxonomy with educational guidance provides more value than binary toxic/safe flags.
- Real-time inference via DistilBERT is computationally feasible at scale.

**Challenges to commercial deployment:**
- **Privacy concerns:** Capturing all keyboard input raises significant privacy and legal questions (COPPA, GDPR). Transparent data handling and local-first processing would be essential.
- **Accuracy limitations:** At 72% F1, the model produces meaningful error rates. False positives (flagging harmless messages) could erode trust; false negatives (missing threats) could have serious consequences.
- **Platform restrictions:** Apple's iOS does not permit the same keyboard/accessibility capabilities, limiting the addressable market to Android.
- **Evasion:** Motivated users can easily circumvent text-based detection through images, voice messages, or coded language.

**Verdict:** Commercially viable as a component of a broader parental safety suite, but not as a standalone product. The technology would be most valuable if licensed to existing parental control platforms that can integrate it with other monitoring signals (screen time, app usage, image analysis).

---

## 13. Ethics Statement

This project raises several ethical considerations that we have carefully weighed:

**Privacy and consent.** Monitoring children's messages involves a tension between safety and privacy. We believe parents have a legitimate interest in protecting young children from online harm, but we also recognize that excessive surveillance can damage trust and children's developing autonomy. SafeType should be used as a tool for conversation, not covert surveillance — we recommend that parents inform children the tool is active.

**Bias and fairness.** Our training data comes primarily from English-language social media (Twitter, Reddit, Wikipedia). This introduces several biases:
- **Dialect bias:** African American Vernacular English (AAVE) has been shown to be disproportionately flagged as toxic by NLP models (Sap et al., 2019). Our model may inherit this bias.
- **Annotation bias:** Different annotators have different thresholds for what constitutes hate speech vs. offensive language.
- **Cultural bias:** What is considered harmful varies across cultures and contexts.

**Potential for misuse.** The system could be misused for surveillance of adults without consent, workplace monitoring, or censorship. We do not endorse or support such applications.

**Model limitations.** At 72% F1, the model makes errors. We have implemented calibration to reduce false positives, but users should understand that the system is an aid, not a definitive judge of content safety. All flagged messages should be reviewed by a human (parent) before action is taken.

**Data handling.** The deployed system transmits messages to a cloud API for inference. In a production system, we would prioritize on-device inference to minimize data exposure, and implement end-to-end encryption for any data in transit.

---

## References

1. Davidson, T., Warmsley, D., Macy, M., & Weber, I. (2017). Automated hate speech detection and the problem of offensive language. *ICWSM*.
2. Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. *NeurIPS Workshop*.
3. Mathew, B., Saha, P., Yimam, S. M., et al. (2021). HateXplain: A benchmark dataset for explainable hate speech detection. *AAAI*.
4. ElSherief, M., Ziems, C., Muchlinski, D., et al. (2021). Latent hatred: A benchmark for understanding implicit hate speech. *EMNLP*.
5. Sap, M., Card, D., Gabriel, S., Choi, Y., & Smith, N. A. (2019). The risk of racial bias in hate speech detection. *ACL*.
6. Jigsaw/Google. Toxic Comment Classification Challenge. *Kaggle*.
7. Kennedy, C. J., Bacon, G., Sahn, A., & von Vacano, C. (2020). Constructing interval variables via faceted Rasch measurement and multitask deep learning: A hate speech application. *arXiv*.

---

*Report generated for AIPI 540 — Deep Learning Applications, Duke University.*
