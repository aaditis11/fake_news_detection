import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize
import warnings
import pandas as pd
from datetime import datetime
import textstat  # For readability scores
import numpy as np
import random

warnings.filterwarnings('ignore')


# Download NLTK data
@st.cache_resource
def download_nltk_data():
    """Download all required NLTK data"""
    # Download punkt tokenizer
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)

    # Download punkt_tab (required for newer NLTK versions)
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab', quiet=True)

    # Download stopwords
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)

    # Download wordnet for lemmatization
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet', quiet=True)

    # Download POS tagger for linguistic analysis
    try:
        nltk.data.find('taggers/averaged_perceptron_tagger')
    except LookupError:
        nltk.download('averaged_perceptron_tagger', quiet=True)


# Call the function
download_nltk_data()


# Load model
@st.cache_resource
def load_model():
    try:
        model = joblib.load('model.pkl')
        vectorizer = joblib.load('vectorizer.pkl')
        return model, vectorizer
    except FileNotFoundError:
        st.error("❌ Model not found! Please run train_model.py first")
        return None, None


# Load dataset for random news
@st.cache_data
def load_news_dataset():
    """Load true and fake news datasets for random selection"""
    try:
        true_df = pd.read_csv('true.csv')
        fake_df = pd.read_csv('fake.csv')

        # Find text column
        possible_text_columns = ['text', 'content', 'article', 'body', 'headline', 'title', 'news', 'statement',
                                 'description']
        text_column = None

        for col in possible_text_columns:
            if col in true_df.columns:
                text_column = col
                break

        if text_column is None:
            text_column = true_df.columns[0]  # Use first column as fallback

        # Add labels and rename text column
        true_df['label'] = 'REAL'
        fake_df['label'] = 'FAKE'

        true_df['news_text'] = true_df[text_column]
        fake_df['news_text'] = fake_df[text_column]

        # Keep only necessary columns
        true_df = true_df[['news_text', 'label']]
        fake_df = fake_df[['news_text', 'label']]

        # Combine datasets
        combined_df = pd.concat([true_df, fake_df], ignore_index=True)

        return combined_df, true_df, fake_df
    except FileNotFoundError as e:
        st.error(f"❌ Dataset files not found: {e}")
        return None, None, None
    except Exception as e:
        st.error(f"❌ Error loading dataset: {e}")
        return None, None, None


def preprocess_text(text):
    """Clean and preprocess text"""
    text = str(text)
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = ' '.join(text.split())

    tokens = text.split()
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]

    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return ' '.join(tokens)


# ============ NEW FEATURE 1: READABILITY SCORE ============
def calculate_readability(text):
    """Calculate various readability scores"""
    try:
        # Flesch Reading Ease Score (higher = easier to read)
        flesch_score = textstat.flesch_reading_ease(text)

        # Flesch-Kincaid Grade Level (US grade level needed)
        grade_level = textstat.flesch_kincaid_grade(text)

        # Gunning Fog Index (years of education needed)
        fog_index = textstat.gunning_fog(text)

        # Coleman-Liau Index
        coleman_liau = textstat.coleman_liau_index(text)

        # Automated Readability Index
        ari = textstat.automated_readability_index(text)

        # Interpret scores
        if flesch_score >= 60:
            readability_level = "Easy to Read"
            readability_icon = "📖"
            readability_color = "green"
        elif flesch_score >= 30:
            readability_level = "Moderately Difficult"
            readability_icon = "📘"
            readability_color = "orange"
        else:
            readability_level = "Very Difficult"
            readability_icon = "📕"
            readability_color = "red"

        return {
            'flesch_score': round(flesch_score, 1),
            'grade_level': round(grade_level, 1),
            'fog_index': round(fog_index, 1),
            'coleman_liau': round(coleman_liau, 1),
            'ari': round(ari, 1),
            'level': readability_level,
            'icon': readability_icon,
            'color': readability_color
        }
    except:
        return None


# ============ NEW FEATURE 2: CLICKBAIT DETECTION ============
def detect_clickbait(text):
    """Detect clickbait patterns in headlines and content"""

    # Common clickbait phrases
    clickbait_phrases = [
        'you won\'t believe', 'shocking', 'will shock you', 'mind blowing',
        'this will change', 'what happens next', 'doctors hate', 'one weird trick',
        'secret', 'revealed', 'exposed', 'never seen before', 'must watch',
        'you need to know', 'the truth about', 'what they don\'t tell you',
        'left speechless', 'goes viral', 'internet goes crazy', 'millions of views'
    ]

    # Sensational words
    sensational_words = [
        'incredible', 'amazing', 'unbelievable', 'extraordinary', 'fantastic',
        'devastating', 'tragic', 'horrific', 'catastrophic', 'miracle',
        'breakthrough', 'revolutionary', 'unprecedented', 'sensational'
    ]

    # Excessive punctuation patterns
    excessive_exclamation = len(re.findall(r'!{2,}', text))
    excessive_questions = len(re.findall(r'\?{2,}', text))
    excessive_caps = len(re.findall(r'[A-Z]{5,}', text))

    text_lower = text.lower()

    # Count clickbait phrases
    clickbait_count = sum(1 for phrase in clickbait_phrases if phrase in text_lower)
    sensational_count = sum(1 for word in sensational_words if word in text_lower)

    # Calculate clickbait score (0-100)
    score = 0
    score += min(clickbait_count * 15, 40)  # Max 40 points for phrases
    score += min(sensational_count * 10, 30)  # Max 30 points for words
    score += min(excessive_exclamation * 10, 15)  # Max 15 for !!!
    score += min(excessive_caps * 5, 15)  # Max 15 for ALL CAPS

    # Determine clickbait level
    if score >= 70:
        level = "High Clickbait"
        icon = "🚨"
        warning = "Very likely clickbait - sensational content detected"
    elif score >= 40:
        level = "Moderate Clickbait"
        icon = "⚠️"
        warning = "Shows some clickbait characteristics"
    else:
        level = "Low Clickbait"
        icon = "✅"
        warning = "Content appears genuine"

    return {
        'score': score,
        'level': level,
        'icon': icon,
        'warning': warning,
        'clickbait_phrases': clickbait_count,
        'sensational_words': sensational_count,
        'excessive_punctuation': excessive_exclamation + excessive_questions
    }


# ============ NEW FEATURE 3: LINGUISTIC PATTERN ANALYSIS ============
def analyze_linguistic_patterns(text):
    """Analyze writing style, sentence structure, and emotional language"""

    # Sentence analysis
    sentences = sent_tokenize(text)
    words = word_tokenize(text)

    # Basic metrics
    num_sentences = len(sentences)
    num_words = len(words)
    avg_sentence_length = num_words / num_sentences if num_sentences > 0 else 0

    # POS tagging for linguistic analysis
    try:
        tagged = nltk.pos_tag(words)

        # Count different parts of speech
        nouns = sum(1 for word, tag in tagged if tag.startswith('NN'))
        verbs = sum(1 for word, tag in tagged if tag.startswith('VB'))
        adjectives = sum(1 for word, tag in tagged if tag.startswith('JJ'))
        adverbs = sum(1 for word, tag in tagged if tag.startswith('RB'))

        # Calculate ratios
        adj_ratio = (adjectives / num_words * 100) if num_words > 0 else 0
        verb_ratio = (verbs / num_words * 100) if num_words > 0 else 0

    except:
        nouns = verbs = adjectives = adverbs = 0
        adj_ratio = verb_ratio = 0

    # Emotional language detection
    emotional_words = {
        'anger': ['angry', 'furious', 'outrage', 'hate', 'worst', 'terrible', 'horrible'],
        'fear': ['scared', 'fear', 'terrifying', 'danger', 'threat', 'risk', 'warning'],
        'happiness': ['happy', 'great', 'wonderful', 'amazing', 'excellent', 'best'],
        'surprise': ['shock', 'surprise', 'unexpected', 'sudden', 'wow', 'unbelievable']
    }

    emotional_scores = {}
    text_lower = text.lower()

    for emotion, words_list in emotional_words.items():
        count = sum(1 for word in words_list if word in text_lower)
        emotional_scores[emotion] = count

    # Determine dominant emotion
    dominant_emotion = max(emotional_scores, key=emotional_scores.get) if max(
        emotional_scores.values()) > 0 else "neutral"

    # Writing style analysis
    if avg_sentence_length > 20:
        writing_style = "Complex (long sentences)"
        style_icon = "📚"
    elif avg_sentence_length < 10:
        writing_style = "Simple (short sentences)"
        style_icon = "📝"
    else:
        writing_style = "Moderate"
        style_icon = "📄"

    # Fake news indicators (based on linguistic patterns)
    fake_indicators = []

    if adj_ratio > 25:
        fake_indicators.append("High adjective usage (emotional language)")
    if verb_ratio < 15:
        fake_indicators.append("Low verb usage (lack of action)")
    if avg_sentence_length < 8:
        fake_indicators.append("Very short sentences (simplistic content)")
    if emotional_scores['anger'] > 3 or emotional_scores['fear'] > 3:
        fake_indicators.append("High negative emotion content")

    return {
        'num_sentences': num_sentences,
        'avg_sentence_length': round(avg_sentence_length, 1),
        'adj_ratio': round(adj_ratio, 1),
        'verb_ratio': round(verb_ratio, 1),
        'writing_style': writing_style,
        'style_icon': style_icon,
        'emotional_scores': emotional_scores,
        'dominant_emotion': dominant_emotion,
        'fake_indicators': fake_indicators
    }


# ============ NEW FEATURE 4: CROSS-REFERENCE CHECK ============
def cross_reference_check(text):
    """Check article against common fake news patterns and phrases"""

    # Common fake news patterns
    fake_patterns = {
        'conspiracy': [
            'government hiding', 'secret society', 'cover up', 'they don\'t want you',
            'the truth is', 'wake up', 'sheeple', 'new world order', 'illuminati'
        ],
        'medical_misinfo': [
            'miracle cure', 'vaccine causes', 'doctors hate', 'big pharma',
            'natural remedy', 'cure cancer', 'medical conspiracy'
        ],
        'political_misinfo': [
            'rigged election', 'deep state', 'fake election', 'steal the election',
            'corrupt politician', 'political conspiracy'
        ],
        'sensational': [
            'breaking news', 'urgent', 'developing story', 'exclusive',
            'just in', 'world exclusive', 'must share'
        ]
    }

    text_lower = text.lower()

    # Check each pattern category
    pattern_matches = {}
    total_matches = 0

    for category, patterns in fake_patterns.items():
        matches = [pattern for pattern in patterns if pattern in text_lower]
        pattern_matches[category] = matches
        total_matches += len(matches)

    # Calculate fake pattern score (0-100)
    pattern_score = min(total_matches * 12, 100)

    # Common reliable language patterns
    reliable_indicators = [
        'according to', 'study shows', 'research indicates', 'experts say',
        'data shows', 'evidence suggests', 'peer-reviewed', 'official statement',
        'confirmed by', 'verified by'
    ]

    reliable_count = sum(1 for indicator in reliable_indicators if indicator in text_lower)
    reliability_score = min(reliable_count * 15, 100)

    # Determine authenticity score
    authenticity_score = 50 + (reliability_score - pattern_score) / 2
    authenticity_score = max(0, min(100, authenticity_score))

    if authenticity_score >= 70:
        authenticity_level = "High Authenticity"
        auth_icon = "✅"
    elif authenticity_score >= 40:
        authenticity_level = "Moderate Authenticity"
        auth_icon = "⚠️"
    else:
        authenticity_level = "Low Authenticity"
        auth_icon = "❌"

    # Generate warnings
    warnings = []
    if pattern_matches['conspiracy']:
        warnings.append(f"Conspiracy language detected: {', '.join(pattern_matches['conspiracy'][:2])}")
    if pattern_matches['medical_misinfo']:
        warnings.append(f"Potential medical misinformation: {', '.join(pattern_matches['medical_misinfo'][:2])}")
    if pattern_matches['political_misinfo']:
        warnings.append(f"Political misinformation patterns: {', '.join(pattern_matches['political_misinfo'][:2])}")
    if pattern_matches['sensational']:
        warnings.append(f"Sensational language: {', '.join(pattern_matches['sensational'][:2])}")

    return {
        'pattern_score': pattern_score,
        'reliability_score': reliability_score,
        'authenticity_score': round(authenticity_score, 1),
        'authenticity_level': authenticity_level,
        'auth_icon': auth_icon,
        'warnings': warnings,
        'pattern_matches': pattern_matches
    }


def analyze_text_style(text):
    """Basic text style analysis (existing function)"""
    words = str(text).split()

    word_count = len(words)
    char_count = len(text)
    avg_word_length = char_count / word_count if word_count > 0 else 0

    upper_words = sum(1 for word in words if word.isupper() and len(word) > 1)
    upper_percentage = (upper_words / word_count * 100) if word_count > 0 else 0

    exclamation_count = text.count('!')
    question_count = text.count('?')

    return {
        'word_count': word_count,
        'char_count': char_count,
        'avg_word_length': round(avg_word_length, 1),
        'upper_percentage': round(upper_percentage, 1),
        'exclamation_count': exclamation_count,
        'question_count': question_count
    }


def perform_analysis(news_text):
    """Perform all analysis on the given text and return results"""
    # Basic ML Prediction
    cleaned = preprocess_text(news_text)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    probabilities = model.predict_proba(vec)[0]

    # Get ML prediction label
    if prediction == 1:
        ml_prediction = "REAL"
    else:
        ml_prediction = "FAKE"

    # Calculate all metrics
    style_metrics = analyze_text_style(news_text)
    readability = calculate_readability(news_text)
    clickbait = detect_clickbait(news_text)
    linguistics = analyze_linguistic_patterns(news_text)
    cross_ref = cross_reference_check(news_text)

    return {
        'ml_prediction': ml_prediction,
        'probabilities': probabilities,
        'style_metrics': style_metrics,
        'readability': readability,
        'clickbait': clickbait,
        'linguistics': linguistics,
        'cross_ref': cross_ref
    }


def display_results(results, news_text):
    """Display all analysis results in the UI"""
    # Display ML Prediction
    if results['ml_prediction'] == "REAL":
        st.markdown("""
            <div class="result-card" style="background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);">
                <h2 style="color: #155724;">✅ REAL NEWS</h2>
                <p style="color: #155724;">AI Confidence: {:.1f}%</p>
            </div>
        """.format(results['probabilities'][1] * 100), unsafe_allow_html=True)
    else:
        st.markdown("""
            <div class="result-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
                <h2 style="color: #721c24;">⚠️ FAKE NEWS</h2>
                <p style="color: #721c24;">AI Confidence: {:.1f}%</p>
            </div>
        """.format(results['probabilities'][0] * 100), unsafe_allow_html=True)

    # Create tabs for all analyses
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Basic Stats",
        "📖 Readability",
        "🎯 Clickbait",
        "🔤 Linguistics",
        "🔄 Cross-Reference"
    ])

    # Tab 1: Basic Statistics
    with tab1:
        style_metrics = results['style_metrics']

        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.metric("Word Count", style_metrics['word_count'])
        with col_b:
            st.metric("Characters", style_metrics['char_count'])
        with col_c:
            st.metric("Uppercase %", f"{style_metrics['upper_percentage']}%")
        with col_d:
            st.metric("Exclamations", style_metrics['exclamation_count'])

    # Tab 2: Readability Score
    with tab2:
        st.subheader("📖 Text Readability Analysis")

        readability = results['readability']

        if readability:
            col_r1, col_r2 = st.columns(2)
            with col_r1:
                st.metric("Flesch Reading Ease", f"{readability['flesch_score']}")
                st.metric("Grade Level", f"{readability['grade_level']}")
            with col_r2:
                st.metric("Gunning Fog Index", f"{readability['fog_index']}")
                st.metric("Coleman-Liau Index", f"{readability['coleman_liau']}")

            st.markdown(f"**Readability Level:** {readability['icon']} {readability['level']}")
            st.progress(readability['flesch_score'] / 100)

            # Interpretation
            if readability['flesch_score'] < 30:
                st.warning("⚠️ Very difficult to read - may indicate complex or poorly written content")
            elif readability['flesch_score'] > 60:
                st.success("✅ Easy to read - accessible to general audience")
        else:
            st.info("Text too short for readability analysis")

    # Tab 3: Clickbait Detection
    with tab3:
        st.subheader("🎯 Clickbait Detection")

        clickbait = results['clickbait']

        st.markdown(f"### {clickbait['icon']} {clickbait['level']}")
        st.progress(clickbait['score'] / 100)
        st.metric("Clickbait Score", f"{clickbait['score']}/100")

        col_cb1, col_cb2, col_cb3 = st.columns(3)
        with col_cb1:
            st.metric("Clickbait Phrases", clickbait['clickbait_phrases'])
        with col_cb2:
            st.metric("Sensational Words", clickbait['sensational_words'])
        with col_cb3:
            st.metric("Excessive Punctuation", clickbait['excessive_punctuation'])

        st.info(f"📌 {clickbait['warning']}")

    # Tab 4: Linguistic Pattern Analysis
    with tab4:
        st.subheader("🔤 Linguistic Pattern Analysis")

        linguistics = results['linguistics']

        col_lin1, col_lin2 = st.columns(2)
        with col_lin1:
            st.metric("Sentences", linguistics['num_sentences'])
            st.metric("Avg Sentence Length", f"{linguistics['avg_sentence_length']} words")
            st.metric("Writing Style", f"{linguistics['style_icon']} {linguistics['writing_style']}")

        with col_lin2:
            st.metric("Adjective Ratio", f"{linguistics['adj_ratio']}%")
            st.metric("Verb Ratio", f"{linguistics['verb_ratio']}%")
            st.metric("Dominant Emotion", f"{linguistics['dominant_emotion'].title()}")

        # Emotional analysis
        st.markdown("**Emotional Language Distribution:**")
        emotions_df = pd.DataFrame(list(linguistics['emotional_scores'].items()),
                                   columns=['Emotion', 'Count'])
        st.bar_chart(emotions_df.set_index('Emotion'))

        # Fake indicators
        if linguistics['fake_indicators']:
            st.warning("⚠️ Potential Fake News Indicators:")
            for indicator in linguistics['fake_indicators']:
                st.markdown(f"- {indicator}")
        else:
            st.success("✅ No significant linguistic red flags detected")

    # Tab 5: Cross-Reference Check
    with tab5:
        st.subheader("🔄 Cross-Reference Check")

        cross_ref = results['cross_ref']

        st.markdown(f"### {cross_ref['auth_icon']} {cross_ref['authenticity_level']}")
        st.metric("Authenticity Score", f"{cross_ref['authenticity_score']}/100")
        st.progress(cross_ref['authenticity_score'] / 100)

        col_cr1, col_cr2 = st.columns(2)
        with col_cr1:
            st.metric("Pattern Score", f"{cross_ref['pattern_score']}/100")
        with col_cr2:
            st.metric("Reliability Score", f"{cross_ref['reliability_score']}/100")

        # Warnings
        if cross_ref['warnings']:
            st.warning("⚠️ Detected Patterns:")
            for warning in cross_ref['warnings']:
                st.markdown(f"- {warning}")

        # Summary recommendation
        st.markdown("---")
        st.subheader("📋 Overall Assessment")

        # Calculate overall score
        readability_score = results['readability']['flesch_score'] if results['readability'] else 50
        total_score = (results['probabilities'][1 if results['ml_prediction'] == "REAL" else 0] * 100 +
                       readability_score +
                       (100 - results['clickbait']['score']) +
                       results['cross_ref']['authenticity_score']) / 4

        if total_score >= 70:
            st.success(f"✅ Likely Authentic (Overall Score: {total_score:.1f}/100)")
        elif total_score >= 40:
            st.warning(f"⚠️ Needs Verification (Overall Score: {total_score:.1f}/100)")
        else:
            st.error(f"❌ Likely Misinformation (Overall Score: {total_score:.1f}/100)")

        st.caption(
            "Based on combined analysis of readability, clickbait patterns, linguistic structure, and cross-references")


# Page configuration
st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        margin-bottom: 30px;
        text-align: center;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 18px;
        font-weight: bold;
        border: none;
        padding: 10px;
        border-radius: 10px;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    .fetch-button>button {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
    }
    .result-card {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        animation: fadeIn 0.5s ease-in;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .feature-badge {
        background-color: #4CAF50;
        color: white;
        padding: 5px 10px;
        border-radius: 20px;
        font-size: 12px;
        display: inline-block;
        margin: 2px;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
    <div class="main-header">
        <h1>📰 Advanced Fake News Detection System</h1>
        <p style="font-size: 18px;">AI-Powered Analysis with Advanced Features</p>
        <p style="font-size: 14px;">Readability Score | Clickbait Detection | Linguistic Analysis | Cross-Reference Check</p>
    </div>
""", unsafe_allow_html=True)

# Load model
model, vectorizer = load_model()

if model is None or vectorizer is None:
    st.stop()

# Load dataset for random news
dataset, true_df, fake_df = load_news_dataset()

# Initialize session state for storing news text
if 'news_text' not in st.session_state:
    st.session_state.news_text = ""
if 'auto_analyze' not in st.session_state:
    st.session_state.auto_analyze = False

# Main content
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 📝 Enter News Article")

    # Create two columns for input area and buttons
    input_col, button_col = st.columns([4, 1])

    with input_col:
        # Display fetched news in a read-only format
        if st.session_state.news_text:
            st.markdown("### 📰 Current News Article")
            st.markdown("---")
            st.markdown(f"**Article Content:**")
            st.markdown(
                f"<div style='background-color: #f0f2f6; padding: 20px; border-radius: 10px; font-family: monospace; white-space: pre-wrap;'>{st.session_state.news_text}</div>",
                unsafe_allow_html=True)

            # Add a button to refresh/fetch new news
            if st.button("🔄 Fetch New News", use_container_width=True):
                if dataset is not None and len(dataset) > 0:
                    random_idx = random.randint(0, len(dataset) - 1)
                    random_news = dataset.iloc[random_idx]
                    st.session_state.news_text = random_news['news_text']
                    st.session_state.auto_analyze = True

                    # Print to terminal
                    print("\n" + "=" * 80)
                    print(f"📰 FETCHED NEWS (Index: {random_idx} | Label: {random_news['label']})")
                    print("=" * 80)
                    print(random_news['news_text'])
                    print("=" * 80 + "\n")

                    st.rerun()
                else:
                    st.error("❌ Dataset not available")
        else:
            st.info("👈 Click 'Fetch News' to load a news article for analysis")

    # In the col2 section where buttons are, after the existing fetch button, add:

    with button_col:
        st.markdown("<br>", unsafe_allow_html=True)  # Add some spacing
        # Remove the fetch button from here since we added it in the input column
        pass

    # Example buttons
    st.markdown("**Try Examples:**")
    ex_col1, ex_col2 = st.columns(2)
    # with ex_col1:
    #     if st.button("📰 Real News Example", use_container_width=True):
    #         st.session_state.news_text = """Scientists at MIT have developed a new AI system that can detect early signs of Alzheimer's disease with 95% accuracy. The breakthrough, published in Nature Medicine, uses machine learning to analyze speech patterns and could lead to earlier diagnosis and treatment options for millions of patients worldwide. The research team collected speech samples from over 1,000 participants and trained their AI model to identify subtle linguistic patterns associated with early cognitive decline."""
    #         st.session_state.auto_analyze = True
    #         st.rerun()

    with ex_col2:
        if st.button("⚠️ Fetch News Example", use_container_width=True):
            st.session_state.news_text = """SHOCKING!!! You Won't Believe What Scientists Just Discovered! This ONE WEIRD TRICK Will Change Your Life FOREVER! Big Pharma Doesn't Want You to Know About This Miracle Cure That Cures Cancer Overnight! Share This Before The Government Takes It Down! WATCH NOW!!! This is the most AMAZING discovery in human history!"""
            st.session_state.auto_analyze = True
            st.rerun()

    # Show dataset stats if available
    if dataset is not None:
        st.markdown("---")
        st.markdown("### 📊 Dataset Stats")
        col_stat1, col_stat2 = st.columns(2)
        with col_stat1:
            st.metric("Total Articles", len(dataset))
        with col_stat2:
            st.metric("Real News", len(dataset[dataset['label'] == 'REAL']))

with col2:
    st.markdown("### 🔍 Comprehensive Analysis")

    # Analyze button
    analyze_clicked = st.button("News status", type="primary", use_container_width=True)

    if analyze_clicked or st.session_state.auto_analyze:
        current_text = st.session_state.news_text

        if current_text and current_text.strip():
            with st.spinner("🔬 Performing comprehensive analysis..."):
                # Perform all analysis
                results = perform_analysis(current_text)
                # Display results
                display_results(results, current_text)

            # Reset auto_analyze flag
            if st.session_state.auto_analyze:
                st.session_state.auto_analyze = False
        else:
            st.warning("⚠️ Please enter some text to analyze")
    else:
        st.info(
            "👈 Enter a news article or click 'Fetch Random News' to get a random article, then click 'Detect Fake News'")

# About section with features explanation
st.markdown("---")
st.markdown("### 🚀 Advanced Features")

feature_col1, feature_col2, feature_col3, feature_col4 = st.columns(4)

with feature_col1:
    st.markdown("""
    #### 📖 Readability Score
    - Flesch Reading Ease
    - Grade Level Analysis
    - Text Complexity Metrics
    - Audience Accessibility
    """)

with feature_col2:
    st.markdown("""
    #### 🎯 Clickbait Detection
    - Sensational Phrases
    - Excessive Punctuation
    - ALL CAPS Detection
    - Emotional Manipulation
    """)

with feature_col3:
    st.markdown("""
    #### 🔤 Linguistic Analysis
    - Sentence Structure
    - Parts of Speech Ratios
    - Emotional Language
    - Writing Style Patterns
    """)

with feature_col4:
    st.markdown("""
    #### 🔄 Cross-Reference
    - Conspiracy Language
    - Medical Misinfo
    - Political Patterns
    - Sensational Content
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>🚀 Enhanced Fake News Detection System with 4 Advanced Features</p>
    <p>📊 Readability | 🎯 Clickbait Detection | 🔤 Linguistics | 🔄 Cross-Reference</p>
    <p style='font-size: 12px;'>Built with Python, Streamlit, and Machine Learning</p>
</div>
""", unsafe_allow_html=True)