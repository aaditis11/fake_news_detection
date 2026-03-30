import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings

warnings.filterwarnings('ignore')

# Download NLTK data
print("Downloading NLTK data...")
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')


def preprocess_text(text):
    """Clean and preprocess text"""
    # Convert to string
    text = str(text)

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)

    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Remove extra spaces
    text = ' '.join(text.split())

    # Tokenize
    tokens = text.split()

    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]

    # Lemmatize
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return ' '.join(tokens)


def load_and_prepare_data():
    """Load the CSV files and prepare the data"""
    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    # Load CSV files
    try:
        true_df = pd.read_csv('true.csv')
        fake_df = pd.read_csv('fake.csv')
        print("✓ CSV files loaded successfully")
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("Make sure 'true.csv' and 'fake.csv' are in the same folder as this script")
        return None

    print(f"\nTrue news articles: {len(true_df):,}")
    print(f"Fake news articles: {len(fake_df):,}")

    # Show column names
    print(f"\nColumns in true.csv: {true_df.columns.tolist()}")
    print(f"Columns in fake.csv: {fake_df.columns.tolist()}")

    # Add labels
    true_df['label'] = 'REAL'
    fake_df['label'] = 'FAKE'

    # Combine datasets
    df = pd.concat([true_df, fake_df], ignore_index=True)

    # Find text column (try common column names)
    possible_text_columns = ['text', 'content', 'article', 'body', 'headline', 'title', 'news', 'statement',
                             'description']
    text_column = None

    for col in possible_text_columns:
        if col in df.columns:
            text_column = col
            break

    if text_column is None:
        # If no standard column found, use the first string column
        for col in df.columns:
            if df[col].dtype == 'object':
                text_column = col
                break

    print(f"\n📝 Using '{text_column}' as the text column")

    # Keep only needed columns
    df = df[[text_column, 'label']]
    df.rename(columns={text_column: 'text'}, inplace=True)

    # Remove any rows with empty text
    initial_count = len(df)
    df = df[df['text'].notna()]
    df = df[df['text'].str.strip() != '']
    removed = initial_count - len(df)

    if removed > 0:
        print(f"Removed {removed} rows with empty text")

    print(f"\n✅ Total articles after cleaning: {len(df):,}")
    print("\nLabel distribution:")
    print(df['label'].value_counts())

    return df


def main():
    print("\n" + "=" * 60)
    print("🎯 FAKE NEWS DETECTION SYSTEM - TRAINING")
    print("=" * 60)

    # Step 1: Load data
    df = load_and_prepare_data()

    if df is None:
        return

    if len(df) < 100:
        print("\n⚠️ Warning: Very small dataset. Model may not be accurate.")
        print(f"   Minimum recommended: 1000 articles")

    # Step 2: Preprocess text
    print("\n" + "=" * 60)
    print("📝 PREPROCESSING TEXT")
    print("=" * 60)
    print("Cleaning text (this may take a few moments)...")

    # Show sample before preprocessing
    print("\nSample before preprocessing:")
    print(f"  {df['text'].iloc[0][:100]}...")

    df['cleaned_text'] = df['text'].apply(preprocess_text)

    # Show sample after preprocessing
    print("\nSample after preprocessing:")
    print(f"  {df['cleaned_text'].iloc[0][:100]}...")
    print("\n✓ Text preprocessing complete")

    # Step 3: Convert labels to numeric
    print("\n" + "=" * 60)
    print("🏷️ ENCODING LABELS")
    print("=" * 60)
    label_mapping = {'REAL': 1, 'FAKE': 0}
    df['label_num'] = df['label'].map(label_mapping)
    print(f"Label mapping: REAL=1, FAKE=0")

    # Step 4: Split data
    print("\n" + "=" * 60)
    print("✂️ SPLITTING DATA")
    print("=" * 60)
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'],
        df['label_num'],
        test_size=0.2,
        random_state=42,
        stratify=df['label_num']
    )
    print(f"Training samples: {len(X_train):,}")
    print(f"Test samples: {len(X_test):,}")

    # Step 5: Vectorize text
    print("\n" + "=" * 60)
    print("🔤 VECTORIZING TEXT")
    print("=" * 60)
    print("Converting text to numerical features...")

    vectorizer = TfidfVectorizer(
        max_features=10000,  # Use top 10,000 features
        ngram_range=(1, 2),  # Use single words and 2-word phrases
        stop_words='english',
        min_df=2,  # Ignore words that appear in less than 2 documents
        max_df=0.8  # Ignore words that appear in more than 80% of documents
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print(f"✓ Features created: {X_train_vec.shape[1]:,}")
    print(f"  - Training matrix shape: {X_train_vec.shape}")
    print(f"  - Test matrix shape: {X_test_vec.shape}")

    # Step 6: Train model
    print("\n" + "=" * 60)
    print("🤖 TRAINING MODEL")
    print("=" * 60)
    print("Training Logistic Regression model...")

    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        C=1.0,  # Regularization strength
        class_weight='balanced'  # Handle imbalanced classes
    )

    model.fit(X_train_vec, y_train)
    print("✓ Model training complete")

    # Step 7: Evaluate
    print("\n" + "=" * 60)
    print("📊 EVALUATING MODEL")
    print("=" * 60)

    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n✅ Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\n📈 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['FAKE', 'REAL']))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\n📊 Confusion Matrix:")
    print(f"               Predicted")
    print(f"               FAKE  REAL")
    print(f"Actual FAKE    {cm[0, 0]:5d} {cm[0, 1]:5d}")
    print(f"       REAL    {cm[1, 0]:5d} {cm[1, 1]:5d}")

    # Calculate additional metrics
    tn, fp, fn, tp = cm.ravel()
    precision_fake = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_fake = tp / (tp + fn) if (tp + fn) > 0 else 0

    print(f"\n🎯 Additional Metrics:")
    print(f"  - True Negatives (Correct FAKE): {tn}")
    print(f"  - False Positives (FAKE as REAL): {fp}")
    print(f"  - False Negatives (REAL as FAKE): {fn}")
    print(f"  - True Positives (Correct REAL): {tp}")

    # Step 8: Save model and vectorizer
    print("\n" + "=" * 60)
    print("💾 SAVING MODEL")
    print("=" * 60)

    joblib.dump(model, 'model.pkl')
    joblib.dump(vectorizer, 'vectorizer.pkl')

    print("✓ Model saved as 'model.pkl'")
    print("✓ Vectorizer saved as 'vectorizer.pkl'")

    # Step 9: Save sample predictions
    print("\n" + "=" * 60)
    print("🔍 SAMPLE PREDICTIONS")
    print("=" * 60)

    # Show 10 random samples from test set
    import numpy as np
    random_indices = np.random.choice(len(X_test), min(10, len(X_test)), replace=False)

    print("\nRandom samples from test data:")
    print("-" * 80)

    for i, idx in enumerate(random_indices, 1):
        pred = y_pred[idx]
        actual = y_test.iloc[idx]
        pred_label = "REAL" if pred == 1 else "FAKE"
        actual_label = "REAL" if actual == 1 else "FAKE"
        status = "✓" if pred == actual else "✗"

        # Get prediction probability
        prob = model.predict_proba(X_test_vec[idx])[0]
        confidence = max(prob) * 100

        # Truncate text for display
        text_preview = X_test.iloc[idx][:80] + "..." if len(X_test.iloc[idx]) > 80 else X_test.iloc[idx]

        print(f"{i}. {status} Predicted: {pred_label:5} | Actual: {actual_label:5} | Confidence: {confidence:.1f}%")
        print(f"   Text: {text_preview}")
        print()

    # Feature importance (top words)
    print("\n" + "=" * 60)
    print("🔑 TOP PREDICTIVE WORDS")
    print("=" * 60)

    feature_names = vectorizer.get_feature_names_out()
    if hasattr(model, 'coef_'):
        # Get top words for REAL news
        real_coef = model.coef_[0]
        top_real_idx = real_coef.argsort()[-10:][::-1]
        top_real_words = [feature_names[i] for i in top_real_idx]

        # Get top words for FAKE news
        fake_coef = -model.coef_[0]
        top_fake_idx = fake_coef.argsort()[-10:][::-1]
        top_fake_words = [feature_names[i] for i in top_fake_idx]

        print("\n📰 Top words indicating REAL news:")
        for i, word in enumerate(top_real_words, 1):
            print(f"  {i}. {word}")

        print("\n⚠️ Top words indicating FAKE news:")
        for i, word in enumerate(top_fake_words, 1):
            print(f"  {i}. {word}")

    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("\n🚀 Next steps:")
    print("1. Run: streamlit run app.py")
    print("2. Open your browser to http://localhost:8501")
    print("3. Start detecting fake news!")
    print("\n💡 Tips for better accuracy:")
    print("  - Add more training data")
    print("  - Try different algorithms (Random Forest, SVM)")
    print("  - Experiment with feature engineering")
    print("  - Use deep learning models (BERT, LSTM)")


if __name__ == "__main__":
    main()