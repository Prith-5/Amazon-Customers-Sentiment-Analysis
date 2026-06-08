import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import re

def load_and_clean_data(file_path):
    """Loads the Amazon review CSV file and checks structure."""
    df = pd.read_csv(file_path)
    
    # Strip any accidental whitespaces from text columns
    string_cols = ['Product_Category', 'Review_Text']
    for col in string_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            
    # Ensure Review_Date is converted into a proper datetime format
    df['Review_Date'] = pd.to_datetime(df['Review_Date'])
    
    return df

def clean_text(text):
    """Preprocesses raw review sentences into clean lowercase words."""
    if not isinstance(text, str):
        return ""
    # 1. Convert text to lowercase
    text = text.lower()
    # 2. Remove special characters and punctuation symbols
    text = re.sub(re.compile(r'[^a-z\s]'), '', text)
    # 3. Trim accidental double whitespaces
    text = text.strip()
    return text

def rule_based_sentiment(cleaned_text):
    """Classifies sentiment by checking text against specialized keyword lexicons."""
    positive_words = {'love', 'great', 'excellent', 'best', 'satisfied', 'good', 'perfectly', 'recommend', 'fast'}
    negative_words = {'terrible', 'broke', 'poor', 'waste', 'disappointed', 'cheap', 'worst', 'awful', 'defective', 'bad'}
    
    words = cleaned_text.split()
    pos_count = sum(1 for word in words if word in positive_words)
    neg_count = sum(1 for word in words if word in negative_words)
    
    if pos_count > neg_count:
        return 'Positive'
    elif neg_count > pos_count:
        return 'Negative'
    else:
        return 'Neutral'

def create_sentiment_dashboard(df, output_dir):
    """Compiles individual graphs into a single professional dashboard layout."""
    sns.set_theme(style="whitegrid")
    
    # Create a clean 2x2 layout canvas
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle('Amazon Customer Feedback & Sentiment Executive Dashboard', fontsize=22, fontweight='bold', y=0.96)

    # 1. Share of Customer Sentiment (Top Left)
    sentiment_counts = df['Sentiment'].value_counts()
    axes[0,0].pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%', 
                 colors=['#2ca02c', '#d62728', '#ff7f0e'], startangle=90, 
                 textprops={'fontsize': 12, 'fontweight': 'bold'})
    axes[0,0].set_title('Overall Share of Customer Sentiment', fontsize=14, pad=10)

    # 2. Average Product Rating by Category (Top Right)
    cat_rating = df.groupby('Product_Category')['Rating'].mean().reset_index().sort_values(by='Rating', ascending=False)
    sns.barplot(x='Product_Category', y='Rating', data=cat_rating, ax=axes[0,1], palette='viridis')
    axes[0,1].set_title('Average Star Rating by Product Category', fontsize=14, pad=10)
    axes[0,1].set_ylabel('Average Rating (1-5 Stars)')
    axes[0,1].set_xlabel('Product Category')
    axes[0,1].set_ylim(1, 5)

    # 3. Sentiment Breakdown Across Categories (Bottom Left)
    # Map colors cleanly to keep colors consistent across charts
    sentiment_colors = {'Positive': '#2ca02c', 'Neutral': '#ff7f0e', 'Negative': '#d62728'}
    sns.countplot(x='Product_Category', hue='Sentiment', data=df, ax=axes[1,0], palette=sentiment_colors)
    axes[1,0].set_title('Sentiment Distribution Across Store Categories', fontsize=14, pad=10)
    axes[1,0].set_xlabel('Product Category')
    axes[1,0].set_ylabel('Number of Reviews')
    axes[1,0].legend(title='Sentiment')

    # 4. Sentiment Trend Timeline (Bottom Right)
    df['Month'] = df['Review_Date'].dt.to_period('M').astype(str) # String cast prevents axis rendering bugs
    trend_df = df.groupby(['Month', 'Sentiment']).size().unstack().fillna(0)
    # The columns are sorted alphabetically: ['Negative', 'Neutral', 'Positive']
    trend_df.plot(kind='line', marker='o', ax=axes[1,1], color=['#d62728', '#ff7f0e', '#2ca02c'], linewidth=2)
    axes[1,1].set_title('Customer Sentiment Trajectory (Timeline Trend)', fontsize=14, pad=10)
    axes[1,1].set_ylabel('Review Volume')
    axes[1,1].set_xlabel('Timeline (Monthly)')
    axes[1,1].legend(title='Sentiment')

    # Prevent margin or label text cutoffs
    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    
    # Save the absolute high-res visual grid
    output_path = os.path.join(output_dir, 'amazon_sentiment_dashboard.png')
    plt.savefig(output_path, dpi=300)
    plt.close()

def main():
    print("🚀 Initializing Amazon Sentiment Analysis Pipeline...")
    
    # Determine local folder directory paths automatically
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, 'amazon_reviews.csv')
    output_dir = os.path.join(script_dir, 'output')

    # Establish output space if not present
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"📁 Created 'output' folder at: {output_dir}")

    try:
        # 1. Load Data
        df = load_and_clean_data(data_path)
        print("✅ Amazon review database connected successfully.")

        # 2. Preprocessing Data Cleaning
        print("洗 Preprocessing and cleaning customer review text...")
        df['Cleaned_Text'] = df['Review_Text'].apply(clean_text)

        # 3. Sentiment Analytics Extraction
        print("🧠 Classification Engine running (Positive / Neutral / Negative)...")
        df['Sentiment'] = df['Cleaned_Text'].apply(rule_based_sentiment)
        
        # Output KPI metrics to console
        total_reviews = len(df)
        pos_pct = (df['Sentiment'] == 'Positive').sum() / total_reviews * 100
        print(f"\n📈 --- SENTIMENT ANALYSIS HIGHLIGHTS ---")
        print(f"🔹 Total Reviews Evaluated: {total_reviews}")
        print(f"🟢 Positive Sentiment Ratio: {pos_pct:.2f}%")
        print(f"⭐ Average Store Rating: {df['Rating'].mean():.2f} / 5.00 Stars\n")

        # 4. Compile Unified Graphic Dashboard
        create_sentiment_dashboard(df, output_dir)
        print(f"📊 Dashboard compiled perfectly! High-res chart saved to:\n📁 {output_dir}\\amazon_sentiment_dashboard.png")
        
    except FileNotFoundError:
        print(f"❌ Error: Could not find 'amazon_reviews.csv'.")
        print(f"Please ensure your CSV data file is placed directly inside: {script_dir}")
    except Exception as e:
        print(f"⚠️ Pipeline execution halted due to error: {e}")

if __name__ == '__main__':
    main()