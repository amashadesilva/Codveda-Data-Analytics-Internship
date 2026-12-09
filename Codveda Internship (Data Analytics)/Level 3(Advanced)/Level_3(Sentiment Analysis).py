
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import re
from pathlib import Path
from collections import Counter
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from textblob import TextBlob
from wordcloud import WordCloud

import nltk

sys.stdout.reconfigure(encoding='utf-8')

output_dir = Path('Level3_Sentiment_Analysis_Output')
output_dir.mkdir(exist_ok=True)


df = pd.read_csv('3) Sentiment dataset.csv')

print("Original Dataset:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())


df = df.drop(
    columns=['Unnamed: 0.1', 'Unnamed: 0'],
    errors='ignore'
)

df['Sentiment'] = df['Sentiment'].fillna('').str.strip()

df['Text'] = df['Text'].fillna('').str.strip()

df = df[df['Text'] != ''].copy()

print("\nMissing Text Values:")
print(df['Text'].isnull().sum())

print("\nEmpty Text Values:")
print((df['Text'] == '').sum())

print("\nDuplicate Text Entries:")
print(df['Text'].duplicated().sum())

df = df.drop_duplicates(
    subset=['Text'],
    keep='first'
).copy()

print("\nDataset Shape After Cleaning:")
print(df.shape)

print("\nRemaining Duplicate Texts:")
print(df['Text'].duplicated().sum())


df['Timestamp'] = pd.to_datetime(
    df['Timestamp'],
    errors='coerce'
)

print("\nTimestamp Data Type:")
print(df['Timestamp'].dtype)

print("\nInvalid Timestamps:")
print(df['Timestamp'].isnull().sum())


print("\nOriginal Sentiment Counts:")
print(df['Sentiment'].value_counts().head(20))


sentiment_counts = df['Sentiment'].value_counts().head(15)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=sentiment_counts.values,
    y=sentiment_counts.index
)

plt.title('Top 15 Most Frequent Original Sentiments')
plt.xlabel('Number of Posts')
plt.ylabel('Sentiment')

plt.tight_layout()

plt.savefig(
    output_dir / '01_Original_Sentiment_Distribution.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


df['Cleaned_Text'] = df['Text'].apply(clean_text)

print("\nCleaned Text:")
print(df[['Text', 'Cleaned_Text']].head(10))


nltk.download('stopwords', quiet=True)

stop_words = set(stopwords.words('english'))

print("\nNumber of English Stopwords:")
print(len(stop_words))


def remove_stopwords(text):
    words = text.split()

    filtered_words = [
        word for word in words
        if word not in stop_words
    ]

    return ' '.join(filtered_words)


df['Processed_Text'] = df['Cleaned_Text'].apply(
    remove_stopwords
)

print("\nProcessed Text:")
print(df[['Cleaned_Text', 'Processed_Text']].head(10))


stemmer = PorterStemmer()


def stem_text(text):
    words = text.split()

    stemmed_words = [
        stemmer.stem(word)
        for word in words
    ]

    return ' '.join(stemmed_words)


df['Stemmed_Text'] = df['Processed_Text'].apply(
    stem_text
)

print("\nStemmed Text:")
print(df[['Processed_Text', 'Stemmed_Text']].head(10))


def get_polarity(text):
    return TextBlob(text).sentiment.polarity


df['Polarity'] = df['Cleaned_Text'].apply(
    get_polarity
)


def classify_sentiment(score):

    if score > 0:
        return 'Positive'

    elif score < 0:
        return 'Negative'

    else:
        return 'Neutral'


df['Predicted_Sentiment'] = df['Polarity'].apply(
    classify_sentiment
)


print("\nSentiment Predictions:")
print(
    df[['Text', 'Polarity', 'Predicted_Sentiment']].head(15)
)

print("\nPredicted Sentiment Counts:")
print(df['Predicted_Sentiment'].value_counts())


predicted_counts = df['Predicted_Sentiment'].value_counts()

plt.figure(figsize=(8, 5))

sns.barplot(
    x=predicted_counts.index,
    y=predicted_counts.values
)

plt.title('Predicted Sentiment Distribution')
plt.xlabel('Sentiment')
plt.ylabel('Number of Posts')

plt.tight_layout()

plt.savefig(
    output_dir / '02_Predicted_Sentiment_Distribution.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


positive_emotions = [
    'Positive', 'Joy', 'Excitement', 'Contentment',
    'Gratitude', 'Serenity', 'Happy', 'Awe',
    'Acceptance', 'Pride', 'Elation', 'Hope',
    'Love', 'Happiness', 'Optimism', 'Relief',
    'Satisfaction', 'Inspiration', 'Amusement',
    'Euphoria', 'Enthusiasm', 'Determination',
    'Empowerment', 'Hopeful', 'Admiration',
    'Calmness', 'Compassion', 'Tenderness',
    'Fulfillment', 'Reverence', 'Thrill',
    'Enchantment'
]

negative_emotions = [
    'Negative', 'Despair', 'Grief', 'Sad',
    'Loneliness', 'Embarrassed', 'Anger', 'Fear',
    'Disgust', 'Frustration', 'Sadness', 'Anxiety',
    'Hate', 'Heartbreak', 'Regret', 'Shame',
    'Melancholy', 'Bitterness', 'Betrayal',
    'Numbness', 'Overwhelmed', 'Frustrated',
    'Desolation'
]


def group_sentiment(emotion):

    if emotion in positive_emotions:
        return 'Positive'

    elif emotion in negative_emotions:
        return 'Negative'

    elif emotion == 'Neutral':
        return 'Neutral'

    else:
        return 'Unclassified'


df['Original_Sentiment_Group'] = df['Sentiment'].apply(
    group_sentiment
)


print("\nOriginal Sentiment Groups:")
print(df['Original_Sentiment_Group'].value_counts())


print("\nUnclassified Original Sentiments:")
print(
    df.loc[
        df['Original_Sentiment_Group'] == 'Unclassified',
        'Sentiment'
    ].value_counts()
)


comparison_df = df[
    df['Original_Sentiment_Group'] != 'Unclassified'
].copy()


comparison = pd.crosstab(
    comparison_df['Original_Sentiment_Group'],
    comparison_df['Predicted_Sentiment']
)


print("\nOriginal vs Predicted Sentiment:")
print(comparison)


plt.figure(figsize=(8, 5))

sns.heatmap(
    comparison,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title('Original vs TextBlob Sentiment Comparison')
plt.xlabel('TextBlob Predicted Sentiment')
plt.ylabel('Original Sentiment Group')

plt.tight_layout()

plt.savefig(
    output_dir / '03_Original_vs_Predicted_Sentiment.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


all_words = ' '.join(
    df['Processed_Text']
).split()

word_counts = Counter(all_words)

most_common_words = word_counts.most_common(15)

print("\nTop 15 Most Frequent Words:")
print(most_common_words)


words = [item[0] for item in most_common_words]
counts = [item[1] for item in most_common_words]


plt.figure(figsize=(10, 6))

sns.barplot(
    x=counts,
    y=words
)

plt.title('Top 15 Most Frequent Words')
plt.xlabel('Frequency')
plt.ylabel('Words')

plt.tight_layout()

plt.savefig(
    output_dir / '04_Top_15_Words.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


all_text = ' '.join(df['Processed_Text'])

if all_text.strip():

    wordcloud = WordCloud(
        width=1000,
        height=500,
        background_color='white',
        max_words=100
    ).generate(all_text)

    plt.figure(figsize=(12, 6))

    plt.imshow(
        wordcloud,
        interpolation='bilinear'
    )

    plt.axis('off')

    plt.title('Word Cloud of Social Media Posts')

    plt.tight_layout()

    plt.savefig(
        output_dir / '05_Word_Cloud.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()


df['Platform'] = df['Platform'].fillna('').str.strip()

platform_sentiment = pd.crosstab(
    df['Platform'],
    df['Predicted_Sentiment']
)

print("\nPlatform Sentiment Distribution:")
print(platform_sentiment)


platform_sentiment.plot(
    kind='bar',
    stacked=True,
    figsize=(9, 6)
)

plt.title('Sentiment Distribution by Social Media Platform')
plt.xlabel('Platform')
plt.ylabel('Number of Posts')
plt.xticks(rotation=0)
plt.legend(title='Predicted Sentiment')

plt.tight_layout()

plt.savefig(
    output_dir / '06_Platform_Sentiment_Distribution.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


platform_percentage = pd.crosstab(
    df['Platform'],
    df['Predicted_Sentiment'],
    normalize='index'
) * 100

print("\nPlatform Sentiment Percentage:")
print(platform_percentage.round(2))


platform_percentage.plot(
    kind='bar',
    stacked=True,
    figsize=(9, 6)
)

plt.title('Sentiment Percentage by Social Media Platform')
plt.xlabel('Platform')
plt.ylabel('Percentage of Posts')
plt.xticks(rotation=0)
plt.legend(title='Predicted Sentiment')

plt.tight_layout()

plt.savefig(
    output_dir / '07_Platform_Sentiment_Percentage.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


df['Month_Year'] = df['Timestamp'].dt.to_period('M')

monthly_sentiment = pd.crosstab(
    df['Month_Year'],
    df['Predicted_Sentiment']
)

print("\nMonthly Sentiment:")
print(monthly_sentiment)


monthly_sentiment.index = monthly_sentiment.index.astype(str)

monthly_sentiment.plot(
    kind='line',
    figsize=(14, 6),
    marker='o'
)

plt.title('Monthly Sentiment Trends')
plt.xlabel('Month')
plt.ylabel('Number of Posts')
plt.legend(title='Predicted Sentiment')
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    output_dir / '08_Monthly_Sentiment_Trends.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


df['Country'] = df['Country'].fillna('').str.strip()

country_sentiment = pd.crosstab(
    df['Country'],
    df['Predicted_Sentiment']
)

print("\nCountry Sentiment Distribution:")
print(country_sentiment.head(15))


top_countries = df['Country'].value_counts().head(10).index

country_sentiment.loc[top_countries].plot(
    kind='bar',
    stacked=True,
    figsize=(12, 6)
)

plt.title('Sentiment Distribution by Top 10 Countries')
plt.xlabel('Country')
plt.ylabel('Number of Posts')
plt.xticks(rotation=45)
plt.legend(title='Predicted Sentiment')

plt.tight_layout()

plt.savefig(
    output_dir / '09_Country_Sentiment_Distribution.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()


df.to_csv(
    output_dir / 'Sentiment_Analysis_Final.csv',
    index=False
)

comparison.to_csv(
    output_dir / 'Sentiment_Comparison.csv'
)

print("\nFinal Dataset Exported Successfully!")
print("\nAll Visualizations Saved Successfully!")
print("\nLevel 3 - Sentiment Analysis Completed!")
