import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

nltk.download('vader_lexicon')

data = pd.read_csv("tweets.csv")

sia = SentimentIntensityAnalyzer()

def sentiment(text):
    score = sia.polarity_scores(text)['compound']
    if score > 0.05:
        return "Positive"
    elif score < -0.05:
        return "Negative"
    else:
        return "Neutral"

data['Sentiment'] = data['tweet'].apply(sentiment)
print(data)
