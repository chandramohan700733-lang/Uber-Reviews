import streamlit as st
import pandas as pd
import plotly.express as px
from textblob import TextBlob
from wordcloud import WordCloud
import matplotlib.pyplot as plt

st.set_page_config(page_title="Uber Reviews Dashboard", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv("uber_reviews_without_reviewid.csv")
    df['at'] = pd.to_datetime(df['at'])
    df['content'] = df['content'].fillna("")
    return df

df = load_data()

# ---------------- SIDEBAR FILTERS ----------------
st.sidebar.title("Filters")

rating_filter = st.sidebar.multiselect(
    "Select Rating",
    options=sorted(df['score'].unique()),
    default=sorted(df['score'].unique())
)

version_filter = st.sidebar.multiselect(
    "Select App Version",
    options=df['appVersion'].unique(),
    default=df['appVersion'].unique()
)

filtered_df = df[
    (df['score'].isin(rating_filter)) &
    (df['appVersion'].isin(version_filter))
]

# ---------------- KPI SECTION ----------------
st.title("🚗 Uber Reviews Analytics Dashboard")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Reviews", len(filtered_df))
col2.metric("Average Rating", round(filtered_df['score'].mean(), 2))
col3.metric("5-Star %", round((filtered_df['score']==5).mean()*100,2))
col4.metric("Avg Thumbs Up", round(filtered_df['thumbsUpCount'].mean(),2))

# ---------------- RATING DISTRIBUTION ----------------
st.subheader("⭐ Rating Distribution")

fig_rating = px.histogram(filtered_df, x="score", nbins=5, color="score")
st.plotly_chart(fig_rating, use_container_width=True)

# ---------------- TIME TREND ----------------
st.subheader("📈 Reviews Over Time")

time_df = filtered_df.groupby(filtered_df['at'].dt.date).size().reset_index(name="count")
fig_time = px.line(time_df, x="at", y="count")
st.plotly_chart(fig_time, use_container_width=True)

# ---------------- SENTIMENT ANALYSIS ----------------
st.subheader("🧠 Sentiment Analysis")

def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

filtered_df['sentiment'] = filtered_df['content'].apply(get_sentiment)

sentiment_counts = filtered_df['sentiment'].value_counts().reset_index()
sentiment_counts.columns = ["Sentiment", "Count"]

fig_sentiment = px.pie(sentiment_counts, names="Sentiment", values="Count")
st.plotly_chart(fig_sentiment, use_container_width=True)

# ---------------- WORD CLOUD ----------------
st.subheader("🔥 Most Common Words")

text = " ".join(filtered_df['content'])
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
st.pyplot(plt)

# ---------------- VERSION ANALYSIS ----------------
st.subheader("📦 App Version vs Average Rating")

version_rating = filtered_df.groupby("appVersion")['score'].mean().reset_index()
fig_version = px.bar(version_rating, x="appVersion", y="score")
st.plotly_chart(fig_version, use_container_width=True)

#------Thumbs Up Analysis------
st.subheader("👍 ThumbsUpCount Distribution")

fig_thumbs = px.histogram(
    filtered_df, x="thumbsUpCount", nbins=50
)
fig_thumbs.update_layout(xaxis_title="Thumbs Up Count", yaxis_title="Number of Reviews")
st.plotly_chart(fig_thumbs, use_container_width=True)

st.subheader("🧠 Sentiment vs ⭐ Rating")

sent_rating = filtered_df.groupby(["sentiment", "score"]).size().reset_index(name="count")

fig_sent_rating = px.bar(
    sent_rating,
    x="score",
    y="count",
    color="sentiment",
    barmode="group"
)
fig_sent_rating.update_layout(xaxis_title="Rating", yaxis_title="Number of Reviews")
st.plotly_chart(fig_sent_rating, use_container_width=True)

#-------SCATTER PLOT-------Rating vs ThumbsUpCount--------
st.subheader("⭐ Rating vs 👍 ThumbsUpCount")

fig_scatter = px.scatter(
    filtered_df,
    x="score",
    y="thumbsUpCount",
    hover_data=["content", "appVersion"],
    opacity=0.6
)
fig_scatter.update_layout(xaxis_title="Rating", yaxis_title="Thumbs Up Count")
st.plotly_chart(fig_scatter, use_container_width=True)



#-------Data Table-------
st.subheader("🔎 Review Explorer")

st.dataframe(filtered_df)
# -- DOWNLOAD OPTION
st.download_button(
    label="Download Filtered Data",
    data=filtered_df.to_csv(index=False),
    file_name="filtered_uber_reviews.csv",
    mime="text/csv"
)