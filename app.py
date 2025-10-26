from flask import Flask, render_template, request, jsonify
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import feedparser
import urllib.parse
from textblob import TextBlob
from datetime import datetime, timedelta

app = Flask(__name__)

# Load stock list
df = pd.read_csv('EQUITY_L.csv')  # Make sure this file exists

# Helper: Get news articles
def get_news(query):
    search_query = urllib.parse.quote(query + " stock market")
    url = f"https://news.google.com/rss/search?q={search_query}&hl=en-IN&gl=IN&ceid=IN:en"
    feed = feedparser.parse(url)

    articles = []
    for entry in feed.entries[:15]:  # top 10 news
        articles.append({
            'title': entry.title,
            'url': entry.link
        })

    # Compute average sentiment
    sentiments = []
    for article in articles:
        analysis = TextBlob(article['title'])
        sentiments.append(analysis.sentiment.polarity)
    avg_sentiment = np.mean(sentiments) if sentiments else 0

    return articles, avg_sentiment

# Helper: Predict next day price
def predict_next_day_price(symbol, scaled_sentiment):
    today = datetime.today().strftime('%Y-%m-%d')
    data = yf.download(symbol, start='2023-01-01', end=today)
    
    if data.empty:
        return None, None, None, None, None, None

    data['SMA_5'] = data['Close'].rolling(5).mean()
    data['SMA_10'] = data['Close'].rolling(10).mean()
    data['EMA_5'] = data['Close'].ewm(span=5, adjust=False).mean()

    delta = data['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    data['RSI_14'] = 100 - (100 / (1 + rs))

    EMA_12 = data['Close'].ewm(span=12, adjust=False).mean()
    EMA_26 = data['Close'].ewm(span=26, adjust=False).mean()
    data['MACD'] = EMA_12 - EMA_26
    data['MACD_signal'] = data['MACD'].ewm(span=9, adjust=False).mean()

    data['SMA_20'] = data['Close'].rolling(20).mean()
    rolling_std = data['Close'].rolling(20).std()
    data['BB_upper'] = data['SMA_20'] + 2 * data['Close'].rolling(20).std().squeeze()
    data['BB_lower'] = data['SMA_20'] - 2 * data['Close'].rolling(20).std().squeeze()


    data['Momentum_5'] = data['Close'] - data['Close'].shift(5)
    data['Return_1'] = data['Close'].pct_change(1)
    data.dropna(inplace=True)

    features = ['Close', 'SMA_5', 'SMA_10', 'EMA_5', 'RSI_14',
                'MACD', 'MACD_signal', 'SMA_20', 'BB_upper', 'BB_lower',
                'Momentum_5', 'Return_1', 'Volume']

    X = data[features].values[:-1]
    y = data['Close'].values[1:]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    model = LinearRegression()
    model.fit(X_train, y_train)

    next_day_features = X[-1].reshape(1, -1)
    predicted_price = model.predict(next_day_features).item()
    impact = np.clip(scaled_sentiment ,-1,1)*0.05 # max ±5% adjusted_price = predicted_price * (1 + impact)
    adjusted_price = predicted_price * (1 + impact)

    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    approx_variation = rmse

    last_5_data = data.tail(5).reset_index()
    last_5_data['Date'] = last_5_data['Date'].dt.strftime('%Y-%m-%d')
    last_5_records = last_5_data.to_dict(orient='records')

    return last_5_records, predicted_price, adjusted_price, rmse, r2, approx_variation

# Routes
@app.route('/', methods=['GET', 'POST'])
def index():
    articles = []
    avg_sentiment = 0
    last_data = []
    predicted_price = adjusted_price = rmse = r2 = approx_variation = None

    if request.method == 'POST':
        selected_name = request.form.get('query')
        if selected_name:
            # Get stock symbol
            row = df[df['NAME OF COMPANY'].str.upper() == selected_name.upper()]
            if not row.empty:
                symbol = row.iloc[0]['SYMBOL'] + '.NS'
                articles, avg_sentiment = get_news(selected_name)
                last_data, predicted_price, adjusted_price, rmse, r2, approx_variation = predict_next_day_price(symbol, avg_sentiment)
                

    return render_template('index.html', last_data=last_data, articles=articles,
                           avg_sentiment=avg_sentiment, predicted_price=predicted_price,
                           adjusted_price=adjusted_price, rmse=rmse, r2=r2,
                           approx_variation=approx_variation, query=request.form.get('query'))

@app.route('/suggest')
def suggest():
    q = request.args.get('q', '').upper()
    suggestions = df[df['NAME OF COMPANY'].str.upper().str.contains(q)]['NAME OF COMPANY'].tolist()[:10]
    return jsonify(suggestions)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
