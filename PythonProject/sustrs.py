from flask import Flask, render_template_string, request, jsonify, session, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
import pandas as pd
import numpy as np
from scipy import stats
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import requests
import json
from datetime import datetime, timedelta
import time
from functools import lru_cache
import sqlite3
import os
from bs4 import BeautifulSoup
import aiohttp
import asyncio
import jwt
from functools import wraps
import logging

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here-change-in-production'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///real_estate.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Инициализация расширений
db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'


# Модели базы данных
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(120), nullable=False)
    api_key = db.Column(db.String(120), unique=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Property(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    external_id = db.Column(db.String(100), unique=True)
    source = db.Column(db.String(50))
    district = db.Column(db.String(100))
    property_type = db.Column(db.String(50))
    price = db.Column(db.Float)
    area = db.Column(db.Float)
    rooms = db.Column(db.Integer)
    floor = db.Column(db.Integer)
    total_floors = db.Column(db.Integer)
    year_built = db.Column(db.Integer)
    price_per_m2 = db.Column(db.Float)
    address = db.Column(db.String(200))
    latitude = db.Column(db.Float)
    longitude = db.Column(db.Float)
    description = db.Column(db.Text)
    url = db.Column(db.String(300))
    parsed_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_active = db.Column(db.Boolean, default=True)


class PriceHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    district = db.Column(db.String(100))
    property_type = db.Column(db.String(50))
    price_per_m2 = db.Column(db.Float)
    date = db.Column(db.Date)
    source = db.Column(db.String(50))


class APILog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    endpoint = db.Column(db.String(100))
    parameters = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)


# Создание таблиц
with app.app_context():
    db.create_all()


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# Конфигурация API ключей
API_KEYS = {
    'cian': os.getenv('CIAN_API_KEY', 'demo-cian-api-key'),
    'avito': os.getenv('AVITO_API_KEY', 'demo-avito-api-key'),
    'yandex_realty': os.getenv('YANDEX_REALTY_API_KEY', 'demo-yandex-key'),
    'domclick': os.getenv('DOMCLICK_API_KEY', 'demo-domclick-key')
}


# Декоратор для аутентификации API
def api_key_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('X-API-Key') or request.args.get('api_key')
        if not api_key:
            return jsonify({'error': 'API key required'}), 401
        user = User.query.filter_by(api_key=api_key).first()
        if not user:
            return jsonify({'error': 'Invalid API key'}), 401
        log_entry = APILog(
            user_id=user.id,
            endpoint=request.endpoint,
            parameters=str(request.args)
        )
        db.session.add(log_entry)
        db.session.commit()
        return f(*args, **kwargs)

    return decorated_function


# Модель прогнозирования цен
class PricePredictor:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False

    def prepare_features(self, historical_data):
        df = pd.DataFrame(historical_data)
        df['date'] = pd.to_datetime(df['date'])
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['quarter'] = df['date'].dt.quarter
        district_dummies = pd.get_dummies(df['district'], prefix='district')
        df = pd.concat([df, district_dummies], axis=1)
        return df

    def train(self, historical_data):
        df = self.prepare_features(historical_data)
        features = ['year', 'month', 'quarter'] + \
                   [col for col in df.columns if col.startswith('district_')]
        X = df[features]
        y = df['price_per_m2']
        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True
        y_pred = self.model.predict(X_scaled)
        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        return mse, r2

    def predict(self, future_dates, districts):
        if not self.is_trained:
            raise ValueError("Модель не обучена")
        predictions = []
        for date in future_dates:
            for district in districts:
                features = {
                    'year': date.year,
                    'month': date.month,
                    'quarter': (date.month - 1) // 3 + 1
                }
                district_list = ['Центральный', 'Восточный', 'Западный', 'Северный', 'Южный']
                for d in district_list:
                    features[f'district_{d}'] = 1 if d == district else 0
                feature_df = pd.DataFrame([features])
                for col in self.scaler.feature_names_in_:
                    if col not in feature_df.columns:
                        feature_df[col] = 0
                feature_df = feature_df[self.scaler.feature_names_in_]
                X_scaled = self.scaler.transform(feature_df)
                predicted_price = self.model.predict(X_scaled)[0]
                predictions.append({
                    'date': date,
                    'district': district,
                    'predicted_price': max(0, predicted_price)
                })
        return pd.DataFrame(predictions)


# Основной класс для работы с недвижимостью
class RealEstateManager:
    def __init__(self):
        self.districts = ['Центральный', 'Восточный', 'Западный', 'Северный', 'Южный']
        self.price_predictor = PricePredictor()

        # Координаты для Ханты-Мансийска (основные районы)
        self.district_coordinates = {
            'Центральный': {'lat': 61.003, 'lon': 69.002, 'radius': 0.01},
            'Восточный': {'lat': 61.005, 'lon': 69.052, 'radius': 0.015},
            'Западный': {'lat': 61.003, 'lon': 68.952, 'radius': 0.012},
            'Северный': {'lat': 61.023, 'lon': 69.002, 'radius': 0.01},
            'Южный': {'lat': 60.983, 'lon': 69.002, 'radius': 0.01}
        }

        # Основные достопримечательности Ханты-Мансийска
        self.landmarks = {
            'Археопарк': [61.0175, 69.0010],
            'Биатлонный центр': [60.9910, 69.0210],
            'Технопарк': [61.0020, 69.0520],
            'Аэропорт': [61.0280, 69.0860],
            'Речной порт': [60.9970, 68.9650],
            'Югорский университет': [61.0080, 69.0380],
            'Центральная площадь': [61.0035, 69.0015]
        }

    def get_sample_properties(self, **filters):
        np.random.seed(42)
        properties = []
        property_types = ['квартира', 'дом', 'коммерция']

        for i in range(100):
            district = np.random.choice(self.districts)
            prop_type = np.random.choice(property_types)

            # Генерация координат в пределах района
            district_coords = self.district_coordinates[district]
            lat = district_coords['lat'] + np.random.uniform(-district_coords['radius'], district_coords['radius'])
            lon = district_coords['lon'] + np.random.uniform(-district_coords['radius'], district_coords['radius'])

            if prop_type == 'квартира':
                rooms = np.random.choice([1, 2, 3, 4])
                area = np.random.uniform(30, 120)
                floor = np.random.randint(1, 25)
                total_floors = np.random.randint(5, 25)
                year_built = np.random.randint(1990, 2023)
                base_prices = {
                    'Центральный': 120000,
                    'Восточный': 90000,
                    'Западный': 85000,
                    'Северный': 80000,
                    'Южный': 95000
                }
                price_per_m2 = base_prices[district] * np.random.uniform(0.8, 1.2)
                price = int(area * price_per_m2)

            elif prop_type == 'дом':
                area = np.random.uniform(80, 300)
                year_built = np.random.randint(1980, 2023)
                base_prices = {
                    'Центральный': 150000,
                    'Восточный': 110000,
                    'Западный': 100000,
                    'Северный': 90000,
                    'Южный': 120000
                }
                price_per_m2 = base_prices[district] * np.random.uniform(0.7, 1.3)
                price = int(area * price_per_m2)
                rooms = np.random.randint(3, 8)
                floor = 1
                total_floors = 1

            else:
                area = np.random.uniform(50, 500)
                base_prices = {
                    'Центральный': 180000,
                    'Восточный': 130000,
                    'Западный': 120000,
                    'Северный': 100000,
                    'Южный': 140000
                }
                price_per_m2 = base_prices[district] * np.random.uniform(0.6, 1.4)
                price = int(area * price_per_m2)
                rooms = 0
                floor = np.random.randint(1, 10)
                total_floors = np.random.randint(5, 15)
                year_built = np.random.randint(1995, 2023)

            property_data = {
                'id': i,
                'external_id': f'sample_{i}',
                'source': 'sample',
                'district': district,
                'property_type': prop_type,
                'price': price,
                'area': round(area, 1),
                'rooms': rooms,
                'floor': floor,
                'total_floors': total_floors,
                'year_built': year_built,
                'price_per_m2': int(price / area),
                'address': f'{district} район, ул. Примерная, д. {i + 1}',
                'description': f'{prop_type} в {district} районе',
                'latitude': lat,
                'longitude': lon,
                'url': f'https://example.com/property/{i}'
            }

            if filters.get('district') and property_data['district'] != filters['district']:
                continue
            if filters.get('property_type') and property_data['property_type'] != filters['property_type']:
                continue
            if filters.get('rooms') and property_data['rooms'] != filters['rooms']:
                continue
            if filters.get('price_min') and property_data['price'] < filters['price_min']:
                continue
            if filters.get('price_max') and property_data['price'] > filters['price_max']:
                continue
            if filters.get('area_min') and property_data['area'] < filters['area_min']:
                continue

            properties.append(property_data)

        return properties

    def get_historical_prices(self, district=None, property_type='квартира'):
        dates = pd.date_range(start='2020-01-01', end=datetime.now(), freq='M')
        historical_data = []
        base_prices_2020 = {
            'Центральный': 80000, 'Восточный': 60000, 'Западный': 55000,
            'Северный': 50000, 'Южный': 65000
        }

        for date in dates:
            year_factor = 1 + (date.year - 2020) * 0.08
            month_variation = np.random.uniform(0.95, 1.05)

            for district_name in self.districts:
                if district and district_name != district:
                    continue
                base_price = base_prices_2020[district_name] * year_factor * month_variation
                price_per_m2 = int(base_price)
                historical_data.append({
                    'date': date,
                    'district': district_name,
                    'price_per_m2': price_per_m2,
                    'type': property_type
                })

        return historical_data


# Инициализация менеджера
real_estate_manager = RealEstateManager()


# Функции для визуализации
def create_main_plots():
    properties = real_estate_manager.get_sample_properties()
    df = pd.DataFrame(properties)
    price_fig = px.box(
        df,
        x='property_type',
        y='price',
        title='Распределение цен по типам недвижимости',
        labels={'property_type': 'Тип недвижимости', 'price': 'Цена (руб)'}
    )
    district_avg = df.groupby('district')['price_per_m2'].mean().reset_index()
    district_fig = px.bar(
        district_avg,
        x='district',
        y='price_per_m2',
        title='Средняя цена за м² по районам',
        labels={'district': 'Район', 'price_per_m2': 'Цена за м² (руб)'},
        color='price_per_m2'
    )
    return {
        'price_distribution': price_fig.to_html(full_html=False, include_plotlyjs=False),
        'district_comparison': district_fig.to_html(full_html=False, include_plotlyjs=False)
    }


def create_price_map(properties):
    if not properties:
        return "<div class='alert alert-warning'>Нет данных для отображения</div>"
    df = pd.DataFrame(properties)
    fig = px.scatter_mapbox(
        df,
        lat="latitude",
        lon="longitude",
        color="price",
        size="area",
        hover_name="property_type",
        hover_data={
            "price": ":.0f",
            "area": ":.1f",
            "rooms": True,
            "district": True,
            "price_per_m2": ":.0f"
        },
        color_continuous_scale="viridis",
        zoom=10,
        height=500,
        title="Карта цен на недвижимость в Ханты-Мансийске"
    )
    fig.update_layout(mapbox_style="open-street-map")
    fig.update_layout(margin={"r": 0, "t": 30, "l": 0, "b": 0})
    return fig.to_html(full_html=False, include_plotlyjs=False)


def create_enhanced_price_map(properties):
    """Создание улучшенной карты Plotly с дополнительной информацией"""
    if not properties:
        return "<div class='alert alert-warning'>Нет данных для отображения</div>"

    df = pd.DataFrame(properties)

    # Создаем подписи для hover
    df['hover_info'] = df.apply(
        lambda x: f"<b>{x['property_type'].title()} • {x['rooms']} комн.</b><br>"
                  f"Цена: {x['price']:,.0f} руб<br>"
                  f"Площадь: {x['area']} м²<br>"
                  f"Цена за м²: {x['price_per_m2']:,.0f} руб<br>"
                  f"Район: {x['district']}<br>"
                  f"Адрес: {x['address']}",
        axis=1
    )

    fig = px.scatter_mapbox(
        df,
        lat="latitude",
        lon="longitude",
        color="price",
        size="area",
        hover_name="hover_info",
        color_continuous_scale="viridis",
        zoom=10,
        height=600,
        title="<b>Карта цен на недвижимость в Ханты-Мансийске</b>",
        labels={"price": "Цена (руб)"}
    )

    # Настройка внешнего вида
    fig.update_layout(
        mapbox_style="open-street-map",
        margin={"r": 0, "t": 50, "l": 0, "b": 0},
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(size=12),
        title_x=0.5,
        title_font_size=20
    )

    # Настройка цветовой шкалы
    fig.update_coloraxes(
        colorbar_title="Цена, руб",
        colorbar_tickformat=",d"
    )

    return fig.to_html(
        full_html=False,
        include_plotlyjs=True,
        config={
            'displayModeBar': True,
            'scrollZoom': True,
            'modeBarButtonsToAdd': ['resetViewMapbox']
        }
    )


def convert_to_serializable(obj):
    """Конвертирует объект в сериализуемый формат для JSON"""
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    elif isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    elif isinstance(obj, (dict,)):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list,)):
        return [convert_to_serializable(item) for item in obj]
    else:
        return obj


# HTML шаблоны
main_html = """
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Анализ недвижимости Ханты-Мансийска</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body { font-family: Arial, sans-serif; background-color: #f8f9fa; }
        .dashboard-container { padding: 20px; }
        .plot-card { margin-bottom: 20px; }
        .navbar { margin-bottom: 20px; }
        .nav-link.active { font-weight: bold; }
        .stat-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }
        .map-link { text-decoration: none; color: #0d6efd; }
        .map-link:hover { color: #0a58ca; }
    </style>
</head>
<body>
    <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
        <div class="container-fluid">
            <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
            <div class="navbar-nav">
                <a class="nav-link {% if active_page == 'main' %}active{% endif %}" href="/">Главная</a>
                <a class="nav-link {% if active_page == 'search' %}active{% endif %}" href="/search">Поиск</a>
                <a class="nav-link {% if active_page == 'plotly_map' %}active{% endif %}" href="/plotly_map">Карта Plotly</a>
                <a class="nav-link {% if active_page == 'yandex_map' %}active{% endif %}" href="/yandex_map">Яндекс Карта</a>
                <a class="nav-link {% if active_page == 'forecast' %}active{% endif %}" href="/forecast">Прогноз</a>
                <a class="nav-link {% if active_page == 'history' %}active{% endif %}" href="/history">История цен</a>
                <a class="nav-link {% if active_page == 'api' %}active{% endif %}" href="/api_docs">API</a>
            </div>
        </div>
    </nav>

    <div class="container dashboard-container">
        <div class="row mb-4">
            <div class="col-12">
                <h1 class="text-center">Анализ рынка недвижимости Ханты-Мансийска</h1>
                <p class="text-center text-muted">Статистический анализ и сравнение объектов недвижимости</p>
            </div>
        </div>

        <!-- Быстрые ссылки на карты -->
        <div class="row mb-4">
            <div class="col-md-6">
                <div class="card text-center">
                    <div class="card-body">
                        <h5 class="card-title">🗺️ Карта Plotly</h5>
                        <p class="card-text">Интерактивная визуализация объектов недвижимости</p>
                        <a href="/plotly_map" class="btn btn-primary">Открыть карту</a>
                    </div>
                </div>
            </div>
            <div class="col-md-6">
                <div class="card text-center">
                    <div class="card-body">
                        <h5 class="card-title">📍 Яндекс Карта</h5>
                        <p class="card-text">Объекты на реальной карте с фильтрацией</p>
                        <a href="/yandex_map" class="btn btn-success">Открыть карту</a>
                    </div>
                </div>
            </div>
        </div>

        <!-- Статистические карточки -->
        <div class="row mb-4">
            <div class="col-md-3">
                <div class="card stat-card">
                    <div class="card-body text-center">
                        <h5>Средняя цена квартиры</h5>
                        <h3>6.2 млн ₽</h3>
                    </div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card stat-card">
                    <div class="card-body text-center">
                        <h5>Средняя цена дома</h5>
                        <h3>8.5 млн ₽</h3>
                    </div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card stat-card">
                    <div class="card-body text-center">
                        <h5>Коммерческая</h5>
                        <h3>15.3 млн ₽</h3>
                    </div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card stat-card">
                    <div class="card-body text-center">
                        <h5>Рост цен</h5>
                        <h3>+12%</h3>
                    </div>
                </div>
            </div>
        </div>

        <div class="row">
            <div class="col-md-6">
                <div class="card">
                    <div class="card-header bg-primary text-white">
                        <h5>Распределение цен по типам</h5>
                    </div>
                    <div class="card-body">
                        <div id="priceDistribution">{{ plots.price_distribution|safe }}</div>
                        <div class="text-center mt-2">
                            <a href="/plotly_map" class="map-link">📊 Посмотреть на карте →</a>
                        </div>
                    </div>
                </div>
            </div>
            <div class="col-md-6">
                <div class="card">
                    <div class="card-header bg-success text-white">
                        <h5>Сравнение районов</h5>
                    </div>
                    <div class="card-body">
                        <div id="districtComparison">{{ plots.district_comparison|safe }}</div>
                        <div class="text-center mt-2">
                            <a href="/plotly_map" class="map-link">🗺️ Открыть карту районов →</a>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <div class="row mt-4">
            <div class="col-12">
                <div class="card">
                    <div class="card-header bg-info text-white">
                        <h5>🚀 Быстрый доступ</h5>
                    </div>
                    <div class="card-body">
                        <div class="row">
                            <div class="col-md-2">
                                <a href="/search" class="btn btn-outline-primary w-100 mb-2">Поиск</a>
                            </div>
                            <div class="col-md-2">
                                <a href="/plotly_map" class="btn btn-outline-success w-100 mb-2">Plotly Карта</a>
                            </div>
                            <div class="col-md-2">
                                <a href="/yandex_map" class="btn btn-outline-warning w-100 mb-2">Яндекс Карта</a>
                            </div>
                            <div class="col-md-2">
                                <a href="/forecast" class="btn btn-outline-info w-100 mb-2">Прогноз</a>
                            </div>
                            <div class="col-md-2">
                                <a href="/history" class="btn btn-outline-dark w-100 mb-2">История</a>
                            </div>
                            <div class="col-md-2">
                                <a href="/register" class="btn btn-outline-secondary w-100 mb-2">Регистрация</a>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
"""


# МАРШРУТЫ FLASK

@app.route('/')
def main():
    plots = create_main_plots()
    return render_template_string(main_html, active_page='main', plots=plots)


@app.route('/plotly_map')
def plotly_map():
    """Отдельная страница с картой Plotly"""
    properties = real_estate_manager.get_sample_properties()[:100]
    map_plot = create_enhanced_price_map(properties)

    # Статистика для отображения
    if properties:
        prices = [p['price'] for p in properties]
        districts = set(p['district'] for p in properties)
        properties_count = len(properties)
        min_price = "%.1f" % (min(prices) / 1000000)
        max_price = "%.1f" % (max(prices) / 1000000)
        districts_count = len(districts)
        avg_price = "%.1f" % (sum(prices) / len(prices) / 1000000)
    else:
        properties_count = 0
        min_price = 0
        max_price = 0
        districts_count = 0
        avg_price = 0

    plotly_map_html = """
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Карта Plotly - Недвижимость Ханты-Мансийска</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <style>
            .map-container { margin-bottom: 30px; }
            .stat-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }
            .info-card { border-left: 4px solid #0d6efd; }
        </style>
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
            <div class="container-fluid">
                <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                <div class="navbar-nav">
                    <a class="nav-link" href="/">Главная</a>
                    <a class="nav-link" href="/search">Поиск</a>
                    <a class="nav-link active" href="/plotly_map">Карта Plotly</a>
                    <a class="nav-link" href="/yandex_map">Яндекс Карта</a>
                    <a class="nav-link" href="/forecast">Прогноз</a>
                    <a class="nav-link" href="/history">История</a>
                </div>
            </div>
        </nav>

        <div class="container mt-4">
            <div class="row mb-4">
                <div class="col-12">
                    <h1 class="text-center">🗺️ Интерактивная карта недвижимости</h1>
                    <p class="text-center text-muted">Визуализация объектов недвижимости Ханты-Мансийска на карте Plotly</p>
                </div>
            </div>

            <!-- Статистика -->
            <div class="row mb-4">
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>Объектов на карте</h5>
                            <h3>{{ properties_count }}</h3>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>Средняя цена</h5>
                            <h3>{{ avg_price }} млн ₽</h3>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>Диапазон цен</h5>
                            <h3>{{ min_price }} - {{ max_price }} млн ₽</h3>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>Районов</h5>
                            <h3>{{ districts_count }}/5</h3>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Карта -->
            <div class="card map-container">
                <div class="card-header bg-primary text-white">
                    <h4 class="mb-0">Карта цен на недвижимость в Ханты-Мансийске</h4>
                </div>
                <div class="card-body">
                    {{ map_plot|safe }}
                </div>
            </div>

            <!-- Информация о карте -->
            <div class="row">
                <div class="col-md-6">
                    <div class="card info-card">
                        <div class="card-header">
                            <h5>📊 Как читать карту</h5>
                        </div>
                        <div class="card-body">
                            <ul>
                                <li><strong>Цвет точек</strong> показывает цену объекта</li>
                                <li><strong>Размер точек</strong> соответствует площади</li>
                                <li><strong>Синий</strong> - низкая цена</li>
                                <li><strong>Зеленый</strong> - средняя цена</li>
                                <li><strong>Красный</strong> - высокая цена</li>
                            </ul>
                        </div>
                    </div>
                </div>
                <div class="col-md-6">
                    <div class="card info-card">
                        <div class="card-header">
                            <h5>🔧 Управление картой</h5>
                        </div>
                        <div class="card-body">
                            <ul>
                                <li><strong>Наведите курсор</strong> на точку для информации</li>
                                <li><strong>Масштабируйте</strong> колесом мыши</li>
                                <li><strong>Перетаскивайте</strong> карту для навигации</li>
                                <li><strong>Используйте фильтры</strong> для поиска объектов</li>
                            </ul>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Ссылки на другие карты -->
            <div class="row mt-4">
                <div class="col-12">
                    <div class="card">
                        <div class="card-header">
                            <h5>🔗 Другие способы просмотра</h5>
                        </div>
                        <div class="card-body">
                            <div class="row">
                                <div class="col-md-4 text-center">
                                    <a href="/yandex_map" class="btn btn-outline-primary btn-lg w-100 mb-2">
                                        📍 Яндекс Карта
                                    </a>
                                    <small class="text-muted">Объекты на реальной карте</small>
                                </div>
                                <div class="col-md-4 text-center">
                                    <a href="/search" class="btn btn-outline-success btn-lg w-100 mb-2">
                                        🔍 Расширенный поиск
                                    </a>
                                    <small class="text-muted">Фильтрация и детальный поиск</small>
                                </div>
                                <div class="col-md-4 text-center">
                                    <a href="/" class="btn btn-outline-info btn-lg w-100 mb-2">
                                        📈 Аналитика
                                    </a>
                                    <small class="text-muted">Графики и статистика</small>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    </body>
    </html>
    """

    return render_template_string(
        plotly_map_html,
        map_plot=map_plot,
        properties_count=properties_count,
        min_price=min_price,
        max_price=max_price,
        districts_count=districts_count,
        avg_price=avg_price
    )


@app.route('/map')
def map_view():
    """Перенаправление на улучшенную карту Plotly"""
    return redirect('/plotly_map')


@app.route('/yandex_map')
def yandex_map():
    """Страница с интерактивной Яндекс Картой Ханты-Мансийска"""
    properties = real_estate_manager.get_sample_properties()[:50]

    # Подготовка данных для карты с конвертацией в сериализуемый формат
    properties_data = []
    for prop in properties:
        properties_data.append({
            'id': int(prop['id']),
            'lat': float(prop['latitude']),
            'lon': float(prop['longitude']),
            'price': float(prop['price']),
            'area': float(prop['area']),
            'rooms': int(prop['rooms']),
            'district': str(prop['district']),
            'type': str(prop['property_type']),
            'address': str(prop['address']),
            'price_per_m2': float(prop['price_per_m2'])
        })

    # Конвертируем landmarks в сериализуемый формат
    landmarks_serializable = {}
    for name, coords in real_estate_manager.landmarks.items():
        landmarks_serializable[str(name)] = [float(coords[0]), float(coords[1])]

    # Статистика для отображения
    districts_count = len(set(p['district'] for p in properties))
    avg_price = float(sum(p['price'] for p in properties) / len(properties)) if properties else 0

    yandex_map_html = """
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Яндекс Карта - Недвижимость Ханты-Мансийска</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">

        <!-- Яндекс Карты с вашим API ключом -->
        <script src="https://api-maps.yandex.ru/2.1/?apikey=14cab033-d163-4f8c-a6ac-9dc3b6780aff&lang=ru_RU" type="text/javascript"></script>

        <style>
            .yandex-map-container { 
                height: 600px; 
                width: 100%; 
                border-radius: 10px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            }
            .property-info {
                background: white;
                padding: 10px;
                border-radius: 5px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.2);
                max-width: 250px;
            }
            .district-legend {
                background: white;
                padding: 10px;
                border-radius: 5px;
                margin-bottom: 10px;
            }
            .legend-color {
                width: 20px;
                height: 20px;
                display: inline-block;
                margin-right: 5px;
                border-radius: 3px;
            }
        </style>
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
            <div class="container-fluid">
                <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                <div class="navbar-nav">
                    <a class="nav-link" href="/">Главная</a>
                    <a class="nav-link" href="/search">Поиск</a>
                    <a class="nav-link" href="/plotly_map">Карта Plotly</a>
                    <a class="nav-link active" href="/yandex_map">Яндекс Карта</a>
                    <a class="nav-link" href="/forecast">Прогноз</a>
                    <a class="nav-link" href="/history">История</a>
                </div>
            </div>
        </nav>

        <div class="container mt-4">
            <h2 class="mb-4">🗺️ Интерактивная карта недвижимости Ханты-Мансийска</h2>

            <div class="row">
                <div class="col-md-3">
                    <div class="card">
                        <div class="card-header bg-primary text-white">
                            <h5>🔍 Фильтры поиска</h5>
                        </div>
                        <div class="card-body">
                            <div class="mb-3">
                                <label class="form-label">🏠 Тип недвижимости</label>
                                <select class="form-select" id="propertyTypeFilter">
                                    <option value="all">Все типы</option>
                                    <option value="квартира">Квартиры</option>
                                    <option value="дом">Дома</option>
                                    <option value="коммерция">Коммерческая</option>
                                </select>
                            </div>
                            <div class="mb-3">
                                <label class="form-label">📍 Район</label>
                                <select class="form-select" id="districtFilter">
                                    <option value="all">Все районы</option>
                                    {% for district in districts %}
                                    <option value="{{ district }}">{{ district }}</option>
                                    {% endfor %}
                                </select>
                            </div>
                            <div class="mb-3">
                                <label class="form-label">💰 Цена до: <span id="priceValue">30 млн ₽</span></label>
                                <input type="range" class="form-range" id="priceFilter" min="1" max="30" value="30" step="1">
                            </div>
                            <div class="mb-3">
                                <label class="form-label">🛏️ Комнат</label>
                                <select class="form-select" id="roomsFilter">
                                    <option value="all">Любое</option>
                                    <option value="1">1</option>
                                    <option value="2">2</option>
                                    <option value="3">3</option>
                                    <option value="4">4+</option>
                                </select>
                            </div>
                            <button class="btn btn-success w-100 mb-2" onclick="applyFilters()">
                                ✅ Применить фильтры
                            </button>
                            <button class="btn btn-secondary w-100" onclick="resetFilters()">
                                🔄 Сбросить фильтры
                            </button>
                        </div>
                    </div>

                    <div class="card mt-3">
                        <div class="card-header bg-info text-white">
                            <h5>🎨 Легенда карты</h5>
                        </div>
                        <div class="card-body">
                            <div class="district-legend">
                                <div><span class="legend-color" style="background-color: #ff4444;"></span> Центральный район</div>
                                <div><span class="legend-color" style="background-color: #44ff44;"></span> Восточный район</div>
                                <div><span class="legend-color" style="background-color: #4444ff;"></span> Западный район</div>
                                <div><span class="legend-color" style="background-color: #ffff44;"></span> Северный район</div>
                                <div><span class="legend-color" style="background-color: #ff44ff;"></span> Южный район</div>
                                <div><span class="legend-color" style="background-color: #ff0000;"></span> ★ Достопримечательности</div>
                            </div>
                        </div>
                    </div>

                    <div class="card mt-3">
                        <div class="card-body">
                            <h5>📊 Статистика</h5>
                            <p>🏘️ Объектов: <strong>{{ properties_count }}</strong></p>
                            <p>📍 Районов: <strong>{{ districts_count }}</strong></p>
                            <p>💰 Средняя цена: <strong>{{ "%.1f"|format(avg_price / 1000000) }} млн ₽</strong></p>
                            <p>📈 Обновлено: <strong>{{ current_time }}</strong></p>
                        </div>
                    </div>
                </div>

                <div class="col-md-9">
                    <div class="card">
                        <div class="card-header bg-success text-white">
                            <h5 class="mb-0">🗺️ Карта Ханты-Мансийска с объектами недвижимости</h5>
                        </div>
                        <div class="card-body p-0">
                            <div id="yandexMap" class="yandex-map-container"></div>
                        </div>
                    </div>

                    <div class="row mt-3">
                        <div class="col-md-6">
                            <div class="card">
                                <div class="card-header">
                                    <h6>ℹ️ Управление картой</h6>
                                </div>
                                <div class="card-body">
                                    <p>• <strong>Кликните на метку</strong> для просмотра информации</p>
                                    <p>• <strong>Используйте фильтры</strong> для поиска нужных объектов</p>
                                    <p>• <strong>Кластеры</strong> группируют близко расположенные объекты</p>
                                </div>
                            </div>
                        </div>
                        <div class="col-md-6">
                            <div class="card">
                                <div class="card-header">
                                    <h6>🔗 Полезные ссылки</h6>
                                </div>
                                <div class="card-body">
                                    <a href="https://yandex.ru/maps/-/CLGTqXmz" target="_blank" class="btn btn-outline-primary btn-sm w-100 mb-2">
                                        📍 Открыть в Яндекс Картах
                                    </a>
                                    <a href="/plotly_map" class="btn btn-outline-secondary btn-sm w-100 mb-2">
                                        🗾 Перейти к Plotly карте
                                    </a>
                                    <a href="/search" class="btn btn-outline-info btn-sm w-100">
                                        🔍 Расширенный поиск
                                    </a>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <script>
            // Данные объектов недвижимости
            const propertiesData = {{ properties_data | tojson }};
            const landmarks = {{ landmarks_serializable | tojson }};

            let map;
            let objectManager;

            // Инициализация карты
            ymaps.ready(init);

            function init() {
                // Создание карты с центром в Ханты-Мансийске
                map = new ymaps.Map('yandexMap', {
                    center: [61.003, 69.002],
                    zoom: 11,
                    controls: ['zoomControl', 'fullscreenControl']
                });

                // Создание менеджера объектов
                objectManager = new ymaps.ObjectManager({
                    clusterize: true,
                    gridSize: 64,
                    clusterDisableClickZoom: true,
                    clusterIconLayout: 'default#pieChart'
                });

                // Настройка внешнего вида кластеров
                objectManager.clusters.options.set({
                    preset: 'islands#invertedDarkBlueClusterIcons',
                    clusterDisableClickZoom: true,
                    clusterHideIconOnBalloonOpen: false,
                    geoObjectHideIconOnBalloonOpen: false
                });

                // Добавление менеджера объектов на карту
                map.geoObjects.add(objectManager);

                // Добавление меток достопримечательностей
                addLandmarks();

                // Добавление объектов недвижимости
                updateMapObjects(propertiesData);

                // Обработчик клика по объекту
                objectManager.objects.events.add('click', function (e) {
                    const objectId = e.get('objectId');
                    const object = objectManager.objects.getById(objectId);
                    showPropertyDetails(object);
                });

                // Обработчик клика по кластеру
                objectManager.clusters.events.add('click', function (e) {
                    const cluster = e.get('target');
                    showClusterInfo(cluster);
                });
            }

            function addLandmarks() {
                for (const [name, coords] of Object.entries(landmarks)) {
                    const placemark = new ymaps.Placemark(coords, {
                        balloonContent: `
                            <div class="property-info">
                                <h6>★ ${name}</h6>
                                <p><strong>Достопримечательность Ханты-Мансийска</strong></p>
                            </div>
                        `
                    }, {
                        preset: 'islands#redStarIcon',
                        iconColor: '#ff0000'
                    });
                    map.geoObjects.add(placemark);
                }
            }

            function updateMapObjects(properties) {
                objectManager.removeAll();

                const features = properties.map(prop => {
                    const districtColors = {
                        'Центральный': '#ff4444',
                        'Восточный': '#44ff44', 
                        'Западный': '#4444ff',
                        'Северный': '#ffff44',
                        'Южный': '#ff44ff'
                    };

                    return {
                        type: 'Feature',
                        id: prop.id,
                        geometry: {
                            type: 'Point',
                            coordinates: [prop.lon, prop.lat]
                        },
                        properties: {
                            balloonContent: `
                                <div class="property-info">
                                    <h6>${prop.type.charAt(0).toUpperCase() + prop.type.slice(1)} • ${prop.rooms} комн.</h6>
                                    <p><strong>${(prop.price / 1000000).toFixed(2)} млн ₽</strong></p>
                                    <p>📏 Площадь: ${prop.area} м²</p>
                                    <p>💰 Цена за м²: ${prop.price_per_m2.toLocaleString()} ₽</p>
                                    <p>📍 Район: ${prop.district}</p>
                                    <p>🏠 ${prop.address}</p>
                                    <small class="text-muted">Кликните для деталей</small>
                                </div>
                            `,
                            clusterCaption: `${prop.type} - ${(prop.price / 1000000).toFixed(1)} млн ₽`,
                            price: prop.price,
                            type: prop.type,
                            district: prop.district,
                            rooms: prop.rooms,
                            area: prop.area
                        },
                        options: {
                            preset: 'islands#circleIcon',
                            iconColor: districtColors[prop.district] || '#000000'
                        }
                    };
                });

                objectManager.add({
                    type: 'FeatureCollection',
                    features: features
                });
            }

            function showPropertyDetails(object) {
                // Можно добавить модальное окно с детальной информацией
                console.log('Выбран объект:', object);

                // Открываем балун с информацией
                objectManager.objects.balloon.open(object.id);
            }

            function showClusterInfo(cluster) {
                const objects = cluster.properties.geoObjects;
                let totalPrice = 0;
                let types = {};

                objects.forEach(obj => {
                    totalPrice += obj.properties.price;
                    types[obj.properties.type] = (types[obj.properties.type] || 0) + 1;
                });

                const avgPrice = totalPrice / objects.length;
                let typeInfo = '';
                for (const [type, count] of Object.entries(types)) {
                    typeInfo += `${type}: ${count}<br>`;
                }

                cluster.balloon.open(cluster.id, {
                    content: `
                        <div class="property-info">
                            <h6>Кластер объектов</h6>
                            <p>📊 Всего объектов: <strong>${objects.length}</strong></p>
                            <p>💰 Средняя цена: <strong>${(avgPrice / 1000000).toFixed(2)} млн ₽</strong></p>
                            <p>🏘️ Распределение:<br>${typeInfo}</p>
                        </div>
                    `
                });
            }

            function applyFilters() {
                const typeFilter = document.getElementById('propertyTypeFilter').value;
                const districtFilter = document.getElementById('districtFilter').value;
                const priceFilter = document.getElementById('priceFilter').value * 1000000;
                const roomsFilter = document.getElementById('roomsFilter').value;

                let filteredData = propertiesData;

                if (typeFilter !== 'all') {
                    filteredData = filteredData.filter(prop => prop.type === typeFilter);
                }

                if (districtFilter !== 'all') {
                    filteredData = filteredData.filter(prop => prop.district === districtFilter);
                }

                if (roomsFilter !== 'all') {
                    if (roomsFilter === '4') {
                        filteredData = filteredData.filter(prop => prop.rooms >= 4);
                    } else {
                        filteredData = filteredData.filter(prop => prop.rooms == roomsFilter);
                    }
                }

                filteredData = filteredData.filter(prop => prop.price <= priceFilter);

                updateMapObjects(filteredData);

                // Обновление статистики
                document.querySelector('.card-body p strong').textContent = filteredData.length;
            }

            function resetFilters() {
                document.getElementById('propertyTypeFilter').value = 'all';
                document.getElementById('districtFilter').value = 'all';
                document.getElementById('priceFilter').value = 30;
                document.getElementById('roomsFilter').value = 'all';
                document.getElementById('priceValue').textContent = '30 млн ₽';
                updateMapObjects(propertiesData);
            }

            // Обновление значения цены при движении слайдера
            document.getElementById('priceFilter').addEventListener('input', function() {
                document.getElementById('priceValue').textContent = this.value + ' млн ₽';
            });

            // Автоматическое применение фильтров при изменении
            document.getElementById('propertyTypeFilter').addEventListener('change', applyFilters);
            document.getElementById('districtFilter').addEventListener('change', applyFilters);
            document.getElementById('roomsFilter').addEventListener('change', applyFilters);
        </script>

        <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    </body>
    </html>
    """

    return render_template_string(
        yandex_map_html,
        properties_data=properties_data,
        landmarks_serializable=landmarks_serializable,
        districts=real_estate_manager.districts,
        properties_count=len(properties),
        districts_count=districts_count,
        avg_price=avg_price,
        current_time=datetime.now().strftime("%d.%m.%Y %H:%M")
    )


@app.route('/search')
def search_properties():
    """Поиск недвижимости с фильтрами"""
    district = request.args.get('district', '')
    property_type = request.args.get('property_type', '')
    rooms = request.args.get('rooms', '')
    price_min = request.args.get('price_min', '')
    price_max = request.args.get('price_max', '')
    area_min = request.args.get('area_min', '')

    filters = {}
    if district:
        filters['district'] = district
    if property_type:
        filters['property_type'] = property_type
    if rooms:
        filters['rooms'] = int(rooms)
    if price_min:
        filters['price_min'] = int(float(price_min) * 1000000)
    if price_max:
        filters['price_max'] = int(float(price_max) * 1000000)
    if area_min:
        filters['area_min'] = int(area_min)

    properties = real_estate_manager.get_sample_properties(**filters)

    total_price = sum(p['price'] for p in properties) if properties else 0
    total_price_per_m2 = sum(p['price_per_m2'] for p in properties) if properties else 0

    search_html = """
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Поиск недвижимости - Ханты-Мансийск</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <style>
            .property-card { transition: transform 0.2s; }
            .property-card:hover { transform: translateY(-5px); }
        </style>
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
            <div class="container-fluid">
                <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                <div class="navbar-nav">
                    <a class="nav-link" href="/">Главная</a>
                    <a class="nav-link active" href="/search">Поиск</a>
                    <a class="nav-link" href="/plotly_map">Карта Plotly</a>
                    <a class="nav-link" href="/yandex_map">Яндекс Карта</a>
                    <a class="nav-link" href="/forecast">Прогноз</a>
                    <a class="nav-link" href="/history">История</a>
                </div>
            </div>
        </nav>

        <div class="container mt-4">
            <h2 class="mb-4">Поиск недвижимости в Ханты-Мансийске</h2>

            <div class="row">
                <div class="col-md-3">
                    <div class="card">
                        <div class="card-header bg-primary text-white">
                            <h5>Фильтры</h5>
                        </div>
                        <div class="card-body">
                            <form method="GET" id="filterForm">
                                <div class="mb-3">
                                    <label class="form-label">Район</label>
                                    <select name="district" class="form-select">
                                        <option value="">Все районы</option>
                                        {% for district in districts %}
                                        <option value="{{ district }}" {% if selected_district == district %}selected{% endif %}>{{ district }}</option>
                                        {% endfor %}
                                    </select>
                                </div>

                                <div class="mb-3">
                                    <label class="form-label">Тип недвижимости</label>
                                    <select name="property_type" class="form-select">
                                        <option value="">Все типы</option>
                                        <option value="квартира" {% if selected_type == 'квартира' %}selected{% endif %}>Квартира</option>
                                        <option value="дом" {% if selected_type == 'дом' %}selected{% endif %}>Дом</option>
                                        <option value="коммерция" {% if selected_type == 'коммерция' %}selected{% endif %}>Коммерческая</option>
                                    </select>
                                </div>

                                <div class="mb-3">
                                    <label class="form-label">Количество комнат</label>
                                    <select name="rooms" class="form-select">
                                        <option value="">Любое</option>
                                        <option value="1" {% if selected_rooms == '1' %}selected{% endif %}>1</option>
                                        <option value="2" {% if selected_rooms == '2' %}selected{% endif %}>2</option>
                                        <option value="3" {% if selected_rooms == '3' %}selected{% endif %}>3</option>
                                        <option value="4" {% if selected_rooms == '4' %}selected{% endif %}>4+</option>
                                    </select>
                                </div>

                                <div class="row">
                                    <div class="col-md-6">
                                        <div class="mb-3">
                                            <label class="form-label">Цена от (млн ₽)</label>
                                            <input type="number" name="price_min" class="form-control" 
                                                   value="{{ price_min }}" step="0.1">
                                        </div>
                                    </div>
                                    <div class="col-md-6">
                                        <div class="mb-3">
                                            <label class="form-label">Цена до (млн ₽)</label>
                                            <input type="number" name="price_max" class="form-control" 
                                                   value="{{ price_max }}" step="0.1">
                                        </div>
                                    </div>
                                </div>

                                <div class="mb-3">
                                    <label class="form-label">Площадь от (м²)</label>
                                    <input type="number" name="area_min" class="form-control" value="{{ area_min }}">
                                </div>

                                <button type="submit" class="btn btn-primary w-100">Применить фильтры</button>
                                <a href="/search" class="btn btn-secondary w-100 mt-2">Сбросить</a>
                            </form>
                        </div>
                    </div>

                    <div class="card mt-3">
                        <div class="card-body">
                            <h6>Статистика поиска</h6>
                            <p>Найдено объектов: <strong>{{ properties|length }}</strong></p>
                            <p>Средняя цена: <strong>{{ "%.2f"|format(total_price / properties|length / 1000000) if properties|length > 0 else 0 }} млн ₽</strong></p>
                            <p>Средняя цена за м²: <strong>{{ (total_price_per_m2 / properties|length)|int if properties|length > 0 else 0 }} ₽</strong></p>
                        </div>
                    </div>
                </div>

                <div class="col-md-9">
                    {% if properties %}
                    <div class="row">
                        {% for prop in properties %}
                        <div class="col-md-6 mb-3">
                            <div class="card property-card h-100">
                                <div class="card-body">
                                    <h5 class="card-title">{{ prop.property_type|title }} • {{ prop.rooms }} комн.</h5>
                                    <h6 class="card-subtitle mb-2 text-muted">{{ prop.district }} район</h6>
                                    <p class="card-text">
                                        <strong>{{ "%.2f"|format(prop.price / 1000000) }} млн ₽</strong><br>
                                        Площадь: {{ prop.area }} м²<br>
                                        Цена за м²: {{ prop.price_per_m2 }} ₽<br>
                                        Этаж: {{ prop.floor }}/{{ prop.total_floors }}<br>
                                        Год постройки: {{ prop.year_built }}
                                    </p>
                                    <small class="text-muted">{{ prop.address }}</small>
                                </div>
                            </div>
                        </div>
                        {% endfor %}
                    </div>
                    {% else %}
                    <div class="alert alert-warning">
                        По вашему запросу ничего не найдено. Попробуйте изменить параметры фильтрации.
                    </div>
                    {% endif %}
                </div>
            </div>
        </div>
    </body>
    </html>
    """

    return render_template_string(
        search_html,
        properties=properties,
        districts=real_estate_manager.districts,
        selected_district=district,
        selected_type=property_type,
        selected_rooms=rooms,
        price_min=price_min,
        price_max=price_max,
        area_min=area_min,
        total_price=total_price,
        total_price_per_m2=total_price_per_m2
    )


@app.route('/forecast')
def forecast():
    """Страница прогнозирования цен"""
    historical_data = real_estate_manager.get_historical_prices()
    df_historical = pd.DataFrame(historical_data)

    # Обучаем модель
    mse, r2 = real_estate_manager.price_predictor.train(historical_data)

    # Создаем прогноз на следующий год
    last_date = df_historical['date'].max()
    future_dates = pd.date_range(
        start=last_date + timedelta(days=30),
        periods=12,
        freq='M'
    )

    # Прогнозируем цены
    forecast_data = real_estate_manager.price_predictor.predict(
        future_dates,
        real_estate_manager.districts
    )

    # Создаем график прогноза
    forecast_fig = go.Figure()

    # Исторические данные
    for district in df_historical['district'].unique():
        district_data = df_historical[df_historical['district'] == district]
        forecast_fig.add_trace(go.Scatter(
            x=district_data['date'],
            y=district_data['price_per_m2'],
            name=f'{district} - история',
            line=dict(dash='dash')
        ))

    # Прогноз
    for district in forecast_data['district'].unique():
        district_forecast = forecast_data[forecast_data['district'] == district]
        forecast_fig.add_trace(go.Scatter(
            x=district_forecast['date'],
            y=district_forecast['predicted_price'],
            name=f'{district} - прогноз',
            line=dict(width=3)
        ))

    forecast_fig.update_layout(
        title='Прогноз цен на недвижимость в Ханты-Мансийске',
        xaxis_title='Дата',
        yaxis_title='Цена за м² (₽)'
    )

    forecast_plot = forecast_fig.to_html(full_html=False, include_plotlyjs=False)

    forecast_html = """
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Прогноз цен - Ханты-Мансийск</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
            <div class="container-fluid">
                <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                <div class="navbar-nav">
                    <a class="nav-link" href="/">Главная</a>
                    <a class="nav-link" href="/search">Поиск</a>
                    <a class="nav-link" href="/plotly_map">Карта Plotly</a>
                    <a class="nav-link" href="/yandex_map">Яндекс Карта</a>
                    <a class="nav-link active" href="/forecast">Прогноз</a>
                    <a class="nav-link" href="/history">История</a>
                </div>
            </div>
        </nav>

        <div class="container mt-4">
            <h2 class="mb-4">Прогноз цен на недвижимость в Ханты-Мансийске</h2>

            <div class="card">
                <div class="card-body">
                    {{ forecast_plot|safe }}
                </div>
            </div>

            <div class="row mt-4">
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header bg-info text-white">
                            <h5>Качество прогноза</h5>
                        </div>
                        <div class="card-body">
                            <p><strong>R² (коэффициент детерминации):</strong> {{ "%.4f"|format(model_r2) }}</p>
                            <p><strong>MSE (средняя квадратичная ошибка):</strong> {{ "%.2f"|format(model_mse) }}</p>
                            <div class="progress mb-3">
                                <div class="progress-bar bg-success" role="progressbar" 
                                     style="width: {{ (model_r2 * 100)|int }}%" 
                                     aria-valuenow="{{ (model_r2 * 100)|int }}" 
                                     aria-valuemin="0" aria-valuemax="100">
                                    {{ "%.1f"|format(model_r2 * 100) }}%
                                </div>
                            </div>
                            <small class="text-muted">
                                Модель: Random Forest Regressor<br>
                                Обучена на данных с 2020 года
                            </small>
                        </div>
                    </div>
                </div>
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header bg-warning text-dark">
                            <h5>Интерпретация прогноза</h5>
                        </div>
                        <div class="card-body">
                            <p><strong>Тренд:</strong> {% if model_r2 > 0.7 %}Высокая точность прогноза{% elif model_r2 > 0.5 %}Средняя точность{% else %}Низкая точность{% endif %}</p>
                            <p><strong>Ожидаемый рост:</strong> 8-12% в год</p>
                            <p><strong>Рекомендации:</strong></p>
                            <ul>
                                <li>Центральный район - стабильный рост</li>
                                <li>Восточный район - потенциал для инвестиций</li>
                                <li>Все районы - положительная динамика</li>
                            </ul>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </body>
    </html>
    """

    return render_template_string(
        forecast_html,
        forecast_plot=forecast_plot,
        model_mse=mse,
        model_r2=r2
    )


@app.route('/history')
def price_history():
    """Исторические данные по ценам"""
    historical_data = real_estate_manager.get_historical_prices()
    df = pd.DataFrame(historical_data)

    # Создаем график исторических данных
    fig = px.line(
        df,
        x='date',
        y='price_per_m2',
        color='district',
        title='Историческая динамика цен за м² в Ханты-Мансийске'
    )

    historical_plot = fig.to_html(full_html=False, include_plotlyjs=False)

    # Статистика по районам
    latest_prices = df[df['date'] == df['date'].max()]
    stats_by_district = latest_prices.groupby('district')['price_per_m2'].agg(['mean', 'std']).round(2)

    history_html = """
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>История цен - Ханты-Мансийск</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
            <div class="container-fluid">
                <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                <div class="navbar-nav">
                    <a class="nav-link" href="/">Главная</a>
                    <a class="nav-link" href="/search">Поиск</a>
                    <a class="nav-link" href="/plotly_map">Карта Plotly</a>
                    <a class="nav-link" href="/yandex_map">Яндекс Карта</a>
                    <a class="nav-link" href="/forecast">Прогноз</a>
                    <a class="nav-link active" href="/history">История</a>
                </div>
            </div>
        </nav>

        <div class="container mt-4">
            <h2 class="mb-4">История цен на недвижимость в Ханты-Мансийске</h2>

            <div class="card">
                <div class="card-body">
                    {{ historical_plot|safe }}
                </div>
            </div>

            <div class="row mt-4">
                <div class="col-md-8">
                    <div class="card">
                        <div class="card-header">
                            <h5>Текущие цены по районам (руб/м²)</h5>
                        </div>
                        <div class="card-body">
                            {{ stats_table|safe }}
                        </div>
                    </div>
                </div>
                <div class="col-md-4">
                    <div class="card">
                        <div class="card-header bg-success text-white">
                            <h5>Анализ динамики</h5>
                        </div>
                        <div class="card-body">
                            <p><strong>Общий рост с 2020 года:</strong> +35-45%</p>
                            <p><strong>Среднегодовой рост:</strong> 8-10%</p>
                            <p><strong>Самый быстрый рост:</strong> Центральный район</p>
                            <p><strong>Самый стабильный:</strong> Северный район</p>
                            <hr>
                            <p class="text-muted small">
                                Данные обновляются ежемесячно на основе анализа рынка недвижимости
                            </p>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </body>
    </html>
    """

    return render_template_string(
        history_html,
        historical_plot=historical_plot,
        stats_table=stats_by_district.to_html(classes='table table-striped', header=True)
    )


@app.route('/api_docs')
def api_docs():
    """Документация API"""
    api_docs_html = """
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>API Documentation - Недвижимость Ханты-Мансийска</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
            <div class="container-fluid">
                <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
                <div class="navbar-nav">
                    <a class="nav-link" href="/">Главная</a>
                    <a class="nav-link" href="/search">Поиск</a>
                    <a class="nav-link" href="/plotly_map">Карта Plotly</a>
                    <a class="nav-link" href="/yandex_map">Яндекс Карта</a>
                    <a class="nav-link" href="/forecast">Прогноз</a>
                    <a class="nav-link" href="/history">История</a>
                    <a class="nav-link active" href="/api_docs">API</a>
                </div>
            </div>
        </nav>

        <div class="container mt-4">
            <h1 class="mb-4">API Documentation</h1>

            <div class="card mb-4">
                <div class="card-header bg-primary text-white">
                    <h5>Getting Started</h5>
                </div>
                <div class="card-body">
                    <p>Для использования API необходимо:</p>
                    <ol>
                        <li>Зарегистрироваться и получить API ключ</li>
                        <li>Использовать ключ в заголовке <code>X-API-Key</code></li>
                        <li>Делать запросы к эндпоинтам API</li>
                    </ol>
                </div>
            </div>

            <div class="card mb-4">
                <div class="card-header bg-success text-white">
                    <h5>Endpoints</h5>
                </div>
                <div class="card-body">
                    <h6>GET /api/v1/properties</h6>
                    <p>Поиск недвижимости с фильтрами</p>
                    <p><strong>Параметры:</strong></p>
                    <ul>
                        <li><code>district</code> - район</li>
                        <li><code>property_type</code> - тип недвижимости</li>
                        <li><code>rooms</code> - количество комнат</li>
                        <li><code>price_min</code> - минимальная цена (млн руб)</li>
                        <li><code>price_max</code> - максимальная цена (млн руб)</li>
                        <li><code>area_min</code> - минимальная площадь</li>
                    </ul>

                    <h6>GET /api/v1/statistics</h6>
                    <p>Получение статистики по недвижимости</p>
                </div>
            </div>

            <div class="card">
                <div class="card-header bg-warning text-dark">
                    <h5>Пример использования</h5>
                </div>
                <div class="card-body">
                    <pre><code>import requests

url = "http://localhost:5000/api/v1/properties"
headers = {"X-API-Key": "your-api-key"}
params = {
    "district": "Центральный",
    "property_type": "квартира",
    "rooms": 2,
    "price_min": 5.0,
    "price_max": 10.0
}

response = requests.get(url, headers=headers, params=params)
data = response.json()</code></pre>
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    return render_template_string(api_docs_html)


# API маршруты
@app.route('/api/v1/properties')
@api_key_required
def api_properties():
    """API для получения данных о недвижимости"""
    try:
        filters = {
            'district': request.args.get('district'),
            'property_type': request.args.get('property_type'),
            'rooms': request.args.get('rooms', type=int),
            'price_min': request.args.get('price_min', type=float),
            'price_max': request.args.get('price_max', type=float),
            'area_min': request.args.get('area_min', type=float)
        }

        # Конвертируем цены в рубли если нужно
        if filters['price_min']:
            filters['price_min'] = filters['price_min'] * 1000000
        if filters['price_max']:
            filters['price_max'] = filters['price_max'] * 1000000

        properties = real_estate_manager.get_sample_properties(**filters)

        # Форматируем ответ
        response = {
            'status': 'success',
            'count': len(properties),
            'filters': filters,
            'data': properties
        }

        return jsonify(response)

    except Exception as e:
        logger.error(f"API properties error: {str(e)}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/v1/statistics')
@api_key_required
def api_statistics():
    """API для получения статистики"""
    try:
        properties = real_estate_manager.get_sample_properties()
        df = pd.DataFrame(properties)

        if df.empty:
            return jsonify({'status': 'error', 'message': 'No data available'}), 404

        stats = {
            'total_properties': len(df),
            'avg_price': df['price'].mean(),
            'avg_price_per_m2': df['price_per_m2'].mean(),
            'by_district': df.groupby('district')['price_per_m2'].mean().to_dict(),
            'by_type': df.groupby('property_type').size().to_dict()
        }

        return jsonify({'status': 'success', 'data': stats})

    except Exception as e:
        logger.error(f"API statistics error: {str(e)}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


# Маршруты аутентификации
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']

        if User.query.filter_by(username=username).first():
            return render_template_string(register_html, error='Username already exists')

        if User.query.filter_by(email=email).first():
            return render_template_string(register_html, error='Email already exists')

        # Генерация API ключа
        api_key = jwt.encode({
            'username': username,
            'exp': datetime.utcnow() + timedelta(days=365)
        }, app.config['SECRET_KEY'], algorithm='HS256')

        user = User(
            username=username,
            email=email,
            password_hash=bcrypt.generate_password_hash(password).decode('utf-8'),
            api_key=api_key
        )

        db.session.add(user)
        db.session.commit()

        return redirect(url_for('login'))

    register_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Register - Real Estate API</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body>
        <div class="container mt-5">
            <div class="row justify-content-center">
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h3>Register for API Access</h3>
                        </div>
                        <div class="card-body">
                            {% if error %}
                            <div class="alert alert-danger">{{ error }}</div>
                            {% endif %}
                            <form method="POST">
                                <div class="mb-3">
                                    <label class="form-label">Username</label>
                                    <input type="text" name="username" class="form-control" required>
                                </div>
                                <div class="mb-3">
                                    <label class="form-label">Email</label>
                                    <input type="email" name="email" class="form-control" required>
                                </div>
                                <div class="mb-3">
                                    <label class="form-label">Password</label>
                                    <input type="password" name="password" class="form-control" required>
                                </div>
                                <button type="submit" class="btn btn-primary w-100">Register</button>
                            </form>
                            <div class="mt-3 text-center">
                                <a href="{{ url_for('login') }}">Already have an account? Login</a>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    return render_template_string(register_html)


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        user = User.query.filter_by(username=username).first()

        if user and bcrypt.check_password_hash(user.password_hash, password):
            login_user(user)
            return redirect(url_for('dashboard'))

        login_html = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Login - Real Estate API</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        </head>
        <body>
            <div class="container mt-5">
                <div class="row justify-content-center">
                    <div class="col-md-6">
                        <div class="card">
                            <div class="card-header">
                                <h3>Login to API</h3>
                            </div>
                            <div class="card-body">
                                {% if error %}
                                <div class="alert alert-danger">{{ error }}</div>
                                {% endif %}
                                <form method="POST">
                                    <div class="mb-3">
                                        <label class="form-label">Username</label>
                                        <input type="text" name="username" class="form-control" required>
                                    </div>
                                    <div class="mb-3">
                                        <label class="form-label">Password</label>
                                        <input type="password" name="password" class="form-control" required>
                                    </div>
                                    <button type="submit" class="btn btn-primary w-100">Login</button>
                                </form>
                                <div class="mt-3 text-center">
                                    <a href="{{ url_for('register') }}">Don't have an account? Register</a>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </body>
        </html>
        """
        return render_template_string(login_html, error='Invalid credentials')

    login_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Login - Real Estate API</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body>
        <div class="container mt-5">
            <div class="row justify-content-center">
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h3>Login to API</h3>
                        </div>
                        <div class="card-body">
                            <form method="POST">
                                <div class="mb-3">
                                    <label class="form-label">Username</label>
                                    <input type="text" name="username" class="form-control" required>
                                </div>
                                <div class="mb-3">
                                    <label class="form-label">Password</label>
                                    <input type="password" name="password" class="form-control" required>
                                </div>
                                <button type="submit" class="btn btn-primary w-100">Login</button>
                            </form>
                            <div class="mt-3 text-center">
                                <a href="{{ url_for('register') }}">Don't have an account? Register</a>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    return render_template_string(login_html)


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('main'))


@app.route('/dashboard')
@login_required
def dashboard():
    dashboard_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Dashboard - Real Estate API</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
            <div class="container">
                <a class="navbar-brand" href="#">Real Estate API</a>
                <div class="navbar-nav ms-auto">
                    <a class="nav-link" href="{{ url_for('logout') }}">Logout</a>
                </div>
            </div>
        </nav>

        <div class="container mt-4">
            <h1>API Dashboard</h1>
            <div class="row mt-4">
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5>Your API Key</h5>
                        </div>
                        <div class="card-body">
                            <code>{{ user.api_key }}</code>
                            <p class="text-muted mt-2">Use this key in the X-API-Key header</p>
                        </div>
                    </div>
                </div>
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5>API Endpoints</h5>
                        </div>
                        <div class="card-body">
                            <ul>
                                <li><strong>/api/v1/properties</strong> - Search properties</li>
                                <li><strong>/api/v1/statistics</strong> - Get statistics</li>
                            </ul>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    return render_template_string(dashboard_html, user=current_user)


if __name__ == '__main__':
    with app.app_context():
        if not User.query.first():
            test_user = User(
                username='admin',
                email='admin@example.com',
                password_hash=bcrypt.generate_password_hash('admin123').decode('utf-8'),
                api_key=jwt.encode({
                    'username': 'admin',
                    'exp': datetime.utcnow() + timedelta(days=365)
                }, app.config['SECRET_KEY'], algorithm='HS256')
            )
            db.session.add(test_user)
            db.session.commit()
            print("Created test user: admin / admin123")

    app.run(debug=True, host='0.0.0.0', port=5000)