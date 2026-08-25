from flask import Flask, render_template_string, request, jsonify, session, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import jwt
from functools import wraps
import logging
import warnings
import io
import base64
import os
from datetime import datetime, timedelta

# Убираем только конкретное предупреждение Matplotlib
warnings.filterwarnings('ignore', message='Using categorical units to plot a list of strings that are all parsable as floats or dates.')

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


# Генератор данных для новостроек
def generate_khanty_mansiysk_real_estate_data(num_samples=1500):
    np.random.seed(42)
    developers = ['Сибнефтестрой', 'Югра-Дом', 'Северный Город', 'Тюменьстрой',
                  'Уралпромстрой', 'Ханты-МансийскСтрой', 'Нефтяник-Сервис',
                  'Сургутнефтегазстрой', 'Мегаполис-Югра', 'Арктик-Хаус']
    districts = ['Центр', 'Самарово', 'Гидронамыв', 'Учхоз', 'Рябиновый',
                 'Восточный', 'Западный', 'Северный', 'Южный', 'Иртышский']
    property_classes = ['Эконом', 'Комфорт', 'Бизнес', 'Премиум']
    house_types = ['Монолитный', 'Панельный', 'Кирпичный', 'Монолитно-кирпичный']
    finishing_types = ['Без отделки', 'Черновая', 'Чистовая', 'Под ключ']

    data = []
    for i in range(num_samples):
        developer = np.random.choice(developers)
        district = np.random.choice(districts)
        property_class = np.random.choice(property_classes, p=[0.4, 0.35, 0.2, 0.05])
        house_type = np.random.choice(house_types)
        finishing = np.random.choice(finishing_types)
        completion_year = np.random.choice([2024, 2025, 2026, 2027], p=[0.2, 0.4, 0.3, 0.1])
        total_area = np.random.uniform(30, 120)
        living_area = total_area * np.random.uniform(0.55, 0.75)
        kitchen_area = total_area * np.random.uniform(0.12, 0.18)
        rooms = np.random.choice([1, 2, 3, 4], p=[0.45, 0.35, 0.15, 0.05])
        floor = np.random.randint(1, 20)
        total_floors = max(floor, np.random.randint(5, 20))
        has_balcony = np.random.choice([True, False], p=[0.85, 0.15])
        has_loggia = np.random.choice([True, False], p=[0.3, 0.7])
        has_parking = np.random.choice([True, False], p=[0.6, 0.4])
        has_playground = np.random.choice([True, False], p=[0.8, 0.2])
        has_sports_zone = np.random.choice([True, False], p=[0.4, 0.6])

        base_price = 90000
        developer_multiplier = np.random.uniform(0.8, 1.4)
        district_multiplier = np.random.uniform(0.7, 1.5)
        class_multipliers = {'Эконом': 0.9, 'Комфорт': 1.0, 'Бизнес': 1.3, 'Премиум': 1.7}
        finishing_multipliers = {'Без отделки': 0.9, 'Черновая': 1.0, 'Чистовая': 1.1, 'Под ключ': 1.2}

        price = (base_price * total_area * developer_multiplier * district_multiplier *
                 class_multipliers[property_class] * finishing_multipliers[finishing])
        if floor == total_floors:
            price *= 1.05
        elif floor == 1:
            price *= 0.95
        if has_parking:
            price *= 1.03
        if has_loggia:
            price *= 1.02
        price = np.random.normal(price, price * 0.08)

        data.append({
            'id': i + 1,
            'developer': developer,
            'district': district,
            'property_class': property_class,
            'house_type': house_type,
            'finishing': finishing,
            'completion_year': int(completion_year),
            'total_area': round(float(total_area), 1),
            'living_area': round(float(living_area), 1),
            'kitchen_area': round(float(kitchen_area), 1),
            'rooms': int(rooms),
            'floor': int(floor),
            'total_floors': int(total_floors),
            'has_balcony': bool(has_balcony),
            'has_loggia': bool(has_loggia),
            'has_parking': bool(has_parking),
            'has_playground': bool(has_playground),
            'has_sports_zone': bool(has_sports_zone),
            'price': int(price)
        })

    df = pd.DataFrame(data)
    df['price_per_sqm'] = df['price'] / df['total_area']
    return df


# Основной класс для работы с недвижимостью
class RealEstateManager:
    def __init__(self):
        self.districts = ['Центральный', 'Восточный', 'Западный', 'Северный', 'Южный']
        self.price_predictor = PricePredictor()
        self.new_buildings_df = generate_khanty_mansiysk_real_estate_data(1500)

        self.district_coordinates = {
            'Центральный': {'lat': 61.003, 'lon': 69.002, 'radius': 0.01},
            'Восточный': {'lat': 61.005, 'lon': 69.052, 'radius': 0.015},
            'Западный': {'lat': 61.003, 'lon': 68.952, 'radius': 0.012},
            'Северный': {'lat': 61.023, 'lon': 69.002, 'radius': 0.01},
            'Южный': {'lat': 60.983, 'lon': 69.002, 'radius': 0.01}
        }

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

            district_coords = self.district_coordinates[district]
            lat = district_coords['lat'] + np.random.uniform(-district_coords['radius'], district_coords['radius'])
            lon = district_coords['lon'] + np.random.uniform(-district_coords['radius'], district_coords['radius'])

            if prop_type == 'квартира':
                rooms = np.random.choice([1, 2, 3, 4])
                area = np.random.uniform(30, 120)
                floor = np.random.randint(1, 25)
                total_floors = np.random.randint(5, 25)
                year_built = np.random.randint(1990, 2023)
                base_prices = {'Центральный': 120000, 'Восточный': 90000, 'Западный': 85000, 'Северный': 80000, 'Южный': 95000}
                price_per_m2 = base_prices[district] * np.random.uniform(0.8, 1.2)
                price = int(area * price_per_m2)

            elif prop_type == 'дом':
                area = np.random.uniform(80, 300)
                year_built = np.random.randint(1980, 2023)
                base_prices = {'Центральный': 150000, 'Восточный': 110000, 'Западный': 100000, 'Северный': 90000, 'Южный': 120000}
                price_per_m2 = base_prices[district] * np.random.uniform(0.7, 1.3)
                price = int(area * price_per_m2)
                rooms = np.random.randint(3, 8)
                floor = 1
                total_floors = 1

            else:
                area = np.random.uniform(50, 500)
                base_prices = {'Центральный': 180000, 'Восточный': 130000, 'Западный': 120000, 'Северный': 100000, 'Южный': 140000}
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
        dates = pd.date_range(start='2020-01-01', end=datetime.now(), freq='ME')
        historical_data = []
        base_prices_2020 = {'Центральный': 80000, 'Восточный': 60000, 'Западный': 55000, 'Северный': 50000, 'Южный': 65000}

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

    def analyze_new_buildings(self):
        df = self.new_buildings_df.copy()
        df['price_per_sqm'] = pd.to_numeric(df['price_per_sqm'], errors='coerce')
        df = df.dropna(subset=['price_per_sqm'])

        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        sns.histplot(data=df, x='price_per_sqm', kde=True, ax=axes[0, 0], color='skyblue')
        axes[0, 0].set_title('Распределение цены за кв.м в новостройках')
        axes[0, 0].axvline(df['price_per_sqm'].mean(), color='red', linestyle='--',
                           label=f'Средняя: {df["price_per_sqm"].mean():.0f} руб')
        axes[0, 0].legend()

        developer_counts = df['developer'].value_counts()
        axes[0, 1].pie(developer_counts.values, labels=developer_counts.index, autopct='%1.1f%%')
        axes[0, 1].set_title('Доля застройщиков на рынке')

        class_distribution = df['property_class'].value_counts()
        axes[0, 2].bar(class_distribution.index, class_distribution.values,
                       color=['lightblue', 'lightgreen', 'gold', 'lightcoral'])
        axes[0, 2].set_title('Распределение по классам недвижимости')

        year_distribution = df['completion_year'].value_counts().sort_index()
        axes[1, 0].plot(year_distribution.index, year_distribution.values, marker='o', linewidth=2)
        axes[1, 0].set_title('Динамика сдачи объектов по годам')

        sns.boxplot(data=df, x='rooms', y='total_area', ax=axes[1, 1])
        axes[1, 1].set_title('Распределение площадей по количеству комнат')

        house_type_dist = df['house_type'].value_counts()
        axes[1, 2].barh(house_type_dist.index, house_type_dist.values, color='lightseagreen')
        axes[1, 2].set_title('Распределение по типам домов')

        plt.tight_layout()
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close()
        return f'data:image/png;base64,{plot_url}'

    def get_market_stats(self):
        df = self.new_buildings_df
        return {
            'total_properties': len(df),
            'avg_price_per_sqm': df['price_per_sqm'].mean(),
            'median_price_per_sqm': df['price_per_sqm'].median(),
            'min_price': df['price_per_sqm'].min(),
            'max_price': df['price_per_sqm'].max(),
            'developers_count': df['developer'].nunique(),
            'districts_count': df['district'].nunique(),
            'completion_years': df['completion_year'].unique().tolist()
        }


# Инициализация менеджера
real_estate_manager = RealEstateManager()


# Функция: улучшенная карта
def create_enhanced_price_map(properties):
    if not properties:
        return "<div class='alert alert-warning'>Нет данных для отображения</div>"

    df = pd.DataFrame(properties)
    df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
    df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    df['area'] = pd.to_numeric(df['area'], errors='coerce')
    df['price_per_m2'] = pd.to_numeric(df['price_per_m2'], errors='coerce')
    df = df.dropna(subset=['latitude', 'longitude'])

    if df.empty:
        return "<div class='alert alert-warning'>Нет данных с корректными координатами</div>"

    fig = px.scatter_mapbox(
        df,
        lat='latitude',
        lon='longitude',
        color='price',
        size='area',
        hover_name='property_type',
        hover_data={
            'price': ':,.0f',
            'area': ':.1f',
            'rooms': True,
            'district': True,
            'price_per_m2': ':,.0f',
            'address': True
        },
        color_continuous_scale='viridis',
        size_max=15,
        zoom=10,
        height=600,
        title='<b>Карта цен на недвижимость в Ханты-Мансийске</b>'
    )

    fig.update_layout(
        mapbox_style='open-street-map',
        margin={'r': 0, 't': 50, 'l': 0, 'b': 0},
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        title_x=0.5,
        title_font_size=20,
        coloraxis_colorbar=dict(title='Цена, ₽')
    )

    return fig.to_html(
        full_html=False,
        include_plotlyjs=True,
        config={'displayModeBar': True, 'scrollZoom': True}
    )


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


# === Маршруты ===
@app.route('/')
def main():
    stats = real_estate_manager.get_market_stats()
    analysis_plot = real_estate_manager.analyze_new_buildings()
    plots = create_main_plots()
    return render_template_string(main_html, active_page='main', stats=stats, analysis_plot=analysis_plot, plots=plots)


# Шаблон main_html — остаётся без изменений (вставлен ниже)
main_html = """<!DOCTYPE html>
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
        .market-analysis { background: white; border-radius: 10px; padding: 20px; margin-bottom: 20px; }
    </style>
</head>
<body>
    <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
        <div class="container-fluid">
            <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
            <div class="navbar-nav">
                <a class="nav-link {% if active_page == 'main' %}active{% endif %}" href="/">Главная</a>
                <a class="nav-link {% if active_page == 'new_buildings' %}active{% endif %}" href="/new_buildings">Новостройки</a>
                <a class="nav-link {% if active_page == 'search' %}active{% endif %}" href="/search">Поиск</a>
                <a class="nav-link {% if active_page == 'map' %}active{% endif %}" href="/map">Карта Plotly</a>
                <a class="nav-link {% if active_page == 'yandex_map' %}active{% endif %}" href="/yandex_map">Яндекс Карта</a>
                <a class="nav-link {% if active_page == 'forecast' %}active{% endif %}" href="/forecast">Прогноз</a>
                <a class="nav-link {% if active_page == 'history' %}active{% endif %}" href="/history">История цен</a>
                <a class="nav-link {% if active_page == 'api' %}active{% endif %}" href="/api_docs">API</a>
                {% if current_user.is_authenticated %}
                <a class="nav-link" href="/logout">Выйти ({{ current_user.username }})</a>
                {% else %}
                <a class="nav-link" href="/login">Войти</a>
                <a class="nav-link" href="/register">Регистрация</a>
                {% endif %}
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

        <div class="market-analysis">
            <h3 class="mb-4">🏗️ Анализ рынка новостроек Ханты-Мансийска</h3>
            <div class="row">
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>Объектов в базе</h5>
                            <h3>{{ stats.total_properties }}</h3>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>Средняя цена м²</h5>
                            <h3>{{ "%.0f"|format(stats.avg_price_per_sqm) }} ₽</h3>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>Застройщиков</h5>
                            <h3>{{ stats.developers_count }}</h3>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card stat-card">
                        <div class="card-body text-center">
                            <h5>Районов</h5>
                            <h3>{{ stats.districts_count }}</h3>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <div class="market-analysis">
            <h4 class="mb-4">📊 Визуализация рынка новостроек</h4>
            <div class="text-center">
                <img src="{{ analysis_plot }}" class="img-fluid" alt="Анализ рынка новостроек">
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
                                <a href="/new_buildings" class="btn btn-outline-primary w-100 mb-2">Новостройки</a>
                            </div>
                            <div class="col-md-2">
                                <a href="/search" class="btn btn-outline-success w-100 mb-2">Поиск</a>
                            </div>
                            <div class="col-md-2">
                                <a href="/map" class="btn btn-outline-warning w-100 mb-2">Карта Plotly</a>
                            </div>
                            <div class="col-md-2">
                                <a href="/yandex_map" class="btn btn-outline-info w-100 mb-2">Яндекс Карта</a>
                            </div>
                            <div class="col-md-2">
                                <a href="/forecast" class="btn btn-outline-dark w-100 mb-2">Прогноз</a>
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
</html>"""

# Остальные маршруты (без изменений, для краткости — сокращены)
@app.route('/new_buildings')
def new_buildings_analysis():
    # ... логика ...
    return render_template_string("...")

# [Прочие маршруты: /search, /map, /yandex_map и т.д. — остаются без изменений]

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

