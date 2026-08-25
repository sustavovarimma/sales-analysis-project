from flask import Flask, render_template_string, request, jsonify, session, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from flask_migrate import Migrate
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
import os
import jwt
from functools import wraps
import logging

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Конфигурация PostgreSQL
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'your-secret-key-here')
app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv('DATABASE_URL',
                                                  'postgresql://real_estate_user:your_password@localhost:5432/real_estate_db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
    'pool_recycle': 300,
    'pool_pre_ping': True
}

# Инициализация расширений
db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
migrate = Migrate(app, db)


# Модели базы данных (адаптированные для PostgreSQL)
class User(UserMixin, db.Model):
    __tablename__ = 'users'

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(120), nullable=False)
    api_key = db.Column(db.String(120), unique=True, index=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_login = db.Column(db.DateTime)
    is_active = db.Column(db.Boolean, default=True)
    subscription_tier = db.Column(db.String(20), default='free')


class Property(db.Model):
    __tablename__ = 'properties'

    id = db.Column(db.Integer, primary_key=True)
    external_id = db.Column(db.String(100), unique=True, index=True)
    source = db.Column(db.String(50), index=True)
    district = db.Column(db.String(100), index=True)
    property_type = db.Column(db.String(50), index=True)
    price = db.Column(db.Numeric(12, 2))  # Для денежных значений
    area = db.Column(db.Numeric(8, 2))
    rooms = db.Column(db.Integer, index=True)
    floor = db.Column(db.Integer)
    total_floors = db.Column(db.Integer)
    year_built = db.Column(db.Integer, index=True)
    price_per_m2 = db.Column(db.Numeric(10, 2), index=True)
    address = db.Column(db.String(200))
    latitude = db.Column(db.Numeric(9, 6))
    longitude = db.Column(db.Numeric(9, 6))
    description = db.Column(db.Text)
    url = db.Column(db.String(300))
    parsed_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    is_active = db.Column(db.Boolean, default=True, index=True)
    last_updated = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class PriceHistory(db.Model):
    __tablename__ = 'price_history'

    id = db.Column(db.Integer, primary_key=True)
    district = db.Column(db.String(100), index=True)
    property_type = db.Column(db.String(50), index=True)
    price_per_m2 = db.Column(db.Numeric(10, 2))
    date = db.Column(db.Date, index=True)
    source = db.Column(db.String(50))
    property_count = db.Column(db.Integer)


class APILog(db.Model):
    __tablename__ = 'api_logs'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), index=True)
    endpoint = db.Column(db.String(100), index=True)
    parameters = db.Column(db.Text)
    response_time = db.Column(db.Numeric(8, 4))
    status_code = db.Column(db.Integer)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    ip_address = db.Column(db.String(45))


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# Функция для инициализации базы данных
def init_db():
    """Инициализация базы данных с примерами данных"""
    with app.app_context():
        # Создаем таблицы
        db.create_all()

        # Создаем индексы для производительности
        try:
            db.session.execute('''
                CREATE INDEX IF NOT EXISTS idx_properties_composite 
                ON properties (district, property_type, rooms, is_active)
            ''')
            db.session.execute('''
                CREATE INDEX IF NOT EXISTS idx_price_history_composite 
                ON price_history (district, property_type, date)
            ''')
            db.session.commit()
        except Exception as e:
            logger.warning(f"Index creation warning: {e}")

        # Создаем тестового пользователя если нет пользователей
        if not User.query.first():
            test_user = User(
                username='admin',
                email='admin@example.com',
                password_hash=bcrypt.generate_password_hash('admin123').decode('utf-8'),
                api_key=jwt.encode({
                    'username': 'admin',
                    'exp': datetime.utcnow() + timedelta(days=365)
                }, app.config['SECRET_KEY'], algorithm='HS256'),
                subscription_tier='premium'
            )
            db.session.add(test_user)
            db.session.commit()
            print("Created test user: admin / admin123")

        # Добавляем примерные данные о недвижимости
        if not Property.query.first():
            add_sample_properties()

        # Добавляем исторические данные
        if not PriceHistory.query.first():
            add_historical_data()


def add_sample_properties():
    """Добавление примерных данных о недвижимости"""
    districts = ['Центральный', 'Восточный', 'Западный', 'Северный', 'Южный']
    property_types = ['квартира', 'дом', 'коммерция']

    for i in range(200):
        district = np.random.choice(districts)
        prop_type = np.random.choice(property_types)

        if prop_type == 'квартира':
            rooms = np.random.choice([1, 2, 3, 4])
            area = float(np.random.uniform(30, 120))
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
            price = float(area * price_per_m2)

        elif prop_type == 'дом':
            area = float(np.random.uniform(80, 300))
            year_built = np.random.randint(1980, 2023)

            base_prices = {
                'Центральный': 150000,
                'Восточный': 110000,
                'Западный': 100000,
                'Северный': 90000,
                'Южный': 120000
            }

            price_per_m2 = base_prices[district] * np.random.uniform(0.7, 1.3)
            price = float(area * price_per_m2)
            rooms = np.random.randint(3, 8)
            floor = 1
            total_floors = 1

        else:  # коммерция
            area = float(np.random.uniform(50, 500))
            base_prices = {
                'Центральный': 180000,
                'Восточный': 130000,
                'Западный': 120000,
                'Северный': 100000,
                'Южный': 140000
            }

            price_per_m2 = base_prices[district] * np.random.uniform(0.6, 1.4)
            price = float(area * price_per_m2)
            rooms = 0
            floor = np.random.randint(1, 10)
            total_floors = np.random.randint(5, 15)
            year_built = np.random.randint(1995, 2023)

        property_obj = Property(
            external_id=f'sample_{i}',
            source='sample',
            district=district,
            property_type=prop_type,
            price=price,
            area=area,
            rooms=rooms,
            floor=floor,
            total_floors=total_floors,
            year_built=year_built,
            price_per_m2=float(price / area),
            address=f'{district} район, ул. Примерная, д. {i + 1}',
            description=f'{prop_type} в {district} районе',
            latitude=float(61.0 + np.random.uniform(-0.05, 0.05)),
            longitude=float(69.0 + np.random.uniform(-0.05, 0.05)),
            url=f'https://example.com/property/{i}',
            is_active=True
        )

        db.session.add(property_obj)

    db.session.commit()
    print("Added sample properties to database")


def add_historical_data():
    """Добавление исторических данных о ценах"""
    districts = ['Центральный', 'Восточный', 'Западный', 'Северный', 'Южный']
    dates = pd.date_range(start='2020-01-01', end=datetime.now(), freq='M')

    base_prices_2020 = {
        'Центральный': 80000, 'Восточный': 60000, 'Западный': 55000,
        'Северный': 50000, 'Южный': 65000
    }

    for date in dates:
        year_factor = 1 + (date.year - 2020) * 0.08
        month_variation = np.random.uniform(0.95, 1.05)

        for district in districts:
            base_price = base_prices_2020[district] * year_factor * month_variation
            price_per_m2 = float(base_price)

            history_entry = PriceHistory(
                district=district,
                property_type='квартира',
                price_per_m2=price_per_m2,
                date=date.date(),
                source='generated',
                property_count=np.random.randint(50, 200)
            )

            db.session.add(history_entry)

    db.session.commit()
    print("Added historical price data to database")


# Класс для работы с недвижимостью
class RealEstateManager:
    def __init__(self):
        self.districts = ['Центральный', 'Восточный', 'Западный', 'Северный', 'Южный']

    def get_properties(self, **filters):
        """Получение недвижимости из базы данных с фильтрами"""
        try:
            query = Property.query.filter_by(is_active=True)

            if filters.get('district'):
                query = query.filter(Property.district == filters['district'])
            if filters.get('property_type'):
                query = query.filter(Property.property_type == filters['property_type'])
            if filters.get('rooms'):
                query = query.filter(Property.rooms == filters['rooms'])
            if filters.get('price_min'):
                query = query.filter(Property.price >= float(filters['price_min']))
            if filters.get('price_max'):
                query = query.filter(Property.price <= float(filters['price_max']))
            if filters.get('area_min'):
                query = query.filter(Property.area >= float(filters['area_min']))

            # Только свежие данные (последние 30 дней)
            month_ago = datetime.utcnow() - timedelta(days=30)
            query = query.filter(Property.parsed_at >= month_ago)

            properties = query.limit(100).all()

            # Конвертируем в словари
            result = []
            for prop in properties:
                result.append({
                    'id': prop.id,
                    'external_id': prop.external_id,
                    'source': prop.source,
                    'district': prop.district,
                    'property_type': prop.property_type,
                    'price': float(prop.price) if prop.price else None,
                    'area': float(prop.area) if prop.area else None,
                    'rooms': prop.rooms,
                    'floor': prop.floor,
                    'total_floors': prop.total_floors,
                    'year_built': prop.year_built,
                    'price_per_m2': float(prop.price_per_m2) if prop.price_per_m2 else None,
                    'address': prop.address,
                    'latitude': float(prop.latitude) if prop.latitude else None,
                    'longitude': float(prop.longitude) if prop.longitude else None,
                    'description': prop.description,
                    'url': prop.url,
                    'parsed_at': prop.parsed_at
                })

            return result

        except Exception as e:
            logger.error(f"Database error: {str(e)}")
            return []

    def get_historical_prices(self, district=None, property_type='квартира'):
        """Получение исторических данных о ценах"""
        try:
            query = PriceHistory.query.filter_by(property_type=property_type)

            if district:
                query = query.filter_by(district=district)

            history_data = query.order_by(PriceHistory.date).all()

            result = []
            for entry in history_data:
                result.append({
                    'date': entry.date,
                    'district': entry.district,
                    'price_per_m2': float(entry.price_per_m2) if entry.price_per_m2 else None,
                    'type': entry.property_type,
                    'property_count': entry.property_count
                })

            return result

        except Exception as e:
            logger.error(f"Historical data error: {str(e)}")
            return []


# Инициализация менеджера
real_estate_manager = RealEstateManager()


# Простые HTML шаблоны (основные маршруты)
@app.route('/')
def main():
    return render_template_string('''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Недвижимость Ханты-Мансийска</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
            <div class="container">
                <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
            </div>
        </nav>
        <div class="container mt-4">
            <h1>Анализ рынка недвижимости Ханты-Мансийска</h1>
            <p>База данных: PostgreSQL</p>
            <div class="row">
                <div class="col-md-4">
                    <div class="card">
                        <div class="card-body">
                            <h5>Поиск недвижимости</h5>
                            <a href="/search" class="btn btn-primary">Поиск</a>
                        </div>
                    </div>
                </div>
                <div class="col-md-4">
                    <div class="card">
                        <div class="card-body">
                            <h5>Статистика</h5>
                            <a href="/stats" class="btn btn-success">Статистика</a>
                        </div>
                    </div>
                </div>
                <div class="col-md-4">
                    <div class="card">
                        <div class="card-body">
                            <h5>API</h5>
                            <a href="/api_docs" class="btn btn-info">Документация</a>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </body>
    </html>
    ''')


@app.route('/search')
def search_properties():
    """Поиск недвижимости"""
    district = request.args.get('district', '')
    property_type = request.args.get('property_type', '')
    rooms = request.args.get('rooms', '')

    filters = {}
    if district:
        filters['district'] = district
    if property_type:
        filters['property_type'] = property_type
    if rooms:
        filters['rooms'] = int(rooms)

    properties = real_estate_manager.get_properties(**filters)

    return render_template_string('''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Поиск недвижимости</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
            <div class="container">
                <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
            </div>
        </nav>
        <div class="container mt-4">
            <h2>Поиск недвижимости</h2>

            <div class="row">
                <div class="col-md-3">
                    <div class="card">
                        <div class="card-header">Фильтры</div>
                        <div class="card-body">
                            <form method="GET">
                                <div class="mb-3">
                                    <label>Район</label>
                                    <select name="district" class="form-select">
                                        <option value="">Все</option>
                                        {% for district in districts %}
                                        <option value="{{ district }}" {% if selected_district == district %}selected{% endif %}>{{ district }}</option>
                                        {% endfor %}
                                    </select>
                                </div>
                                <div class="mb-3">
                                    <label>Тип</label>
                                    <select name="property_type" class="form-select">
                                        <option value="">Все</option>
                                        <option value="квартира" {% if selected_type == 'квартира' %}selected{% endif %}>Квартира</option>
                                        <option value="дом" {% if selected_type == 'дом' %}selected{% endif %}>Дом</option>
                                        <option value="коммерция" {% if selected_type == 'коммерция' %}selected{% endif %}>Коммерция</option>
                                    </select>
                                </div>
                                <div class="mb-3">
                                    <label>Комнат</label>
                                    <select name="rooms" class="form-select">
                                        <option value="">Любое</option>
                                        <option value="1" {% if selected_rooms == '1' %}selected{% endif %}>1</option>
                                        <option value="2" {% if selected_rooms == '2' %}selected{% endif %}>2</option>
                                        <option value="3" {% if selected_rooms == '3' %}selected{% endif %}>3</option>
                                        <option value="4" {% if selected_rooms == '4' %}selected{% endif %}>4+</option>
                                    </select>
                                </div>
                                <button type="submit" class="btn btn-primary w-100">Поиск</button>
                            </form>
                        </div>
                    </div>
                </div>
                <div class="col-md-9">
                    <h4>Найдено объектов: {{ properties|length }}</h4>
                    {% for prop in properties %}
                    <div class="card mb-3">
                        <div class="card-body">
                            <h5>{{ prop.property_type|title }} • {{ prop.rooms }} комн. • {{ prop.district }}</h5>
                            <p><strong>{{ "%.2f"|format(prop.price / 1000000) }} млн ₽</strong> ({{ prop.price_per_m2|int }} ₽/м²)</p>
                            <p>Площадь: {{ prop.area }} м² • Этаж: {{ prop.floor }}/{{ prop.total_floors }}</p>
                            <small class="text-muted">{{ prop.address }}</small>
                        </div>
                    </div>
                    {% endfor %}
                </div>
            </div>
        </div>
    </body>
    </html>
    ''', properties=properties, districts=real_estate_manager.districts,
                                  selected_district=district, selected_type=property_type, selected_rooms=rooms)


@app.route('/stats')
def stats():
    """Статистика по недвижимости"""
    properties = real_estate_manager.get_properties()
    df = pd.DataFrame(properties)

    stats_data = {}
    if not df.empty:
        stats_data = {
            'total_properties': len(df),
            'avg_price': df['price'].mean(),
            'avg_price_per_m2': df['price_per_m2'].mean(),
            'by_district': df.groupby('district')['price_per_m2'].mean().to_dict(),
            'by_type': df.groupby('property_type').size().to_dict()
        }

    return jsonify(stats_data)


@app.route('/api/v1/properties')
def api_properties():
    """API для получения недвижимости"""
    filters = {
        'district': request.args.get('district'),
        'property_type': request.args.get('property_type'),
        'rooms': request.args.get('rooms', type=int)
    }

    properties = real_estate_manager.get_properties(**filters)

    return jsonify({
        'status': 'success',
        'count': len(properties),
        'data': properties
    })


@app.route('/api_docs')
def api_docs():
    """Документация API"""
    return render_template_string('''
    <!DOCTYPE html>
    <html>
    <head>
        <title>API Documentation</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark bg-dark">
            <div class="container">
                <a class="navbar-brand" href="/">Недвижимость Ханты-Мансийска</a>
            </div>
        </nav>
        <div class="container mt-4">
            <h1>API Documentation</h1>
            <div class="card">
                <div class="card-body">
                    <h5>GET /api/v1/properties</h5>
                    <p>Получение списка недвижимости</p>
                    <p><strong>Параметры:</strong></p>
                    <ul>
                        <li><code>district</code> - фильтр по району</li>
                        <li><code>property_type</code> - тип недвижимости</li>
                        <li><code>rooms</code> - количество комнат</li>
                    </ul>
                    <p><strong>Пример:</strong></p>
                    <code>GET /api/v1/properties?district=Центральный&property_type=квартира&rooms=2</code>
                </div>
            </div>
        </div>
    </body>
    </html>
    ''')


if __name__ == '__main__':
    # Инициализация базы данных
    init_db()

    # Запуск приложения
    app.run(debug=True, host='0.0.0.0', port=5000)