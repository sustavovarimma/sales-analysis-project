from flask import Blueprint, render_template_string, request, jsonify, flash, redirect, url_for
from flask_login import login_required, current_user
from functools import wraps
import asyncio

admin_bp = Blueprint('admin', __name__, url_prefix='/admin')


def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated or current_user.username != 'admin':
            flash('Требуются права администратора', 'error')
            return redirect(url_for('main'))
        return f(*args, **kwargs)

    return decorated_function


@admin_bp.route('/')
@login_required
@admin_required
def admin_dashboard():
    """Панель управления администратора"""
    from app import db, Property, User, APILog

    stats = {
        'total_properties': Property.query.count(),
        'active_properties': Property.query.filter_by(is_active=True).count(),
        'total_users': User.query.count(),
        'api_requests': APILog.query.count()
    }

    recent_properties = Property.query.order_by(Property.parsed_at.desc()).limit(10).all()

    admin_html = """
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Панель администратора</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    </head>
    <body class="bg-light">
        <nav class="navbar navbar-dark bg-dark">
            <div class="container-fluid">
                <a class="navbar-brand" href="/admin">
                    <i class="fas fa-cogs"></i> Панель администратора
                </a>
                <div class="navbar-nav ms-auto">
                    <a class="nav-link" href="/">Вернуться на сайт</a>
                    <a class="nav-link" href="/logout">Выйти</a>
                </div>
            </div>
        </nav>

        <div class="container mt-4">
            <!-- Статистика -->
            <div class="row mb-4">
                <div class="col-md-3">
                    <div class="card text-white bg-primary">
                        <div class="card-body">
                            <div class="d-flex justify-content-between">
                                <div>
                                    <h4>{{ stats.total_properties }}</h4>
                                    <p>Всего объектов</p>
                                </div>
                                <i class="fas fa-building fa-2x"></i>
                            </div>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card text-white bg-success">
                        <div class="card-body">
                            <div class="d-flex justify-content-between">
                                <div>
                                    <h4>{{ stats.active_properties }}</h4>
                                    <p>Активных</p>
                                </div>
                                <i class="fas fa-check-circle fa-2x"></i>
                            </div>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card text-white bg-warning">
                        <div class="card-body">
                            <div class="d-flex justify-content-between">
                                <div>
                                    <h4>{{ stats.total_users }}</h4>
                                    <p>Пользователей</p>
                                </div>
                                <i class="fas fa-users fa-2x"></i>
                            </div>
                        </div>
                    </div>
                </div>
                <div class="col-md-3">
                    <div class="card text-white bg-info">
                        <div class="card-body">
                            <div class="d-flex justify-content-between">
                                <div>
                                    <h4>{{ stats.api_requests }}</h4>
                                    <p>API запросов</p>
                                </div>
                                <i class="fas fa-code fa-2x"></i>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Управление -->
            <div class="row">
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5><i class="fas fa-sync-alt"></i> Управление данными</h5>
                        </div>
                        <div class="card-body">
                            <button class="btn btn-primary mb-2 w-100" onclick="updateProperties()">
                                <i class="fas fa-download"></i> Обновить данные
                            </button>
                            <button class="btn btn-warning mb-2 w-100" onclick="cleanupOldData()">
                                <i class="fas fa-trash"></i> Очистить старые данные
                            </button>
                        </div>
                    </div>
                </div>

                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5><i class="fas fa-cog"></i> Быстрые действия</h5>
                        </div>
                        <div class="card-body">
                            <a href="/search" class="btn btn-info mb-2 w-100">
                                <i class="fas fa-search"></i> Поиск недвижимости
                            </a>
                            <a href="/map" class="btn btn-success mb-2 w-100">
                                <i class="fas fa-map"></i> Просмотр карты
                            </a>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Последние объекты -->
            <div class="card mt-4">
                <div class="card-header">
                    <h5><i class="fas fa-list"></i> Последние добавленные объекты</h5>
                </div>
                <div class="card-body">
                    <div class="table-responsive">
                        <table class="table table-striped">
                            <thead>
                                <tr>
                                    <th>ID</th>
                                    <th>Тип</th>
                                    <th>Район</th>
                                    <th>Цена</th>
                                    <th>Площадь</th>
                                    <th>Источник</th>
                                    <th>Дата</th>
                                </tr>
                            </thead>
                            <tbody>
                                {% for prop in recent_properties %}
                                <tr>
                                    <td>{{ prop.id }}</td>
                                    <td>{{ prop.property_type }}</td>
                                    <td>{{ prop.district }}</td>
                                    <td>{{ "%.2f"|format(prop.price / 1000000) }} млн</td>
                                    <td>{{ prop.area }} м²</td>
                                    <td>{{ prop.source }}</td>
                                    <td>{{ prop.parsed_at.strftime('%d.%m.%Y %H:%M') }}</td>
                                </tr>
                                {% endfor %}
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>
        </div>

        <script>
        function updateProperties() {
            fetch('/admin/api/update-properties', {method: 'POST'})
                .then(response => response.json())
                .then(data => {
                    alert('Обновление запущено: ' + data.message);
                    setTimeout(() => location.reload(), 2000);
                });
        }

        function cleanupOldData() {
            if (confirm('Удалить объекты старше 30 дней?')) {
                fetch('/admin/api/cleanup-data', {method: 'POST'})
                    .then(response => response.json())
                    .then(data => {
                        alert('Очистка завершена: ' + data.message);
                        location.reload();
                    });
            }
        }
        </script>
    </body>
    </html>
    """

    return render_template_string(
        admin_html,
        stats=stats,
        recent_properties=recent_properties
    )


@admin_bp.route('/api/update-properties', methods=['POST'])
@login_required
@admin_required
def api_update_properties():
    """API для обновления данных о недвижимости"""
    try:
        from app import real_estate_manager

        # Запускаем обновление в фоновом режиме
        asyncio.run(real_estate_manager.update_properties_from_real_sources())

        return jsonify({
            'status': 'success',
            'message': 'Обновление данных запущено'
        })

    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Ошибка при обновлении: {str(e)}'
        }), 500


@admin_bp.route('/api/cleanup-data', methods=['POST'])
@login_required
@admin_required
def api_cleanup_data():
    """Очистка старых данных"""
    try:
        from app import db, Property
        from datetime import datetime, timedelta

        cutoff_date = datetime.utcnow() - timedelta(days=30)
        deleted_count = Property.query.filter(
            Property.parsed_at < cutoff_date
        ).delete()

        db.session.commit()

        return jsonify({
            'status': 'success',
            'message': f'Удалено {deleted_count} старых объектов'
        })

    except Exception as e:
        db.session.rollback()
        return jsonify({
            'status': 'error',
            'message': f'Ошибка при очистке: {str(e)}'
        }), 500