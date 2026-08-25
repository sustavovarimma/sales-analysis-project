import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import logging
from typing import Dict, Any, Optional
import os

logger = logging.getLogger(__name__)


class NotificationManager:
    def __init__(self):
        self.smtp_server = os.getenv('SMTP_SERVER', 'smtp.gmail.com')
        self.smtp_port = int(os.getenv('SMTP_PORT', 587))
        self.email = os.getenv('NOTIFICATION_EMAIL', '')
        self.password = os.getenv('NOTIFICATION_PASSWORD', '')

    def send_price_alert(self, user_email: str, property_data: Dict[str, Any],
                         price_change: float) -> bool:
        """Отправка уведомления об изменении цены"""
        try:
            subject = f"💰 Изменение цены на недвижимость в {property_data['district']} районе"

            html_content = f"""
            <h3>Обнаружено изменение цены!</h3>
            <p>Объект: {property_data['property_type']} в {property_data['district']} районе</p>
            <p>Адрес: {property_data['address']}</p>
            <p>Площадь: {property_data['area']} м²</p>
            <p><strong>Изменение цены: {price_change:.1f}%</strong></p>
            <p>Новая цена: {property_data['price']:,.0f} ₽</p>
            <p>Цена за м²: {property_data['price_per_m2']:,.0f} ₽</p>
            <br>
            <p><a href="{property_data.get('url', '#')}">Посмотреть объявление</a></p>
            """

            # В демо-режиме просто логируем
            logger.info(f"Price alert would be sent to {user_email}: {subject}")
            print(f"DEMO: Price alert to {user_email}")
            print(f"Subject: {subject}")
            print(f"Content: {html_content}")
            return True

        except Exception as e:
            logger.error(f"Error sending price alert: {str(e)}")
            return False

    def send_market_report(self, user_email: str, report_data: Dict[str, Any]) -> bool:
        """Отправка рыночного отчета"""
        subject = "📊 Еженедельный отчет по рынку недвижимости Ханты-Мансийска"

        html_content = f"""
        <h3>Рыночный отчет</h3>
        <p>Средние цены за неделю:</p>
        <ul>
            <li>Квартиры: {report_data.get('avg_apartment_price', 0):,.0f} ₽/м²</li>
            <li>Дома: {report_data.get('avg_house_price', 0):,.0f} ₽/м²</li>
            <li>Коммерция: {report_data.get('avg_commercial_price', 0):,.0f} ₽/м²</li>
        </ul>
        <p>Изменение цен за неделю: {report_data.get('price_change_week', 0)}%</p>
        <p>Всего новых объявлений: {report_data.get('new_listings', 0)}</p>
        """

        logger.info(f"Market report would be sent to {user_email}")
        print(f"DEMO: Market report to {user_email}")
        return True

    def send_email(self, to_email: str, subject: str, html_content: str) -> bool:
        """Отправка email (демо-версия)"""
        try:
            # Для реальной отправки раскомментируйте этот код:
            """
            msg = MIMEMultipart()
            msg['From'] = self.email
            msg['To'] = to_email
            msg['Subject'] = subject

            msg.attach(MIMEText(html_content, 'html'))

            server = smtplib.SMTP(self.smtp_server, self.smtp_port)
            server.starttls()
            server.login(self.email, self.password)
            server.send_message(msg)
            server.quit()
            """

            logger.info(f"DEMO: Email to {to_email} with subject '{subject}'")
            print(f"DEMO: Email to {to_email}")
            print(f"Subject: {subject}")
            print(f"Content preview: {html_content[:200]}...")
            return True

        except Exception as e:
            logger.error(f"Error sending email: {str(e)}")
            return False