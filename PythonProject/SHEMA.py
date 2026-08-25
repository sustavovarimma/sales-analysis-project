import matplotlib.pyplot as plt
import numpy as np

# Параметры
L = 5.4  # длина балки, м
L2 = L / 2  # 2.7 м
L4 = L / 4  # 1.35 м

# Нагрузки
q = 6  # кН/м
double_q = 12  # 2q
F = 18  # кН
M = 16  # кН·м

# Реакции (по вашей схеме)
R_A = 50.4  # кН
M_A = 132.64  # кН·м

# Создание рисунка
fig, ax = plt.subplots(figsize=(12, 5))

# Ось балки (толстая линия)
ax.plot([0, L], [0, 0], 'k-', linewidth=4)

# Жёсткая заделка (вертикальная линия и штриховка слева)
ax.plot([0, 0], [-0.3, 0.3], 'k-', linewidth=3)
ax.fill_between([-0.15, 0], [-0.3, -0.3], [0.3, 0.3], color='gray', alpha=0.5)
ax.text(-0.25, 0.4, 'ЗАДЕЛКА', ha='center', fontsize=8, fontweight='bold')

# Точка B (правый свободный конец)
ax.plot(L, 0, 'ko', markersize=6)
ax.text(L + 0.05, 0.05, 'B (свободный конец)', fontsize=9)

# Точка A (заделка)
ax.text(0, -0.4, 'A', fontsize=11, fontweight='bold')

# Распределённая нагрузка 2q (на левой половине? уточняю: пусть на L/2 от заделки)
x_2q = np.linspace(0, L2, 20)
y_2q = -0.15 * np.ones_like(x_2q)
ax.plot(x_2q, y_2q, 'b-', linewidth=1)
for x in np.linspace(0.1, L2 - 0.1, 10):
    ax.arrow(x, -0.08, 0, -0.08, head_width=0.05, head_length=0.03, fc='blue', ec='blue')
ax.text(L2 / 2, -0.25, '2q = 12 кН/м', ha='center', fontsize=9, color='blue')

# Распределённая нагрузка q (на правой половине)
x_q = np.linspace(L2, L, 20)
y_q = -0.15 * np.ones_like(x_q)
ax.plot(x_q, y_q, 'r-', linewidth=1)
for x in np.linspace(L2 + 0.1, L - 0.1, 10):
    ax.arrow(x, -0.08, 0, -0.08, head_width=0.05, head_length=0.03, fc='red', ec='red')
ax.text(L2 + L4, -0.25, 'q = 6 кН/м', ha='center', fontsize=9, color='red')

# Сила F (на конце?)
ax.arrow(L, 0, 0, -0.4, head_width=0.08, head_length=0.05, fc='black', ec='black')
ax.text(L + 0.08, -0.45, f'F = {F} кН', fontsize=9)

# Момент M (на конце, круговая стрелка)
ax.annotate('', xy=(L, 0.15), xytext=(L, -0.05),
            arrowprops=dict(arrowstyle='<->', lw=1.5, color='green'))
ax.text(L + 0.12, 0.05, f'M = {M} кН·м', fontsize=9, color='green')

# Реакции (сила и момент в заделке)
ax.arrow(0, 0, 0, 0.4, head_width=0.08, head_length=0.05, fc='purple', ec='purple')
ax.text(0.12, 0.35, f'R_A = {R_A} кН', fontsize=9, color='purple')

# Момент в заделке (круговая стрелка около A)
circle = plt.Circle((0, 0.25), 0.15, fill=False, edgecolor='purple', linewidth=1.5)
ax.add_patch(circle)
ax.annotate('', xy=(0.1, 0.4), xytext=(0, 0.4),
            arrowprops=dict(arrowstyle='->', lw=1.5, color='purple'))
ax.text(0.2, 0.48, f'M_A = {M_A} кН·м', fontsize=9, color='purple')

# Размерные линии
# L/2
ax.annotate('', xy=(0, -0.45), xytext=(L2, -0.45), arrowprops=dict(arrowstyle='<->', color='gray'))
ax.text(L2 / 2, -0.55, 'L/2 = 2.7 м', ha='center', fontsize=8)

# L/4 (левая часть от L/2 до 3L/4)
ax.annotate('', xy=(L2, -0.65), xytext=(L2 + L4, -0.65), arrowprops=dict(arrowstyle='<->', color='gray'))
ax.text(L2 + L4 / 2, -0.75, 'L/4 = 1.35 м', ha='center', fontsize=8)

# L/4 (правая часть)
ax.annotate('', xy=(L2 + L4, -0.65), xytext=(L, -0.65), arrowprops=dict(arrowstyle='<->', color='gray'))
ax.text(L2 + L4 + L4 / 2, -0.75, 'L/4 = 1.35 м', ha='center', fontsize=8)

# Общая L
ax.annotate('', xy=(0, -0.95), xytext=(L, -0.95), arrowprops=dict(arrowstyle='<->', color='black', lw=1.5))
ax.text(L / 2, -1.05, f'L = {L} м', ha='center', fontsize=10, fontweight='bold')

# Настройки отображения
ax.set_xlim(-0.5, L + 0.8)
ax.set_ylim(-1.3, 0.8)
ax.axis('off')
ax.set_title('Рисунок 1 — Расчётная схема консольной балки', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('shema_baldki.png', dpi=150, bbox_inches='tight')
plt.show()