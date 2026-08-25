import matplotlib.pyplot as plt
import numpy as np

L = 5.4
x = np.linspace(0, L, 100)

fig, ax = plt.subplots(figsize=(10, 3))

# Ось балки
ax.plot([0, L], [0, 0], 'k-', lw=2)

# Опоры
ax.plot(1.35, 0, 'k^', markersize=12, label='Опора A (неподвижная)')
ax.plot(4.05, 0, 'kv', markersize=12, label='Опора B (подвижная)')

# Распределённые нагрузки
ax.annotate('', xy=(0, -0.2), xytext=(1.35, -0.2), arrowprops=dict(arrowstyle='<->', color='blue'))
ax.text(0.675, -0.35, '2q = 12 кН/м', ha='center', fontsize=9, color='blue')

ax.annotate('', xy=(1.35, -0.2), xytext=(4.05, -0.2), arrowprops=dict(arrowstyle='<->', color='red'))
ax.text(2.7, -0.35, 'q = 6 кН/м', ha='center', fontsize=9, color='red')

# Сила F
ax.arrow(0, 0, 0, -0.4, head_width=0.1, head_length=0.05, fc='black', ec='black')
ax.text(0.1, -0.5, 'F = 18 кН', fontsize=9)

# Момент M
ax.annotate('', xy=(5.4, 0.1), xytext=(5.4, -0.1), arrowprops=dict(arrowstyle='<->', color='green'))
ax.text(5.55, 0, 'M = 16 кН·м', fontsize=9, color='green')

# Размеры
ax.annotate('', xy=(0, 0.1), xytext=(1.35, 0.1), arrowprops=dict(arrowstyle='<->', color='gray'))
ax.text(0.675, 0.2, 'L/4', ha='center', fontsize=8)

ax.annotate('', xy=(1.35, 0.1), xytext=(4.05, 0.1), arrowprops=dict(arrowstyle='<->', color='gray'))
ax.text(2.7, 0.2, 'L/2', ha='center', fontsize=8)

ax.annotate('', xy=(4.05, 0.1), xytext=(5.4, 0.1), arrowprops=dict(arrowstyle='<->', color='gray'))
ax.text(4.725, 0.2, 'L/4', ha='center', fontsize=8)

ax.set_xlim(-0.2, 5.6)
ax.set_ylim(-0.7, 0.5)
ax.axis('off')
plt.title('Расчётная схема балки', fontsize=12)
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()