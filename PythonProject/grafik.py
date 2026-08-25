import matplotlib.pyplot as plt
import numpy as np

# ===== Исходные данные =====
L = 5.4          # длина балки, м
F = 18           # сила на конце, кН
M = 16           # момент на конце, кН·м
q = 6            # распределённая нагрузка, кН/м
q2 = 12          # 2q = 12 кН/м

# Реакции (из вашей схемы)
R_A = 50.4       # кН
M_A = 132.64     # кН·м

# ===== Функции для Q и M =====
def Q(x):
    """Поперечная сила в сечении x (кН)"""
    if x <= 2.7:          # участок с 2q = 12 кН/м
        return R_A - q2 * x
    else:                 # участок с q = 6 кН/м
        return R_A - q2 * 2.7 - q * (x - 2.7)

def M(x):
    """Изгибающий момент в сечении x (кН·м)"""
    if x <= 2.7:
        return -M_A + R_A * x - q2 * x**2 / 2
    else:
        return -M_A + R_A * x - q2 * 2.7**2 / 2 - q2 * 2.7 * (x - 2.7) - q * (x - 2.7)**2 / 2

# ===== Построение =====
x_vals = np.linspace(0, L, 500)
Q_vals = [Q(x) for x in x_vals]
M_vals = [M(x) for x in x_vals]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

# Эпюра Q
ax1.plot(x_vals, Q_vals, 'b-', linewidth=2)
ax1.fill_between(x_vals, 0, Q_vals, where=(np.array(Q_vals) >= 0), color='blue', alpha=0.3)
ax1.fill_between(x_vals, 0, Q_vals, where=(np.array(Q_vals) <= 0), color='red', alpha=0.3)
ax1.axhline(y=0, color='black', linewidth=0.8)
ax1.set_ylabel('Q, кН', fontsize=12)
ax1.set_title('Эпюра поперечных сил Q', fontsize=12)
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.set_xlim(0, L)

# Эпюра M
ax2.plot(x_vals, M_vals, 'r-', linewidth=2)
ax2.fill_between(x_vals, 0, M_vals, where=(np.array(M_vals) >= 0), color='red', alpha=0.3)
ax2.fill_between(x_vals, 0, M_vals, where=(np.array(M_vals) <= 0), color='blue', alpha=0.3)
ax2.axhline(y=0, color='black', linewidth=0.8)
ax2.set_ylabel('M, кН·м', fontsize=12)
ax2.set_title('Эпюра изгибающих моментов M', fontsize=12)
ax2.set_xlabel('x, м', fontsize=12)
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.set_xlim(0, L)

plt.tight_layout()
plt.savefig('epury_Q_M.png', dpi=150, bbox_inches='tight')
plt.show()

# ===== Вывод контрольных точек =====
print("=" * 50)
print("Контрольные значения:")
print("=" * 50)
print(f"x=0     : Q = {Q(0):.2f} кН, M = {M(0):.2f} кН·м")
print(f"x=2.7   : Q = {Q(2.7):.2f} кН, M = {M(2.7):.2f} кН·м")
print(f"x=5.4   : Q = {Q(5.4):.2f} кН, M = {M(5.4):.2f} кН·м")
print("=" * 50)