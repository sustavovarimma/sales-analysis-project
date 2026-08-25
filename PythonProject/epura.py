import matplotlib.pyplot as plt
import numpy as np

# ===== Исходные данные (финал) =====
a = 0.4          # м
F = 150          # кН
A_cm2 = 120      # см^2 (окончательная площадь на уч. III)
A_m2 = A_cm2 / 1e4  # м^2

# Площади участков
A1_m2 = 2 * A_m2
A2_m2 = 1.5 * A_m2
A3_m2 = A_m2

# Продольные силы (кН)
N1 = -5 * F    # -750 кН
N2 = -7 * F    # -1050 кН
N3 = -7 * F

# Длины участков (м)
L1 = 2 * a
L2 = a
L3 = a

# Напряжения (МПа) -> 1 кН/см^2 = 10 МПа, но проще через Па:
# sigma_kPa = N_кН / A_м2   (кН/м^2 = кПа)
sigma1_kPa = N1 / A1_m2   # кПа
sigma2_kPa = N2 / A2_m2
sigma3_kPa = N3 / A3_m2
# Переводим в МПа
sigma1 = sigma1_kPa / 1000
sigma2 = sigma2_kPa / 1000
sigma3 = sigma3_kPa / 1000

# Модуль Юнга (Па)
E_Pa = 210e9

# Деформации участков (м) -> потом в мм
dl1 = abs(N1 * 1000) * L1 / (E_Pa * A1_m2)   # N1 в Ньютонах
dl2 = abs(N2 * 1000) * L2 / (E_Pa * A2_m2)
dl3 = abs(N3 * 1000) * L3 / (E_Pa * A3_m2)

# Перемещения (мм) от заделки справа
lambda3_mm = -dl3 * 1000
lambda2_mm = lambda3_mm - dl2 * 1000
lambda1_mm = lambda2_mm - dl1 * 1000

# Координаты для эпюр (узлы)
x_nodes = [0, L1, L1 + L2, L1 + L2 + L3]  # м
x_labels = ['0', '2a', '3a', '4a']

# ===== Построение трёх эпюр =====
fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)

# ---- Эпюра N (кН) ----
ax = axes[0]
ax.plot([0, L1], [N1, N1], 'r-', linewidth=2)
ax.plot([L1, L1 + L2], [N2, N2], 'r-', linewidth=2)
ax.plot([L1 + L2, L1 + L2 + L3], [N3, N3], 'r-', linewidth=2)
ax.axhline(0, color='black', linewidth=0.8)
ax.fill_between([0, L1], 0, N1, where=(np.array([0, L1]) >= 0), color='red', alpha=0.2)
ax.fill_between([L1, L1 + L2], 0, N2, color='red', alpha=0.2)
ax.fill_between([L1 + L2, L1 + L2 + L3], 0, N3, color='red', alpha=0.2)

ax.set_ylabel('N, кН')
ax.set_title('Эпюра продольных сил')
ax.grid(True, linestyle='--', alpha=0.5)
for i, x in enumerate(x_nodes):
    ax.axvline(x, color='gray', linestyle='--', linewidth=0.5)
    ax.text(x, min(N1, N2, N3) - 20, x_labels[i], ha='center', fontsize=9)

# Подписи значений N
ax.text(L1 / 2, N1 + 15, f'{N1:.0f}', ha='center', fontweight='bold')
ax.text(L1 + L2 / 2, N2 + 15, f'{N2:.0f}', ha='center', fontweight='bold')
ax.text(L1 + L2 + L3 / 2, N3 + 15, f'{N3:.0f}', ha='center', fontweight='bold')

# ---- Эпюра σ (МПа) ----
ax = axes[1]
ax.plot([0, L1], [sigma1, sigma1], 'b-', linewidth=2)
ax.plot([L1, L1 + L2], [sigma2, sigma2], 'b-', linewidth=2)
ax.plot([L1 + L2, L1 + L2 + L3], [sigma3, sigma3], 'b-', linewidth=2)
ax.axhline(0, color='black', linewidth=0.8)
ax.fill_between([0, L1], 0, sigma1, where=(np.array([0, L1]) >= 0), color='blue', alpha=0.2)
ax.fill_between([L1, L1 + L2], 0, sigma2, color='blue', alpha=0.2)
ax.fill_between([L1 + L2, L1 + L2 + L3], 0, sigma3, color='blue', alpha=0.2)

ax.set_ylabel('σ, МПа')
ax.set_title('Эпюра нормальных напряжений')
ax.grid(True, linestyle='--', alpha=0.5)
for i, x in enumerate(x_nodes):
    ax.axvline(x, color='gray', linestyle='--', linewidth=0.5)

ax.text(L1 / 2, sigma1 + 5, f'{sigma1:.1f}', ha='center', fontweight='bold')
ax.text(L1 + L2 / 2, sigma2 + 5, f'{sigma2:.1f}', ha='center', fontweight='bold')
ax.text(L1 + L2 + L3 / 2, sigma3 + 5, f'{sigma3:.1f}', ha='center', fontweight='bold')

# ---- Эпюра λ (мм) ----
ax = axes[2]
# Линейные участки
x1 = np.linspace(0, L1, 20)
lam1 = lambda1_mm + (lambda2_mm - lambda1_mm) * (x1 / L1)
x2 = np.linspace(L1, L1 + L2, 20)
lam2 = lambda2_mm + (lambda3_mm - lambda2_mm) * ((x2 - L1) / L2)
x3 = np.linspace(L1 + L2, L1 + L2 + L3, 20)
lam3 = lambda3_mm + (0 - lambda3_mm) * ((x3 - (L1 + L2)) / L3)

ax.plot(x1, lam1, 'g-', linewidth=2)
ax.plot(x2, lam2, 'g-', linewidth=2)
ax.plot(x3, lam3, 'g-', linewidth=2)

ax.axhline(0, color='black', linewidth=0.8)
ax.set_ylabel('λ, мм')
ax.set_title('Эпюра перемещений')
ax.grid(True, linestyle='--', alpha=0.5)
ax.set_xlabel('x, м')

# Подписи значений λ в узлах
ax.plot(0, lambda1_mm, 'go')
ax.plot(L1, lambda2_mm, 'go')
ax.plot(L1 + L2, lambda3_mm, 'go')
ax.plot(L1 + L2 + L3, 0, 'go')
ax.text(0, lambda1_mm - 0.03, f'{lambda1_mm:.3f}', ha='right', fontweight='bold')
ax.text(L1, lambda2_mm - 0.03, f'{lambda2_mm:.3f}', ha='right', fontweight='bold')
ax.text(L1 + L2, lambda3_mm - 0.03, f'{lambda3_mm:.3f}', ha='right', fontweight='bold')
ax.text(L1 + L2 + L3, 0.02, '0', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('epures.png', dpi=200)
plt.show()

# ===== Вывод в консоль для отчёта =====
print("===== РЕЗУЛЬТАТ =====")
print(f"A (оконч.) = {A_cm2} см²")
print(f"A1 = {A_cm2*2} см², A2 = {A_cm2*1.5} см², A3 = {A_cm2} см²")
print(f"sigma1 = {sigma1:.2f} МПа, sigma2 = {sigma2:.2f} МПа, sigma3 = {sigma3:.2f} МПа")
print(f"lambda max = {abs(lambda1_mm):.3f} мм <= 0.4 мм -> жесткость OK")