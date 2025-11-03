import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Parameter
T_inf = 20.0       # suhu luar (°C)
U = 100.0          # W/°C
m = 60.0           # kg
cp = 1005.0        # J/kg.K
tau = m * cp / U   # waktu karakteristik

# Fungsi input daya
def P_step(t):
    return 1500.0 if t >= 0 else 0.0

def P_sine(t):
    return 1500 + 300 * np.sin(0.1 * t)

# ODE: dT/dt = (T_inf + P(t)/U - T) / tau
def room_heating(t, T, P_func):
    P = P_func(t)
    dTdt = (T_inf + P / U - T[0]) / tau
    return [dTdt]

# Simulasi Step
t_span = (0, 3600)  # 1 jam
t_eval = np.linspace(0, 3600, 361)

sol_step = solve_ivp(room_heating, t_span, [20], t_eval=t_eval, args=(P_step,))
sol_sine = solve_ivp(room_heating, t_span, [20], t_eval=t_eval, args=(P_sine,))

# Plot
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(sol_step.t / 60, sol_step.y[0], 'b-', linewidth=2)
plt.title('Respons Step (P = 1500 W)')
plt.xlabel('Waktu (menit)')
plt.ylabel('Suhu Ruangan (°C)')
plt.grid(True)
plt.axhline(y=35, color='r', linestyle='--', label='T_steady = 35°C')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(sol_sine.t / 60, sol_sine.y[0], 'g-', linewidth=2)
plt.title('Respons Sinusoidal (P = 1500 + 300 sin(0.1t))')
plt.xlabel('Waktu (menit)')
plt.ylabel('Suhu Ruangan (°C)')
plt.grid(True)

plt.tight_layout()
plt.show()