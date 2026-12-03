import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Configuración estética (fondo blanco y tonos pastel)
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = '#FFF9FB'
plt.rcParams['axes.edgecolor'] = '#D8B4C2'
plt.rcParams['grid.color'] = '#F2DCE4'

# 1. DEFINICIÓN DE LA SEÑAL DE ENTRADA (MENSAJE) Y PORTADORA
fs = 5000          # Frecuencia de muestreo (Hz)
T = 1.0            # Duración total (s)
t = np.linspace(0, T, int(fs * T), endpoint=False)

fm = 5             # Frecuencia del mensaje (5 Hz)
Am = 1.0           # Amplitud del mensaje
mensaje = Am * np.cos(2 * np.pi * fm * t)

fc = 100           # Frecuencia de la portadora (100 Hz)
Ac = 1.0           # Amplitud de la portadora
portadora = Ac * np.cos(2 * np.pi * fc * t)

# Gráfica 1: Señal de entrada
plt.figure(figsize=(10, 4))
plt.plot(t[:2000], mensaje[:2000], color='#E07A9F', linewidth=2, label='Señal de mensaje m(t) - 5 Hz')
plt.title('Señal de Entrada (Mensaje) en el Dominio del Tiempo', fontsize=13, fontweight='bold')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')
plt.grid(True, linestyle='--')
plt.legend()
plt.tight_layout()
plt.savefig('1_senal_entrada.png', dpi=300)
plt.show()

# 2. IMPLEMENTACIÓN DE LA MODULACIÓN EN AMPLITUD (AM)
mu = 0.7  # Índice de modulación (70%)
senal_am = (1 + mu * mensaje) * portadora

def calcular_espectro(senal, fs):
    N = len(senal)
    fft_vals = np.fft.fft(senal)
    freqs = np.fft.fftfreq(N, 1 / fs)
    mitad = N // 2
    magnitud = (2.0 / N) * np.abs(fft_vals[:mitad])
    return freqs[:mitad], magnitud

freqs, espectro_am = calcular_espectro(senal_am, fs)

# 3. VISUALIZACIÓN DE LA SEÑAL MODULADA (TIEMPO Y FRECUENCIA)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

ax1.plot(t[:2000], senal_am[:2000], color='#B565A7', linewidth=1.2, label='Señal AM modulada (μ = 0.7)')
ax1.plot(t[:2000], 1 + mu * mensaje[:2000], '--', color='#E07A9F', linewidth=1.5, label='Envolvente superior')
ax1.plot(t[:2000], -(1 + mu * mensaje[:2000]), '--', color='#E07A9F', linewidth=1.5)
ax1.set_title('Señal Modulada AM en el Dominio del Tiempo', fontsize=12, fontweight='bold')
ax1.set_xlabel('Tiempo (s)')
ax1.set_ylabel('Amplitud')
ax1.grid(True, linestyle='--')
ax1.legend()

ax2.plot(freqs, espectro_am, color='#7F95D1', linewidth=1.8)
ax2.set_xlim(60, 140)
ax2.set_title('Espectro de Frecuencia de la Señal AM (FFT)', fontsize=12, fontweight='bold')
ax2.set_xlabel('Frecuencia (Hz)')
ax2.set_ylabel('Magnitud')
ax2.grid(True, linestyle='--')
ax2.annotate('Portadora (100 Hz)', xy=(100, 1.0), xytext=(105, 0.9),
             arrowprops=dict(arrowstyle='->', color='#555'))
ax2.annotate('LSB (95 Hz)', xy=(95, 0.35), xytext=(75, 0.45),
             arrowprops=dict(arrowstyle='->', color='#555'))
ax2.annotate('USB (105 Hz)', xy=(105, 0.35), xytext=(112, 0.45),
             arrowprops=dict(arrowstyle='->', color='#555'))

plt.tight_layout()
plt.savefig('2_senal_am_tiempo_frecuencia.png', dpi=300)
plt.show()

# 4. ANÁLISIS DE RUIDO, DISTORSIÓN Y ATENUACIÓN
np.random.seed(42)

# Escenario A: Ruido blanco gaussiano (AWGN)
ruido = np.random.normal(0, 0.35, len(t))
senal_con_ruido = senal_am + ruido

# Escenario B: Distorsión por sobremodulación (mu > 1)
mu_distorsion = 1.5
senal_distorsionada = (1 + mu_distorsion * mensaje) * portadora

# Escenario C: Atenuación en el canal (30% amplitud)
factor_atenuacion = 0.3
senal_atenuada = factor_atenuacion * senal_am

fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

axs[0].plot(t[:2000], senal_con_ruido[:2000], color='#E8998D', linewidth=1.0, label='AM + Ruido Gaussiano (σ = 0.35)')
axs[0].set_title('Escenario 1: Impacto del Ruido (AWGN) en la Señal AM', fontsize=11, fontweight='bold')
axs[0].set_ylabel('Amplitud')
axs[0].grid(True, linestyle='--')
axs[0].legend()

axs[1].plot(t[:2000], senal_distorsionada[:2000], color='#C06C84', linewidth=1.2, label='Sobremodulación (μ = 1.5)')
axs[1].set_title('Escenario 2: Distorsión por Sobremodulación (Inversión de Fase)', fontsize=11, fontweight='bold')
axs[1].set_ylabel('Amplitud')
axs[1].grid(True, linestyle='--')
axs[1].legend()

axs[2].plot(t[:2000], senal_am[:2000], color='#D8B4C2', linewidth=1.0, alpha=0.6, label='Señal AM original')
axs[2].plot(t[:2000], senal_atenuada[:2000], color='#6C5B7B', linewidth=1.4, label='Señal atenuada (30% amplitud)')
axs[2].set_title('Escenario 3: Atenuación de la Señal en el Canal', fontsize=11, fontweight='bold')
axs[2].set_xlabel('Tiempo (s)')
axs[2].set_ylabel('Amplitud')
axs[2].grid(True, linestyle='--')
axs[2].legend()

plt.tight_layout()
plt.savefig('3_escenarios_ruido_distorsion_atenuacion.png', dpi=300)
plt.show()

# 5. ANIMACIÓN DINÁMICA DE LA SEÑAL AM (EXPORTADA COMO GIF)
fs_anim = 2000
T_anim = 0.4
t_anim = np.linspace(0, T_anim, int(fs_anim * T_anim), endpoint=False)
fc_anim = 60

fig_anim, (ax_m, ax_a, ax_r) = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
fig_anim.subplots_adjust(hspace=0.45)

linea_msg, = ax_m.plot([], [], color='#E07A9F', linewidth=2, label='Mensaje m(t) - 5 Hz')
linea_am,  = ax_a.plot([], [], color='#B565A7', linewidth=1.3, label='Señal AM modulada (μ = 0.7)')
linea_env, = ax_a.plot([], [], '--', color='#E07A9F', linewidth=1.2, label='Envolvente')
linea_rui, = ax_r.plot([], [], color='#7F95D1', linewidth=1.1, label='AM con Ruido (AWGN)')

ax_m.set_title('1. Señal de Entrada (Mensaje)', fontsize=11, fontweight='bold')
ax_m.set_ylim(-1.3, 1.3)
ax_m.set_ylabel('Amplitud')
ax_m.grid(True, linestyle='--')
ax_m.legend(loc='upper right')

ax_a.set_title('2. Señal Modulada en Amplitud (AM)', fontsize=11, fontweight='bold')
ax_a.set_ylim(-2.0, 2.0)
ax_a.set_ylabel('Amplitud')
ax_a.grid(True, linestyle='--')
ax_a.legend(loc='upper right')

ax_r.set_title('3. Señal AM con Ruido en el Canal', fontsize=11, fontweight='bold')
ax_r.set_ylim(-2.5, 2.5)
ax_r.set_xlabel('Tiempo (s)')
ax_r.set_ylabel('Amplitud')
ax_r.grid(True, linestyle='--')
ax_r.legend(loc='upper right')
ax_r.set_xlim(0, T_anim)

def actualizar(frame):
    desfase = frame * 0.015
    msg = np.cos(2 * np.pi * fm * (t_anim + desfase))
    port = np.cos(2 * np.pi * fc_anim * (t_anim + desfase))
    am = (1 + mu * msg) * port
    am_ruido = am + np.random.normal(0, 0.25, len(t_anim))

    linea_msg.set_data(t_anim, msg)
    linea_am.set_data(t_anim, am)
    linea_env.set_data(t_anim, 1 + mu * msg)
    linea_rui.set_data(t_anim, am_ruido)
    return linea_msg, linea_am, linea_env, linea_rui

ani = FuncAnimation(fig_anim, actualizar, frames=60, interval=50, blit=True)
ani.save('animacion_am.gif', writer='pillow', fps=20)
plt.close(fig_anim)
print("Simulación completada: gráficas PNG y animacion_am.gif generados con éxito.")
