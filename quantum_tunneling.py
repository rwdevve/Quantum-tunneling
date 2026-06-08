import numpy as np 
import matplotlib.pyplot as plt 
from matplotlib.animation import FuncAnimation
import os
from numba import njit
import numba

@njit() 
def integral(f, dx, axis=0):
    return np.sum(f * dx, axis=axis)

os.makedirs('images', exist_ok=True)

@njit() 
def normalize(H, dx):
    E, psi = np.linalg.eigh(H)
    psi = psi.T
    norm = integral(np.abs(psi)**2, dx)
    psi = psi / np.sqrt(norm)
    return psi, E

@njit()
def get_C_n(psi, Psi0, dx, N_grid):
    c_n = np.zeros(len(psi[0]), dtype=numba.complex64)
    for j in range(N_grid - 1):
        c_n[j] = integral(np.conj(psi[j]) * Psi0, dx)
    return c_n

def wavepacket(N_grid, L, a, V0, w, x0, k0, sigma, t_max):
    
    x = np.linspace(0, L, N_grid + 1)
    dx = x[1] - x[0]

    # Initial wave packet
    Psi0 = np.exp(-0.5 * (x[1:-1] - x0)**2 / sigma**2) * np.exp(1j * k0 * x[1:-1])
    norm = integral(np.abs(Psi0)**2, dx)
    Psi0 = Psi0 / np.sqrt(norm)        
    
    # Calculate average energy of wave packet
    kinetic_energy = 0.5 * k0**2  # In atomic units
    print(f"\nWave packet average kinetic energy: {kinetic_energy:.3f}")
    print(f"Barrier height: {V0:.3f}")
    if kinetic_energy < V0:
        print(f"→ CLASSICAL FORBIDDEN (tunneling regime) - Expect low transmission")
    else:
        print(f"→ CLASSICAL ALLOWED (above barrier) - Expect high transmission")
    print(f"Transmission probability should be small for tunneling\n")
    
    # Potential
    V_flat = np.array([V0 if a < pos < a + w else 0 for pos in x[1:-1]])
    V = np.diag(V_flat)    
    
    # Kinetic energy (finite difference)
    T = -0.5 * 1/dx**2 * (np.diag(-2 * np.ones(N_grid - 1)) + 
                           np.diag(np.ones(N_grid - 2), 1) + 
                           np.diag(np.ones(N_grid - 2), -1))
    
    H = T + V
    
    # Get eigenvectors and eigenvalues
    psi, E = normalize(H, dx)
    c_n = get_C_n(psi, Psi0, dx, N_grid)
    
    # Time array
    times = np.linspace(0, t_max, 400)  # 400 frames for smoother animation
    
    # Pre-compute wavefunctions at all times
    print("Pre-computing wavefunctions...")
    all_Psi = []
    for idx, t in enumerate(times):
        if idx % 80 == 0:
            print(f"Progress: {idx/len(times)*100:.1f}%")
        Psi_t = np.dot(psi.T, c_n * np.exp(-1j * E * t))
        all_Psi.append(Psi_t)
    
    print("Animation ready!\n")
    
    # Setup the plot
    fig, ax = plt.subplots(figsize=(14, 8), facecolor='black')
    ax.set_xlim(0, L)
    ax.set_ylim(-0.5, 0.8)
    ax.set_facecolor("black")
    
    # Plot potential (scaled for visibility)
    V_scaled = V_flat / np.max(V_flat) * 0.4 if np.max(V_flat) > 0 else V_flat
    ax.plot(x[1:-1], V_scaled, label=f'Potential Barrier (height={V0})', c='orange', linewidth=2.5)
    ax.fill_between(x[1:-1], 0, V_scaled, color="orange", alpha=0.3)
    
    # Add barrier region highlight
    ax.axvspan(a, a+w, alpha=0.3, color='red', label='Barrier region')
    
    # Add energy level line
    kinetic_energy_scaled = kinetic_energy * 0.4  # Scale for visualization
    ax.axhline(y=kinetic_energy_scaled, xmin=0, xmax=1, color='yellow', 
               linestyle='--', alpha=0.7, label=f'Wave packet energy (E={kinetic_energy:.3f})')
    
    # Create line objects for updating
    line_real, = ax.plot([], [], color="red", label=r'$Re(\psi)$', lw=1.5, zorder=5)
    line_imag, = ax.plot([], [], color="cyan", label=r'$Im(\psi)$', lw=1.5, zorder=5)
    line_norm, = ax.plot([], [], color="lime", label=r'$|\psi|^2$', lw=2.5, zorder=6)
    
    # Text objects for probabilities
    time_text = ax.text(0.02, 0.95, "", color="white", fontsize=14, 
                       transform=ax.transAxes, verticalalignment='top')
    prob_left_text = ax.text(0.02, 0.88, "", color="white", fontsize=13, 
                            transform=ax.transAxes, verticalalignment='top')
    prob_mid_text = ax.text(0.02, 0.81, "", color="white", fontsize=13, 
                           transform=ax.transAxes, verticalalignment='top')
    prob_right_text = ax.text(0.02, 0.74, "", color="white", fontsize=13, 
                             transform=ax.transAxes, verticalalignment='top')
    prob_total_text = ax.text(0.02, 0.65, "", color="yellow", fontsize=13, 
                             transform=ax.transAxes, verticalalignment='top', fontweight='bold')
    
    # Add explanation text
    ax.text(0.98, 0.95, "Tunneling Regime\n(E < V₀)", color="white", fontsize=11,
           transform=ax.transAxes, verticalalignment='top', horizontalalignment='right',
           bbox=dict(boxstyle="round", facecolor='black', alpha=0.7))
    
    ax.legend(fontsize=11, loc='upper right')
    ax.set_xlabel('Position $x$', fontsize=14, color='white')
    ax.set_ylabel('Wavefunction $\psi(x)$', fontsize=14, color='white')
    ax.tick_params(colors='white')
    ax.set_title('Quantum Tunneling: Wave Packet Below Barrier Height (Low Transmission Expected)', 
                fontsize=14, color='white', fontweight='bold')
    ax.grid(True, alpha=0.2, color='white')
    
    total_prob_history = []
    transmission_history = []
    
    def init():
        line_real.set_data([], [])
        line_imag.set_data([], [])
        line_norm.set_data([], [])
        time_text.set_text("")
        prob_left_text.set_text("")
        prob_mid_text.set_text("")
        prob_right_text.set_text("")
        prob_total_text.set_text("")
        return line_real, line_imag, line_norm, time_text, prob_left_text, prob_mid_text, prob_right_text, prob_total_text
    
    def update(frame):
        t = times[frame]
        Psi = all_Psi[frame]
        
        # Probability density (NOT re-normalized)
        Psi_norm = np.abs(Psi)**2
        
        # Calculate total probability (should be ~1.0 throughout)
        total_prob = np.sum(Psi_norm) * dx
        
        # Calculate probabilities in regions
        psi_1_prob = 0.0  # Left of barrier (reflected)
        psi_2_prob = 0.0  # Inside barrier
        psi_3_prob = 0.0  # Right of barrier (transmitted)
        
        for j, pos in enumerate(x[1:-1]):
            prob = Psi_norm[j] * dx
            if pos < a:
                psi_1_prob += prob
            elif pos < a + w:
                psi_2_prob += prob
            else:
                psi_3_prob += prob
        
        # Store history
        total_prob_history.append(total_prob)
        transmission_history.append(psi_3_prob)
        
        # Scale wavefunction for better visibility
        max_psi = max(np.max(np.abs(np.real(Psi))), np.max(np.abs(np.imag(Psi))))
        scale_factor = 0.4 / max_psi if max_psi > 0 else 1
        
        # Scale probability density for visibility
        max_norm = np.max(Psi_norm)
        norm_scaled = Psi_norm / max_norm * 0.3 if max_norm > 0 else Psi_norm
        
        # Update plots
        line_real.set_data(x[1:-1], np.real(Psi) * scale_factor)
        line_imag.set_data(x[1:-1], np.imag(Psi) * scale_factor)
        line_norm.set_data(x[1:-1], norm_scaled)
        
        # Update text
        time_text.set_text(f"Time: {t:.1f}")
        prob_left_text.set_text(f"Reflected Probability (left): {psi_1_prob:.4f} ({psi_1_prob*100:.1f}%)")
        prob_mid_text.set_text(f"Probability in Barrier: {psi_2_prob:.4f} ({psi_2_prob*100:.1f}%)")
        prob_right_text.set_text(f"Transmitted Probability (right): {psi_3_prob:.4f} ({psi_3_prob*100:.1f}%)")
        
        
        # Print occasional updates
        if frame % 80 == 0 and frame > 0:
            print(f"t={t:.1f}: Reflected={psi_1_prob:.4f} ({psi_1_prob*100:.1f}%), "
                  f"Transmitted={psi_3_prob:.4f} ({psi_3_prob*100:.1f}%)")
        
        return line_real, line_imag, line_norm, time_text, prob_left_text, prob_mid_text, prob_right_text, prob_total_text
    
    # Create animation
    anim = FuncAnimation(fig, update, frames=len(times), init_func=init, 
                        blit=True, interval=50, repeat=False)
    
    plt.tight_layout()
    plt.show()
    
    # Print final results
    final_reflection = prob_left_text.get_text().split("(")[1].split("%")[0] if frame > 0 else "0"
    final_transmission = prob_right_text.get_text().split("(")[1].split("%")[0] if frame > 0 else "0"
    
    print("\n" + "="*60)
    print("SIMULATION RESULTS:")
    print(f"Barrier height: {V0}")
    print(f"Wave packet energy: {0.5*k0**2:.4f}")
    print(f"Energy ratio (E/V₀): {(0.5*k0**2)/V0:.3f}")
    if 0.5*k0**2 < V0:
        print("→ Tunneling regime (E < V₀) - Expect reflection > transmission")
    print(f"\nFinal reflected probability: ~{psi_1_prob:.4f} ({psi_1_prob*100:.1f}%)")
    print(f"Final transmitted probability: ~{psi_3_prob:.4f} ({psi_3_prob*100:.1f}%)")
    print(f"Total probability conserved: {abs(total_prob_history[-1] - 1.0) < 0.01}")
    
    # Check if physics is correct
    if 0.5*k0**2 < V0 and psi_3_prob > 0.5:
        print("\n⚠ WARNING: Transmission seems too high for tunneling regime!")
        print("  Consider increasing barrier height or decreasing k0")
    elif 0.5*k0**2 < V0 and psi_3_prob < 0.3:
        print("\n✓ Physics looks correct: Low transmission for tunneling regime")
    print("="*60)
    
    return anim

# PARAMETERS FOR PROPER TUNNELING (LOW TRANSMISSION)

# Option 1: Lower energy (strong tunneling suppression)
print("\n" + "="*60)
print("RUNNING TUNNELING SIMULATION - LOW TRANSMISSION EXPECTED")
print("="*60)
anim = wavepacket(N_grid=500, L=600, a=300, V0=0.15, w=25, 
                  x0=100, k0=0.45, sigma=15, t_max=800)
# E = 0.5 * 0.45^2 = 0.101, V0=0.15 → E/V0 = 0.67 (tunneling regime)

# Option 2: Even lower transmission (uncomment to try)
# anim = wavepacket(N_grid=500, L=600, a=300, V0=0.20, w=25, 
#                   x0=100, k0=0.40, sigma=15, t_max=800)
# E = 0.08, V0=0.20 → E/V0 = 0.4 (very low transmission expected)