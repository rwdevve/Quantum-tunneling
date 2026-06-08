import numpy as np 
import matplotlib.pyplot as plt 
import os
from numba import njit
import numba

# Create directories for saving images
os.makedirs('images', exist_ok=True)
os.makedirs('images/frames', exist_ok=True)
os.makedirs('images/paper_figures', exist_ok=True)

@njit() 
def integral(f, dx, axis=0):
    return np.sum(f * dx, axis=axis)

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

def wavepacket(N_grid, L, a, V0, w, x0, k0, sigma, t_max, save_frames=False):
    
    x = np.linspace(0, L, N_grid + 1)
    dx = x[1] - x[0]

    Psi0 = np.exp(-0.5 * (x[1:-1] - x0)**2 / sigma**2) * np.exp(1j * k0 * x[1:-1])
    norm = integral(np.abs(Psi0)**2, dx)
    Psi0 = Psi0 / np.sqrt(norm)        
    
    # Calculate average energy
    kinetic_energy = 0.5 * k0**2
    print(f"\nWave packet energy: {kinetic_energy:.3f}")
    print(f"Barrier height: {V0:.3f}")
    if kinetic_energy < V0:
        print(f"-> Tunneling regime - Low transmission expected\n")
    else:
        print(f"-> Classical regime - High transmission expected\n")
    
    # Potential
    V_flat = np.array([V0 if a < pos < a + w else 0 for pos in x[1:-1]])
    V = np.diag(V_flat)    
    
    # Kinetic energy
    T = -0.5 * 1/dx**2 * (np.diag(-2 * np.ones(N_grid - 1)) + 
                           np.diag(np.ones(N_grid - 2), 1) + 
                           np.diag(np.ones(N_grid - 2), -1))
    
    H = T + V
    
    # Get eigenvectors and eigenvalues
    psi, E = normalize(H, dx)
    c_n = get_C_n(psi, Psi0, dx, N_grid)
    
    # Time array
    times = np.linspace(0, t_max, 500)
    
    # Pre-compute wavefunctions
    print("Computing wavefunctions...")
    all_Psi = []
    for idx, t in enumerate(times):
        if idx % 100 == 0:
            print(f"Progress: {idx/len(times)*100:.1f}%")
        Psi_t = np.dot(psi.T, c_n * np.exp(-1j * E * t))
        all_Psi.append(Psi_t)
    
    print("Starting visualization and frame capture...\n")
    
    # Create figure with your original aesthetic
    fig = plt.figure(figsize=(12, 8), dpi=150, facecolor='black')
    ax = plt.axes(xlim=(0, L), ylim=(-0.25, 0.35))
    ax.set_facecolor("black")
    
    # Plot potential (once)
    ax.plot(x[1:-1], V_flat, label='$V(x)$', c='orange', linewidth=2)
    ax.fill_between(x[1:-1], 0, V_flat, color="orange", alpha=0.3)
    
    # Create plot elements
    line_real, = ax.plot([], [], color="red", label=r'$Re(\psi)$', lw=2, zorder=5)
    line_imag, = ax.plot([], [], color="aqua", label=r'$Im(\psi)$', lw=2, zorder=5)
    line_norm, = ax.plot([], [], color="green", lw=3, label=r'$|\psi|^2$', zorder=6)
    
    # Text elements
    time_text = ax.text(10, 0.32, "", color="white", fontsize=18)
    prob_left_text = ax.text(10, 0.28, "", color="white", fontsize=14)
    prob_mid_text = ax.text(10, 0.25, "", color="white", fontsize=14)
    prob_right_text = ax.text(10, 0.22, "", color="white", fontsize=14)
    prob_total_text = ax.text(10, -0.22, "", color="white", fontsize=16)
    
    ax.set_title('Gaussian wave packet tunneling through a potential barrier', 
                fontsize=18, color='white')
    ax.set_xlabel('$x$', fontsize=15, color='white')
    ax.legend(fontsize=12, loc='upper right')
    ax.tick_params(colors='white')
    
    plt.tight_layout()
    
    # Store data for paper figures
    probabilities = {'time': [], 'left': [], 'barrier': [], 'right': [], 'total': []}
    
    # Run through time and save frames
    for idx, (t, Psi) in enumerate(zip(times, all_Psi)):
        
        # Calculate probability density
        Psi_norm = np.conj(Psi) * Psi
        total_prob = np.sum(Psi_norm) * dx
        
        # Calculate probabilities in regions
        psi_1_prob = 0.0  # Left of barrier
        psi_2_prob = 0.0  # Inside barrier
        psi_3_prob = 0.0  # Right of barrier
        
        for j, pos in enumerate(x[1:-1]):
            prob = Psi_norm[j] * dx
            if pos < a:
                psi_1_prob += prob
            elif pos < a + w:
                psi_2_prob += prob
            else:
                psi_3_prob += prob
        
        # Scale wavefunction for visibility
        max_psi = max(np.max(np.abs(np.real(Psi))), np.max(np.abs(np.imag(Psi))))
        scale_factor = 0.25 / max_psi if max_psi > 0 else 1
        
        # Scale probability density
        max_norm = np.max(Psi_norm)
        norm_scaled = Psi_norm / max_norm * 0.15 if max_norm > 0 else Psi_norm
        
        # Update plots
        line_real.set_data(x[1:-1], np.real(Psi) * scale_factor)
        line_imag.set_data(x[1:-1], np.imag(Psi) * scale_factor)
        line_norm.set_data(x[1:-1], norm_scaled)
        
        # Update text
        time_text.set_text(f"Time: {t:.1f}")
        prob_left_text.set_text(f"Left: {psi_1_prob:.3f}")
        prob_mid_text.set_text(f"Barrier: {psi_2_prob:.3f}")
        prob_right_text.set_text(f"Right: {psi_3_prob:.3f}")
        prob_total_text.set_text(f"Total: {total_prob:.4f}")
        
        # Store data for paper
        probabilities['time'].append(t)
        probabilities['left'].append(psi_1_prob)
        probabilities['barrier'].append(psi_2_prob)
        probabilities['right'].append(psi_3_prob)
        probabilities['total'].append(total_prob)
        
        # Save specific frames for paper
        if save_frames:
            # Save every 50th frame for animation sequence
            if idx % 50 == 0:
                plt.savefig(f'images/frames/frame_{idx:04d}_t_{int(t)}.png', 
                           dpi=150, facecolor='black', bbox_inches='tight')
                if idx % 200 == 0:
                    print(f"Saved frame at t={t:.1f}")
        
        # Display (comment out if you just want to save frames)
        plt.pause(0.01)
    
    # Close the display figure
    plt.close()
    
    # ============================================================
    # GENERATE PAPER FIGURES FROM THE DATA
    # ============================================================
    print("\nGenerating paper figures from simulation data...")
    
    # Figure 1: Initial wave packet
    print("   Creating Figure 1: Initial wave packet...")
    fig1 = plt.figure(figsize=(12, 8), dpi=300, facecolor='black')
    ax1 = plt.axes(xlim=(0, L), ylim=(-0.25, 0.35))
    ax1.set_facecolor("black")
    
    Psi_initial = all_Psi[0]
    Psi_norm_initial = np.abs(Psi_initial)**2
    max_norm_initial = np.max(Psi_norm_initial)
    norm_scaled_initial = Psi_norm_initial / max_norm_initial * 0.15
    
    ax1.plot(x[1:-1], V_flat, label='$V(x)$', c='orange', linewidth=2)
    ax1.fill_between(x[1:-1], 0, V_flat, color="orange", alpha=0.3)
    ax1.plot(x[1:-1], np.real(Psi_initial) * scale_factor, color="red", label=r'$Re(\psi)$', lw=2)
    ax1.plot(x[1:-1], np.imag(Psi_initial) * scale_factor, color="aqua", label=r'$Im(\psi)$', lw=2)
    ax1.plot(x[1:-1], norm_scaled_initial, color="green", lw=3, label=r'$|\psi|^2$')
    
    ax1.set_title('Initial Gaussian Wave Packet', fontsize=18, color='white')
    ax1.set_xlabel('$x$', fontsize=15, color='white')
    ax1.legend(fontsize=12, loc='upper right')
    ax1.tick_params(colors='white')
    ax1.text(10, 0.32, f"Time: 0.0", color="white", fontsize=14)
    ax1.text(10, 0.28, f"Energy: {kinetic_energy:.3f} (E/V0 = {kinetic_energy/V0:.2f})", color="white", fontsize=12)
    
    plt.tight_layout()
    plt.savefig('images/paper_figures/figure1_initial.png', dpi=300, bbox_inches='tight', facecolor='black')
    plt.close()
    
    # Figure 2: Key moments (4-panel)
    print("   Creating Figure 2: Key moments of tunneling...")
    key_times = [150, 300, 450, 600]
    key_titles = ['Approaching Barrier', 'Hitting Barrier', 'Tunneling Through', 'Post-Tunneling']
    
    fig2, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor='black')
    
    for idx, (kt, title) in enumerate(zip(key_times, key_titles)):
        # Find closest time index
        time_idx = np.argmin(np.abs(times - kt))
        Psi_k = all_Psi[time_idx]
        Psi_norm_k = np.abs(Psi_k)**2
        max_norm_k = np.max(Psi_norm_k)
        norm_scaled_k = Psi_norm_k / max_norm_k * 0.15
        
        ax = axes[idx//2, idx%2]
        ax.set_facecolor('black')
        ax.plot(x[1:-1], V_flat, c='orange', linewidth=2)
        ax.fill_between(x[1:-1], 0, V_flat, color="orange", alpha=0.2)
        ax.plot(x[1:-1], np.real(Psi_k) * scale_factor, color="red", lw=1.5)
        ax.plot(x[1:-1], np.imag(Psi_k) * scale_factor, color="aqua", lw=1.5)
        ax.plot(x[1:-1], norm_scaled_k, color="green", lw=2)
        
        ax.set_title(f'{title} (t={kt:.0f})', fontsize=14, color='white')
        ax.set_xlabel('$x$', fontsize=12, color='white')
        ax.set_ylim(-0.25, 0.35)
        ax.tick_params(colors='white')
        ax.grid(True, alpha=0.2)
    
    plt.suptitle('Wave Packet Evolution Through Potential Barrier', fontsize=18, color='white', y=0.98)
    plt.tight_layout()
    plt.savefig('images/paper_figures/figure2_key_moments.png', dpi=300, bbox_inches='tight', facecolor='black')
    plt.close()
    
    # Figure 3: Probability dynamics
    print("   Creating Figure 3: Probability dynamics...")
    fig3, ax = plt.subplots(figsize=(10, 6), facecolor='black')
    ax.set_facecolor('black')
    
    ax.plot(probabilities['time'], probabilities['left'], 'b-', label='Left (Reflected)', linewidth=2)
    ax.plot(probabilities['time'], probabilities['right'], 'r-', label='Right (Transmitted)', linewidth=2)
    ax.plot(probabilities['time'], probabilities['barrier'], 'g--', label='Inside Barrier', linewidth=2, alpha=0.7)
    ax.plot(probabilities['time'], probabilities['total'], 'y-', label='Total', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('Time', fontsize=14, color='white')
    ax.set_ylabel('Probability', fontsize=14, color='white')
    ax.set_title('Probability Dynamics During Tunneling', fontsize=16, color='white')
    ax.legend(fontsize=12, loc='upper right')
    ax.tick_params(colors='white')
    ax.grid(True, alpha=0.2)
    ax.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    plt.savefig('images/paper_figures/figure3_probability_dynamics.png', dpi=300, bbox_inches='tight', facecolor='black')
    plt.close()
    
    # Figure 4: Final state
    print("   Creating Figure 4: Final state...")
    fig4, ax = plt.subplots(figsize=(12, 6), facecolor='black')
    ax.set_facecolor('black')
    
    Psi_final = all_Psi[-1]
    Psi_norm_final = np.abs(Psi_final)**2
    max_norm_final = np.max(Psi_norm_final)
    norm_scaled_final = Psi_norm_final / max_norm_final * 0.15
    
    ax.plot(x[1:-1], V_flat, c='orange', linewidth=2, label='V(x)')
    ax.fill_between(x[1:-1], 0, V_flat, color="orange", alpha=0.2)
    ax.plot(x[1:-1], norm_scaled_final, color="green", lw=3, label=r'$|\psi|^2$')
    
    # Highlight reflected and transmitted regions
    ax.axvspan(0, a, alpha=0.2, color='blue', label='Reflected region')
    ax.axvspan(a+w, L, alpha=0.2, color='red', label='Transmitted region')
    
    final_left = probabilities['left'][-1]
    final_right = probabilities['right'][-1]
    
    ax.text(0.6, 0.25, f'Reflection: {final_left:.3f}\nTransmission: {final_right:.3f}', 
           transform=ax.transAxes, fontsize=14, color='white',
           bbox=dict(boxstyle='round', facecolor='black', alpha=0.8))
    
    ax.set_title(f'Final State (t={times[-1]:.0f})', fontsize=16, color='white')
    ax.set_xlabel('$x$', fontsize=14, color='white')
    ax.set_ylabel('Probability Density', fontsize=14, color='white')
    ax.legend(fontsize=12, loc='upper right')
    ax.tick_params(colors='white')
    
    plt.tight_layout()
    plt.savefig('images/paper_figures/figure4_final_state.png', dpi=300, bbox_inches='tight', facecolor='black')
    plt.close()
    
    # Save results to text file (using ASCII characters only)
    with open('images/paper_figures/simulation_results.txt', 'w', encoding='utf-8') as f:
        f.write("QUANTUM TUNNELING SIMULATION RESULTS\n")
        f.write("="*50 + "\n\n")
        f.write(f"Parameters:\n")
        f.write(f"  Barrier height (V0): {V0}\n")
        f.write(f"  Barrier width (w): {w}\n")
        f.write(f"  Wave packet energy (E): {kinetic_energy:.4f}\n")
        f.write(f"  Energy ratio (E/V0): {kinetic_energy/V0:.4f}\n")
        f.write(f"  Regime: {'Tunneling' if kinetic_energy < V0 else 'Classical'}\n\n")
        f.write(f"Results:\n")
        f.write(f"  Reflection coefficient (R): {final_left:.4f} ({final_left*100:.1f}%%)\n")
        f.write(f"  Transmission coefficient (T): {final_right:.4f} ({final_right*100:.1f}%%)\n")
        f.write(f"  R + T: {final_left + final_right:.4f}\n")
    
    print("\n" + "="*60)
    print("RESULTS FOR YOUR PAPER:")
    print("="*60)
    print(f"Reflection: {final_left:.3f} ({final_left*100:.1f}%)")
    print(f"Transmission: {final_right:.3f} ({final_right*100:.1f}%)")
    print(f"Total probability conserved: {abs(probabilities['total'][-1] - 1.0) < 0.01}")
    print("\nFigures saved to 'images/paper_figures/':")
    print("  * figure1_initial.png")
    print("  * figure2_key_moments.png")
    print("  * figure3_probability_dynamics.png")
    print("  * figure4_final_state.png")
    print("  * simulation_results.txt")
    print("\nIndividual frames saved to 'images/frames/'")
    print("="*60)
    
    return probabilities

# Run simulation with your aesthetic
if __name__ == "__main__":
    # Set save_frames=True to save individual frames
    data = wavepacket(
        N_grid=500, L=600, a=300, V0=0.15, w=25,
        x0=100, k0=0.45, sigma=15, t_max=800,
        save_frames=True  # Set to True to save frames
    )