# ===================== IMPORT DES BIBLIOTHÈQUES =====================
import numpy as np
import matplotlib.pyplot as plt

# ===================== FONCTION NRTL =====================
def nrtl_binary(x1, T, a12, a21, alpha):
    """
    Calcul des coefficients d'activité avec le modèle NRTL pour un mélange binaire.

    Le modèle NRTL (Non-Random Two Liquid) permet de tenir compte
    des interactions non idéales entre deux constituants liquides.

    Paramètres
    ----------
    x1 : float ou array
        Fraction molaire du constituant 1 (ici : éthanol)
    T : float
        Température absolue en Kelvin
    a12, a21 : float
        Paramètres énergétiques d’interaction (en K ou J/mol selon convention)
    alpha : float
        Paramètre de non-randomness (0.2–0.47 en pratique)

    Retour
    ------
    gamma1, gamma2 : float ou array
        Coefficients d’activité des constituants 1 et 2
    """

    # Fraction molaire du constituant 2
    x2 = 1 - x1

    # Paramètres réduits tau_ij = a_ij / T
    tau12 = a12 / T
    tau21 = a21 / T

    # Paramètres G_ij = exp(-alpha * tau_ij)
    G12 = np.exp(-alpha * tau12)
    G21 = np.exp(-alpha * tau21)

    # ----------------- Calcul du ln(gamma1) -----------------
    # Formule standard NRTL pour un mélange binaire
    ln_gamma1 = x2**2 * (
        tau21 * (G21 / (x1 + x2 * G21))**2 +
        tau12 * G12 / (x2 + x1 * G12)**2
    )

    # ----------------- Calcul du ln(gamma2) -----------------
    ln_gamma2 = x1**2 * (
        tau12 * (G12 / (x2 + x1 * G12))**2 +
        tau21 * G21 / (x1 + x2 * G21)**2
    )

    # Passage du logarithme au coefficient d'activité
    gamma1 = np.exp(ln_gamma1)
    gamma2 = np.exp(ln_gamma2)

    return gamma1, gamma2


# ===================== DONNÉES DU SYSTÈME =====================
T = 298.15       # Température en Kelvin (25 °C)
a12 = -0.8009    # Paramètre énergétique 1 → 2
a21 = 1239.5     # Paramètre énergétique 2 → 1
alpha = 0.3      # Paramètre de non-randomness

# Domaine de variation de la fraction molaire d’éthanol
x1_range = np.linspace(0.001, 0.999, 100)

# Calcul des coefficients d’activité
gamma1_vals, gamma2_vals = nrtl_binary(x1_range, T, a12, a21, alpha)


# ===================== AFFICHAGE NUMÉRIQUE =====================
print("Résultats NRTL pour Éthanol (1) - Eau (2) à T = 25 °C")
print("=" * 60)
print(f"{'x_ethanol':<12} {'gamma_ethanol':<18} {'gamma_eau':<18}")
print("-" * 60)

# Affichage de quelques points représentatifs
for i in [0, 24, 49, 74, 99]:
    print(f"{x1_range[i]:<12.3f} {gamma1_vals[i]:<18.4f} {gamma2_vals[i]:<18.4f}")


# ===================== DILUTION INFINIE =====================
# Coefficient d’activité de l’éthanol à dilution infinie dans l’eau
gamma1_inf = nrtl_binary(0.001, T, a12, a21, alpha)[0]

# Coefficient d’activité de l’eau à dilution infinie dans l’éthanol
gamma2_inf = nrtl_binary(0.999, T, a12, a21, alpha)[1]

print("\nCoefficients à dilution infinie :")
print(f"gamma1^inf (éthanol dans eau) = {gamma1_inf:.4f}")
print(f"gamma2^inf (eau dans éthanol) = {gamma2_inf:.4f}")


# ===================== GRAPHIQUE =====================
plt.figure(figsize=(10, 6))

# Courbes des coefficients d’activité
plt.plot(x1_range, gamma1_vals, 'b-', linewidth=2, label='γ éthanol')
plt.plot(x1_range, gamma2_vals, 'r-', linewidth=2, label='γ eau')

# Ligne de référence γ = 1 (solution idéale)
plt.axhline(y=1, linestyle='--', alpha=0.4, color='gray')

# Titres et axes
plt.xlabel("Fraction molaire d'éthanol, x₁", fontsize=12)
plt.ylabel("Coefficient d'activité γ", fontsize=12)
plt.title(
    "Coefficients d'activité – Système Éthanol / Eau (NRTL, 25 °C)",
    fontsize=13, fontweight='bold'
)

plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
plt.ylim(0, max(max(gamma1_vals), max(gamma2_vals)) * 1.1)

plt.tight_layout()
plt.savefig("nrtl_ethanol_eau.png", dpi=300, bbox_inches='tight')
plt.show()