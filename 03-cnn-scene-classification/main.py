"""
main.py

Entry point semplice per lanciare il pre-training su AID.

Questo file è un wrapper minimale che chiama la funzione pretrain()
modulo pretrain.py. È utile per test rapidi o per lanciare il
pre-training in modo standalone.

Uso:
    python main.py

Alternativa: usare direttamente python pretrain.py
"""

# Import della funzione di pre-training
from pretrain import pretrain


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------
if __name__ == "__main__":
    # Esegue la fase di pre-training su AID
    pretrain()
