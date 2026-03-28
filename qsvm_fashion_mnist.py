import numpy as np
import pennylane as qml
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import time

def main():
    print("1. Loading Fashion-MNIST dataset...")
    # Fetch Fashion-MNIST from openml
    # This may take a moment on the first run as it downloads the dataset
    fashion_mnist = fetch_openml('Fashion-MNIST', version=1, cache=True, as_frame=False, parser='liac-arff')
    X, y = fashion_mnist.data, fashion_mnist.target
    
    print("2. Taking a subset of all classes...")
    X_binary = X
    y_binary = y.astype(int)
    
    # To run in a reasonable time on a classical simulator, take a small subset
    # e.g., 100 samples total. Increase this for more robust but slower results.
    sample_size = 100 
    
    np.random.seed(42) # For reproducibility
    indices = np.random.choice(len(X_binary), sample_size, replace=False)
    X_subset = X_binary[indices]
    y_subset = y_binary[indices]
    
    # Train-test split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X_subset, y_subset, test_size=0.2, random_state=42)
    
    print("3. Preprocessing and Dimensionality Reduction (PCA)...")
    # SVMs and Quantum embeddings are sensitive to feature scales
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Reduce dimensions to match the number of available/practical qubits
    n_features = 4
    pca = PCA(n_components=n_features)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    
    # Scale features to be between 0 and pi for AngleEmbedding via PennyLane
    minmax_scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_train_final = minmax_scaler.fit_transform(X_train_pca)
    X_test_final = minmax_scaler.transform(X_test_pca)
    
    print("4. Evaluating Quantum Kernel...")
    # Number of qubits equals number of features
    n_qubits = n_features
    dev = qml.device("default.qubit", wires=n_qubits)
    
    # Define the quantum feature map (data encoding circuit)
    @qml.qnode(dev)
    def kernel_circuit(x1, x2):
        # Encode first input
        qml.AngleEmbedding(x1, wires=range(n_qubits))
        # Adjoint of encoding second input to measure overlap
        qml.adjoint(qml.AngleEmbedding)(x2, wires=range(n_qubits))
        return qml.probs(wires=range(n_qubits))
        
    def quantum_kernel(x1, x2):
        # The probability of measuring the all-zero state |0...0>
        # corresponds to the overlap or kernel value between x1 and x2
        return kernel_circuit(x1, x2)[0]
    
    # Compute the kernel matrix for training
    def kernel_matrix(X1, X2):
        return np.array([[quantum_kernel(x1, x2) for x2 in X2] for x1 in X1])

    print("Computing train kernel matrix (this may take a minute)...")
    start_time = time.time()
    K_train = kernel_matrix(X_train_final, X_train_final)
    print(f"Train kernel matrix computed in {time.time() - start_time:.2f} seconds.")
    
    print("Computing test kernel matrix...")
    start_time = time.time()
    K_test = kernel_matrix(X_test_final, X_train_final)
    print(f"Test kernel matrix computed in {time.time() - start_time:.2f} seconds.")
    
    print("\n5. Training and evaluating Quantum Kernel SVM...")
    qsvm = SVC(kernel='precomputed')
    qsvm.fit(K_train, y_train)
    qsvm_predictions = qsvm.predict(K_test)
    qsvm_accuracy = accuracy_score(y_test, qsvm_predictions)
    
    print("6. Training and evaluating Classical SVM (RBF) baseline...")
    csvm = SVC(kernel='rbf')
    csvm.fit(X_train_final, y_train) # Note: we use the raw scaled features here, not the quantum matrices
    csvm_predictions = csvm.predict(X_test_final)
    csvm_accuracy = accuracy_score(y_test, csvm_predictions)
    
    print(f"\n=============================")
    print(f"      RESULTS SUMMARY        ")
    print(f"=============================")
    print(f"Total Dataset Samples used : {sample_size}")
    print(f"Training Set Size          : {len(y_train)}")
    print(f"Test Set Size              : {len(y_test)}")
    print(f"PCA Reduced Features       : {n_features} (Mapped to {n_qubits} Qubits)")
    print(f"-----------------------------")
    print(f"Classical RBF SVM Accuracy : {csvm_accuracy * 100:.2f}%")
    print(f"Quantum Kernel SVM Accuracy: {qsvm_accuracy * 100:.2f}%")
    print(f"=============================\n")

if __name__ == "__main__":
    main()
