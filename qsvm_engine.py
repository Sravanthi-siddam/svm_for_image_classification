import numpy as np
import pennylane as qml
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import time
from PIL import Image
import io
import base64

class QSVMEngine:
    def __init__(self, n_features=4, sample_size=200):
        self.n_features = n_features
        self.sample_size = sample_size
        self.n_qubits = n_features
        
        self.scaler = None
        self.pca = None
        self.minmax_scaler = None
        self.qsvm = None
        
        # We will keep some original data to help with computing kernels for new samples
        self.X_train_final = None 
        
        self.dev = qml.device("default.qubit", wires=self.n_qubits)
        
        @qml.qnode(self.dev)
        def kernel_circuit(x1, x2):
            qml.AngleEmbedding(x1, wires=range(self.n_qubits))
            qml.adjoint(qml.AngleEmbedding)(x2, wires=range(self.n_qubits))
            return qml.probs(wires=range(self.n_qubits))
            
        self.kernel_circuit = kernel_circuit
        
    def quantum_kernel(self, x1, x2):
        return self.kernel_circuit(x1, x2)[0]
        
    def kernel_matrix(self, X1, X2):
        return np.array([[self.quantum_kernel(x1, x2) for x2 in X2] for x1 in X1])

    def train(self):
        print("1. Loading Fashion-MNIST dataset...")
        fashion_mnist = fetch_openml('Fashion-MNIST', version=1, cache=True, as_frame=False, parser='liac-arff')
        X, y = fashion_mnist.data, fashion_mnist.target
        
        print("2. Taking a subset of all classes...")
        X_filtered = X
        y_filtered = y.astype(int)
        
        np.random.seed(42)
        indices = np.random.choice(len(X_filtered), self.sample_size, replace=False)
        X_subset = X_filtered[indices]
        y_subset = y_filtered[indices]
        
        X_train, _, y_train, _ = train_test_split(X_subset, y_subset, test_size=0.2, random_state=42)
        
        print("3. Preprocessing and Dimensionality Reduction (PCA)...")
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        self.pca = PCA(n_components=self.n_features)
        X_train_pca = self.pca.fit_transform(X_train_scaled)
        
        self.minmax_scaler = MinMaxScaler(feature_range=(0, np.pi))
        self.X_train_final = self.minmax_scaler.fit_transform(X_train_pca)
        
        print("4. Evaluating Quantum Kernel...")
        start_time = time.time()
        K_train = self.kernel_matrix(self.X_train_final, self.X_train_final)
        print(f"Train kernel matrix computed in {time.time() - start_time:.2f} seconds.")
        
        print("\n5. Training Quantum Kernel SVM...")
        self.qsvm = SVC(kernel='precomputed')
        self.qsvm.fit(K_train, y_train)
        print("Training Complete!")

    def predict_image(self, base64_image):
        """Processes a base64 image (data URL) and returns the class prediction."""
        
        # 1. Parse base64
        if "base64," in base64_image:
            base64_image = base64_image.split("base64,")[1]
            
        image_data = base64.b64decode(base64_image)
        img = Image.open(io.BytesIO(image_data))
        
        # Handle potential transparency
        if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
            background = Image.new('RGB', img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[3])
            img = background
            
        # 2. Convert to Grayscale & Resize to 28x28 (Fashion-MNIST dimensions)
        img = img.convert('L')
        img = img.resize((28, 28))
        
        # 3. Convert to numpy array
        img_array = np.array(img, dtype=float)
        
        # 4. Auto-invert: Fashion-MNIST uses black background (0) and white object (255).
        # We sample the perimeter of the image. If it's mostly white (>127), we invert the image.
        perimeter = np.concatenate([
            img_array[0, :], img_array[-1, :],
            img_array[:, 0], img_array[:, -1]
        ])
        
        if np.mean(perimeter) > 127:
            img_array = 255.0 - img_array
            
        # 5. MNIST-style Normalization
        # Find bounding box of the object (pixels > 20 to ignore noise)
        coords = np.argwhere(img_array > 20)
        if len(coords) > 0:
            y0, x0 = coords.min(axis=0)
            y1, x1 = coords.max(axis=0) + 1
            
            cropped = img_array[y0:y1, x0:x1]
            crop_img = Image.fromarray(cropped.astype('uint8'))
            
            # Scale longest edge to 20 pixels
            width, height = crop_img.size
            if width > height:
                new_w = 20
                new_h = int(20 * height / width) if width > 0 else 1
            else:
                new_h = 20
                new_w = int(20 * width / height) if height > 0 else 1
                
            new_w, new_h = max(1, new_w), max(1, new_h)
            crop_img = crop_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            
            # Paste into center of 28x28 empty black image
            final_img = Image.new('L', (28, 28), 0)
            offset_x = (28 - new_w) // 2
            offset_y = (28 - new_h) // 2
            final_img.paste(crop_img, (offset_x, offset_y))
            
            img_array = np.array(final_img, dtype=float)
            
        img_array = img_array.flatten()
        
        # 6. Scale and transform
        x_new = img_array.reshape(1, -1)
        x_scaled = self.scaler.transform(x_new)
        x_pca = self.pca.transform(x_scaled)
        x_final = self.minmax_scaler.transform(x_pca)
        
        # 5. Compute test kernel matrix against training data
        K_test = self.kernel_matrix(x_final, self.X_train_final)
        
        # 6. Predict
        prediction = self.qsvm.predict(K_test)[0]
        
        # Map back to labels
        categories = {
            0: "T-shirt/Top", 
            1: "Trouser/Jeans", 
            2: "Pullover",
            3: "Dress",
            4: "Coat",
            5: "Sandal",
            6: "Shirt",
            7: "Shoe (Sneaker)", 
            8: "Bag",
            9: "Shoe (Ankle Boot)"
        }
        return categories.get(prediction, f"Unknown ({prediction})")
