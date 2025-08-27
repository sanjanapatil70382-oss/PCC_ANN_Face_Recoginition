import os
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
# 1. Load Dataset
print("🔹 Loading dataset...")
faces = fetch_olivetti_faces(shuffle=True, random_state=42)
X = faces.data
y = faces.target
print(f"✅ Dataset Loaded: {X.shape[0]} images, each of size {faces.images.shape[1]}x{faces.images.shape[2]}")

# 2. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 3. PCA (Dimensionality Reduction)
print("🔹 Applying PCA...")
pca = PCA(n_components=100, whiten=True, random_state=42).fit(X_train)

X_train_pca = pca.transform(X_train)
X_test_pca = pca.transform(X_test)

# 4. Train SVM Classifier
print("🔹 Training SVM model...")
clf = SVC(C=5, gamma=0.001, kernel='rbf', class_weight='balanced')
clf.fit(X_train_pca, y_train)

# 5. Test & Accuracy
y_pred = clf.predict(X_test_pca)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Face Recognition Accuracy: {acc:.2f}")
import os
import matplotlib.pyplot as plt
os.makedirs("results", exist_ok=True)

fig, ax = plt.subplots(2, 5, figsize=(10, 5))
for i, axi in enumerate(ax.flat):
    axi.imshow(X_test[i].reshape(64, 64), cmap='gray')   # test image display
    axi.set_title(f"Pred: {y_pred[i]}")                  # prediction text
    axi.axis('off')
plt.tight_layout()
plt.savefig("results/face_predictions.png")
plt.show()

