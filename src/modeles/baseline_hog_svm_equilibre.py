# Je crée une baseline HOG + SVM sur le dataset équilibré et sans doublons
import os
import pandas as pd
import numpy as np
from skimage.feature import hog
from skimage.io import imread
from skimage.color import rgb2gray
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# Je charge les métadonnées équilibrées et sans doublons
meta = pd.read_parquet('C:/Users/aldio/OneDrive/Bureau/_Projet Vision Artificielle/donnees/metadata_equilibre.parquet')

# Je prépare les chemins et labels pour chaque split
def get_data(split):
    df = meta[meta['split'] == split]
    X, y = [], []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        img = imread(row['chemin_fichier'])
        if img.ndim == 3:
            img = rgb2gray(img)
        img = np.array(img)
        img = np.resize(img, (128, 128))
        features = hog(img, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
        X.append(features)
        y.append(row['etiquette'])
    return np.array(X), np.array(y)

# Je prépare les données
tqdm.pandas()
X_train, y_train = get_data('train')
X_val, y_val = get_data('val')
X_test, y_test = get_data('test')

# J'encode les labels
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_val_enc = le.transform(y_val)
y_test_enc = le.transform(y_test)

# J'entraîne un SVM linéaire
clf = LinearSVC(max_iter=5000)
clf.fit(X_train, y_train_enc)

# J'évalue sur le test
y_pred = clf.predict(X_test)
print("Rapport de classification :")
print(classification_report(y_test_enc, y_pred, target_names=le.classes_))
print("Matrice de confusion :")
print(confusion_matrix(y_test_enc, y_pred))

# J'enregistre le modèle et le label encoder
import joblib
os.makedirs('modeles', exist_ok=True)
joblib.dump(clf, 'modeles/svm_hog_equilibre.joblib')
joblib.dump(le, 'modeles/label_encoder_equilibre.joblib')
print("J'ai entraîné et sauvegardé la baseline SVM + HOG sur le dataset équilibré.")
