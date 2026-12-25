import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

BASE_DIR = Path(__file__).parent

# 1. Membaca data
df = pd.read_csv(BASE_DIR / "dataset/raisin_dataset.csv")

# 2. Menentukan fitur dan target
fitur = ["Area", "MajorAxisLength", "MinorAxisLength", "Eccentricity",
         "ConvexArea", "Extent", "Perimeter"]
X = df[fitur]
y = df["Class"]

# 3. Membagi data latih dan data uji
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Membandingkan dua model, max_depth dipilih dengan cross validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def buat_model(nama, depth):
    if nama == "Decision Tree":
        return DecisionTreeClassifier(criterion="entropy", max_depth=depth, random_state=42)
    return RandomForestClassifier(n_estimators=200, criterion="entropy", max_depth=depth, random_state=42)

kandidat, skor_cv = {}, {}
for nama in ["Decision Tree", "Random Forest"]:
    percobaan = []
    for depth in [2, 3, 4, 5, None]:
        model = buat_model(nama, depth)
        skor = cross_val_score(model, X_train, y_train, cv=cv).mean()
        percobaan.append((skor, depth, model.fit(X_train, y_train)))
    skor, depth, model = max(percobaan, key=lambda p: p[0])
    kandidat[nama], skor_cv[nama] = model, skor
    print(nama, "| max_depth:", depth, "| CV:", round(skor, 4),
          "| Latih:", round(model.score(X_train, y_train), 4),
          "| Uji:", round(model.score(X_test, y_test), 4))

# 5. Memilih model terbaik dan evaluasi
terbaik = max(skor_cv, key=skor_cv.get)
print("Model terpilih:", terbaik)
print(classification_report(y_test, kandidat[terbaik].predict(X_test), digits=4))

# 6. Simpan model untuk digunakan aplikasi
joblib.dump(kandidat[terbaik], BASE_DIR / "model_kismis.pkl", compress=3)
print("Model berhasil disimpan sebagai model_kismis.pkl")
