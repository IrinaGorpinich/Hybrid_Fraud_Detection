import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.ensemble import IsolationForest
from sklearn.utils import resample

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data = pd.read_csv("/Users/gorpinicirina/Downloads/creditcard.csv")

x = data.drop("Class", axis=1)
y = data["Class"]

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

df = pd.DataFrame(x_scaled)
df["Class"] = y.values

fraud = df[df.Class == 1]
normal = df[df.Class == 0]

normal_downsamples = resample(
    normal,
    replace=False,
    n_samples=len(fraud)*4,
    random_state=4
)

balanced = pd.concat([normal_downsamples, fraud])

x_bal = balanced.drop("Class", axis=1)
y_bal = balanced["Class"]

x_train, x_test, y_train, y_test = train_test_split(x_bal, y_bal, test_size=0.2, stratify=y_bal, random_state=42)

x_train = torch.tensor(x_train.values, dtype=torch.float32).to(device)
x_test = torch.tensor(x_test.values, dtype=torch.float32).to(device)
y_train = torch.tensor(y_train.values, dtype=torch.float32).to(device)
y_test = torch.tensor(y_test.values, dtype=torch.float32).to(device)

class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 16),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(16, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)

        return reconstructed, latent

class FraudClassifier(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(latent_dim+1, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)


autoencoder = Autoencoder(x_train.shape[1]).to(device)
classifier = FraudClassifier(16).to(device)
optimizer = optim.Adam(list(autoencoder.parameters()) + list(classifier.parameters()), lr=0.0001)

criterion_class = nn.BCEWithLogitsLoss()
criterion_recon = nn.MSELoss()

epochs = 30

for epoch in range(epochs):
    autoencoder.train()
    classifier.train()

    optimizer.zero_grad()

    reconstructed, latent = autoencoder(x_train)

    recon_error = torch.mean((x_train - reconstructed) ** 2, dim=1, keepdim=True)
    combined = torch.cat([latent, recon_error], dim=1)

    outputs = classifier(combined)

    loss_class = criterion_class(outputs.squeeze(), y_train)
    loss_recon = criterion_recon(reconstructed, x_train)
    loss = loss_class + 0.5 * loss_recon

    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

iso = IsolationForest(contamination=0.02)
iso.fit(x_train.cpu())

iso_scores = -iso.decision_function(x_test.cpu())

autoencoder.eval()
classifier.eval()

with torch.no_grad():
    reconstructed, latent = autoencoder(x_test)
    recon_error = torch.mean((x_test - reconstructed) ** 2, dim=1, keepdim=True)
    combined = torch.cat([latent, recon_error], dim=1)
    outputs = classifier(combined)

    probs_nn = torch.sigmoid(outputs).cpu().numpy()

final_score = (probs_nn.flatten() + iso_scores) / 2
preds = (final_score > 0.3).astype(int)
print(classification_report(y_test.cpu(), preds))
print("ROC_AUC: ", roc_auc_score(y_test.cpu(), final_score))